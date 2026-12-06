#!/usr/bin/env bash
# Memory watchdog for unified-memory GB10 (DGX Spark) and tight-RAM hosts.
# Kills a container or bare-metal process group before host OOM locks up the machine:
#   - MemAvailable < hard floor (default 1.0 GiB) for 2 consecutive 0.25s samples: kill immediately
#   - MemAvailable < soft floor (default 2.5 GiB) continuously for HOLD seconds (default 4s): kill
#
# Adapted from DGX Spark #2's proven memguard.sh, extended to accept:
#   <target> = <docker_container_name>  OR  pid:<pid>  OR  pidfile:<path>
#
# Usage:
#   memguard.sh start <target> <soft_floor_gib> <log_file> <pid_file> [hold_sec [hard_floor_gib]]
#   memguard.sh stop <pid_file>
set -u

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
avail_kb() {
  local k v
  while read -r k v _; do
    [[ $k == MemAvailable: ]] && { echo "$v"; return; }
  done <"${MEMGUARD_MEMINFO:-/proc/meminfo}"
}

stop_guard() {
  local pidfile=$1 pid
  [[ -f "$pidfile" ]] || return 0
  pid=$(cat "$pidfile" 2>/dev/null || true)
  if [[ "$pid" =~ ^[0-9]+$ ]] && grep -q memguard "/proc/$pid/cmdline" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 50); do [[ -d /proc/$pid ]] || break; sleep 0.1; done
  fi
  rm -f "$pidfile"
}

nap() { sleep "$1" & wait $!; }

_kill_pid() {
  local pid=$1 severity=${2:-soft}
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
  if [[ "$severity" == "hard" ]]; then
    kill -9 "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
    return 0
  fi
  # Soft breach: nohup ignores SIGINT, so send SIGTERM first and escalate to SIGKILL after 2s
  kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 8); do
    kill -0 "$pid" 2>/dev/null || return 0
    nap 0.25
  done
  kill -9 "-$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
  return 0
}

kill_target() {
  local target=$1 severity=${2:-soft} pid=""
  if [[ "$target" == pid:* ]]; then
    _kill_pid "${target#pid:}" "$severity"
    return $?
  elif [[ "$target" == pidfile:* ]]; then
    local pf=${target#pidfile:}
    [[ -f "$pf" ]] || return 1
    pid=$(cat "$pf" 2>/dev/null || true)
    _kill_pid "$pid" "$severity"
    return $?
  elif [[ "$severity" == "hard" ]]; then
    timeout 20 docker kill "$target" >/dev/null 2>&1
    return $?
  else
    timeout 10 docker stop -t 2 "$target" >/dev/null 2>&1 || timeout 10 docker kill "$target" >/dev/null 2>&1
    return $?
  fi
}

run_guard() {
  local target=$1 floor_gib=${2:-2.5} log=$3 pidfile=$4 hold=${5:-4} hard_gib=${6:-1.0}
  local floor_kb hard_kb hold_us a snap now since=0 low_min=0 hard_low=0 severity="soft" sig_label="SIGTERM->SIGKILL"
  floor_kb=$(awk -v g="$floor_gib" 'BEGIN {printf "%d", g * 1048576}')
  hard_kb=$(awk -v g="$hard_gib" 'BEGIN {printf "%d", g * 1048576}')
  hold_us=$(awk -v h="$hold" 'BEGIN {printf "%d", h * 1000000}')
  snap=$(mktemp "${TMPDIR:-/tmp}/memguard-snap.XXXXXX") || snap=/dev/null
  mkdir -p "$(dirname "$log")" "$(dirname "$pidfile")"
  echo $$ > "$pidfile"
  trap '[[ "$(cat "$pidfile" 2>/dev/null)" == "$$" ]] && rm -f "$pidfile"; rm -f "$snap"; exit 0' TERM INT
  echo "$(stamp) memguard: watching $target, floor ${floor_gib} GiB for ${hold}s, hard ${hard_gib} GiB (MemAvailable $(( $(avail_kb) / 1048576 )) GiB now)" >> "$log"

  while nap 0.25; do
    a=$(avail_kb)
    now=${EPOCHREALTIME/./}
    if (( a >= floor_kb )); then
      if (( since )); then
        echo "$(stamp) memguard: MemAvailable under ${floor_gib} GiB for $(( (now - since) / 1000 )) ms (min $(( low_min / 1024 )) MiB) and recovered" >> "$log"
      fi
      since=0; hard_low=0; continue
    fi
    if (( ! since )); then since=$now; low_min=$a; fi
    (( a < low_min )) && low_min=$a
    if (( a < hard_kb )); then (( ++hard_low )); else hard_low=0; fi
    if (( hard_low < 2 && now - since < hold_us )); then continue; fi
    if (( hard_low >= 2 )); then
      severity="hard"; sig_label="SIGKILL"
    else
      severity="soft"; sig_label="SIGTERM->SIGKILL"
    fi
    since=0; hard_low=0
    ps -eo rss,pid,comm --sort=-rss 2>/dev/null | head -8 > "$snap" &
    if kill_target "$target" "$severity"; then
      wait
      {
        echo "$(stamp) memguard: MemAvailable $(( a / 1024 )) MiB (min $(( low_min / 1024 )) MiB) breached floor ${floor_gib}/${hard_gib} GiB (${severity} ${sig_label}): killed $target"
        sed 's/^/    /' "$snap"
      } >> "$log"
      nap 5
    else
      wait
    fi
  done
}

case "${1:-}" in
  start)
    shift
    (( $# >= 4 && $# <= 6 )) || { echo "usage: memguard.sh start <target> <floor_gib> <log_file> <pid_file> [hold_sec [hard_gib]]" >&2; exit 2; }
    [[ "$2" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "memguard: floor must be numeric GiB, got $2" >&2; exit 2; }
    stop_guard "$4"
    setsid nohup "$0" run "$@" >/dev/null 2>&1 < /dev/null 8>&- 9>&- &
    for _ in $(seq 1 15); do [[ -f "$4" ]] && exit 0; sleep 0.2; done
    echo "memguard: failed to start" >&2; exit 1
    ;;
  run) shift; run_guard "$@" ;;
  stop) stop_guard "${2:?usage: memguard.sh stop <pid_file>}" ;;
  *) echo "usage: memguard.sh start|stop ..." >&2; exit 2 ;;
esac
