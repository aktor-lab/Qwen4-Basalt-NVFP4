"""Internal run internal run Arms C/D cold ABBA runner (RTX 5060 Ti box 16 GB). Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import hashlib
import json
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

tag, ctx, new, spec, drafter, slots, fixture, engine, streams, plan = sys.argv[1:11]
streams = int(streams)
df2_width = 16 if drafter == 'df2' else 0
kv_mode, ple_io = 'int8', 'direct'
exp_parts = ['host_moe_plan=%d' % (plan == 'H'), 'a3b_down_stream_min=65'] + (['df2_max_t=16', 'df2_solo_policy=0'] if drafter == 'df2' else [])

base = pathlib.Path('/data')
fixtures = base / 'source/data/bench'
suffix_path = (
    pathlib.Path('/work') / (fixture + '.ids')
    if fixture in ('technical-prose', 'code', 'structured', 'chat', 'thinking')
    else fixtures / (fixture + '.ids')
)
suffix = suffix_path.read_text().replace(',', ' ').split()
filler = (fixtures / 'prefill.ids').read_text().replace(',', ' ').split()
clean = tag.startswith(('cold-', 'clean-', 'long-', 'abba-'))
if clean:
    filler = pathlib.Path('padding.ids').read_text().strip().split(',')
    sep = pathlib.Path('separator.ids').read_text().strip().split(',')
    assert suffix[:3] == ['248045', '846', '198'] and suffix.count('248045') == 2
else:
    sep = []
n = int(ctx) - len(suffix) - len(sep)


def make_ids(stream):
    pos = (257 * stream) % len(filler)
    rotated = filler[pos:] + filler[:pos]
    body = (rotated * (n // len(filler) + 1))[:n]
    result = suffix[:3] + body + sep + suffix[3:] if clean else body + suffix
    assert len(result) == int(ctx) and all(t.isdecimal() for t in result)
    if clean:
        assert result.count('248045') == 2
    return result


ids = make_ids(0)
protocol = 'single-user-turn-v1' if clean else 'native-prefill-fixture'
args = [
    engine,
    '--serve',
    '--gpu',
    '0',
    '--model',
    '/data/models/Qwen4-35B-A3B-NVFP4.basalt',
    '--spec',
    spec,
    '--kv',
    kv_mode,
    '--max-running',
    str(streams),
    '--max-context',
    str(int(ctx) + max(512, int(new))),
    '--ple-io',
    ple_io,
    '--ram-reserve-mib',
    '6144',
    '--prompt-cache',
    '0',
    '--mmap-experts',
    '--kv-resident',
    '0',
    '--vram-reserve-mib',
    '1024',
    '--checkpoint-pool-mib',
    '0',
    '--expert-cache',
    slots,
    '--pool-workers',
    '8',
    '--prefill-cpu-share',
    '0',
]
args += ['--adapt-swaps', '0', '--peer-adapt-swaps', '0', '--suffix-draft', '0', '--expert-profile', '/work/qwen4exp-40x256.prof']
args = [x for x in args]
if drafter == 'mtp':
    args += ['--drafter', 'mtp']
elif drafter == 'df2':
    args += ['--dflash2', '/dflash2']
args += ['--exp', ','.join(exp_parts)]


XSLOT = {}


def parse_engine_stats():
    txt = pathlib.Path('logs/' + tag + '.engine').read_text(errors='replace')
    free_m = re.findall(r'(\d+)\s+MiB of VRAM free with everything loaded', txt)
    cache_m = re.findall(r'expert cache (\d+) slots', txt)
    acc_m = re.findall(r'drafts accepted (\d+) of (\d+)', txt)
    return dict(
        free_vram_after_load_mib=int(free_m[-1]) if free_m else None,
        expert_cache_slots=int(cache_m[-1]) if cache_m else None,
        drafts_accepted=sum(int(a) for a, _ in acc_m) if acc_m else None,
        drafts_offered=sum(int(o) for _, o in acc_m) if acc_m else None,
        preempted=('preempted at' in txt),
        dm_tail=('device' if 'the MoE tail planned on the device' in txt else 'off: ' + ';'.join(re.findall(r'device-planned MoE tail is off: (.*)', txt))),
        batch_windows_captured=sorted({int(x) for x in re.findall(r'captured the batch window for (\d+) rows', txt)}),
        solo_window_max=max([int(x) for x in re.findall(r'window up to (\d+) tokens', txt)] or [0]),
        hit_lines=re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt),
        decode_hits=sum(int(a) for a, _ in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)),
        decode_lookups=sum(int(b) for _, b in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)),
        decode_misses=sum(int(b) - int(a) for a, b in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)),
        round_groups=([int(x) for x in m[-1]] if (m := re.findall(r'basalt batch: round groups: 1 groups x(\d+), 2 groups x(\d+), 3 groups x(\d+), 4 groups x(\d+)', txt)) else None),
        xslot=XSLOT,
    )


with open('logs/' + tag + '.engine', 'w') as err:
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith('READY'):
            break
    else:
        raise RuntimeError('missing READY')
    proc.stdin.write('STATS\n')
    proc.stdin.flush()
    if tag.startswith('fast-'):
        signal.alarm(90 if int(ctx) >= 32768 else 30)
    if streams > 1:
        prompts = [','.join(make_ids(i)) for i in range(streams)]

        def submit():
            for i, prompt in enumerate(prompts):
                more = ' more=1' if i + 1 < streams else ''
                proc.stdin.write(f'BGEN {i} {new} temperature=0{more} {prompt}\n')
                proc.stdin.flush()

        submit_time = time.monotonic()
        threading.Thread(target=submit, daemon=True).start()
        outputs = [[] for _ in prompts]
        timings = [[] for _ in prompts]
        admissions = []
        dones = {}
        admitted = []
        overlap = False
        for line in proc.stdout:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'XSLOT':
                XSLOT[fields[1]] = fields[2:]
                continue
            if fields[0] in ('ERR', 'BWAIT', 'BPREEMPT'):
                proc.kill()
                raise RuntimeError(line)
            if fields[0] == 'DONE':
                admissions.append(line.strip())
            if fields[0] == 'BADM':
                admitted.append(int(fields[1]))
            if fields[0] == 'T':
                slot = len(admissions)
                ids_out = fields[1:]
            elif fields[0] == 'BT':
                slot = int(fields[1])
                ids_out = fields[2:]
            else:
                ids_out = []
            if ids_out:
                now = time.monotonic()
                outputs[slot].extend(map(int, ids_out))
                timings[slot].extend([now] * len(ids_out))
                if len(admitted) == streams and not dones:
                    overlap = True
            if fields[0] == 'BDONE':
                dones[int(fields[1])] = line.strip()
            if len(dones) == streams:
                break
        if tag.startswith('fast-'):
            signal.alarm(0)
        assert overlap and len(admissions) == streams and all(int(row.split()[2]) == int(ctx) for row in admissions), admissions
        assert all(
            len(o) == int(dones[i].split()[2]) and (len(o) == int(new) or (len(o) > 1 and dones[i].split()[3] == 'stop'))
            for i, o in enumerate(outputs)
        ), list(map(len, outputs))
        wall_rates = [(len(t) - 1) / (t[-1] - t[0]) for t in timings]
        eng_rates = [len(outputs[i]) * 1000.0 / float(dones[i].split()[4]) for i in range(streams)]
        proc.stdin.write('QUIT\n')
        proc.stdin.flush()
        proc.wait(timeout=30)
        stats = parse_engine_stats()
        rg = stats.get("round_groups")
        total_windows = sum((i + 1) * c for i, c in enumerate(rg)) if rg else None
        all_t = [t for ts in timings for t in ts]
        wall_span_s = (max(all_t) - min(all_t)) if len(all_t) >= 2 else None
        passes_per_s = (total_windows / wall_span_s) if (total_windows and wall_span_s and wall_span_s > 0) else None
        ms_per_window = (1000.0 * wall_span_s / total_windows) if (total_windows and wall_span_s and total_windows > 0) else None
        stats.update(window_count=total_windows, passes_per_s=passes_per_s, ms_per_window=ms_per_window)
        print(
            json.dumps(
                dict(
                    authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
                    args=args,
                    prompt_protocol=protocol,
                    fixture=fixture,
                    ple_io=ple_io,
                    kv_mode=kv_mode,
                    exp_flags=','.join(exp_parts),
                    df2_width=df2_width,
                    input_tokens=int(ctx),
                    output_ids=outputs,
                    ttft_s=[t[0] - submit_time for t in timings],
                    prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],
                    admissions=admissions,
                    done=dones,
                    stream_decode_tps=wall_rates,
                    decode_tps=sum(wall_rates),
                    engine_stream_decode_tps=eng_rates,
                    engine_decode_tps=sum(eng_rates),
                    **stats,
                )
            ),
            flush=True,
        )
        sys.exit(0)

    start = time.monotonic()
    prompt = ','.join(ids)
    proc.stdin.write(f'GEN {new} temperature=0 {prompt}\n')
    proc.stdin.flush()
    times = []
    out = []
    window_count = 0
    for line in proc.stdout:
        if line.startswith('XSLOT'):
            XSLOT[line.split()[1]] = line.split()[2:]
            continue
        if line.startswith('T '):
            window_count += 1
            now = time.monotonic()
            for tok in line.split()[1:]:
                times.append(now)
                out.append(int(tok))
        if line.startswith('ERR'):
            raise RuntimeError(line)
        if line.startswith('DONE'):
            break
    if tag.startswith('fast-'):
        signal.alarm(0)
    assert (
        line.startswith('DONE')
        and len(out) == int(line.split()[1])
        and (len(out) == int(new) or (len(out) > 1 and line.split()[5] == 'stop'))
        and int(line.split()[2]) == len(ids)
    ), (line, len(out))
    engine_tps = len(out) * 1000.0 / float(line.split()[4])
    wall_tps = (len(out) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else engine_tps
    proc.stdin.write('QUIT\n')
    proc.stdin.flush()
    proc.wait(timeout=30)
    stats = parse_engine_stats()
    gen_ms = float(line.split()[4])
    passes_per_s = (window_count * 1000.0 / gen_ms) if (window_count > 0 and gen_ms > 0) else None
    ms_per_window = (gen_ms / window_count) if (window_count > 0 and gen_ms > 0) else None
    stats.update(window_count=window_count, passes_per_s=passes_per_s, ms_per_window=ms_per_window)
    print(
        json.dumps(
            dict(
                authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
                args=args,
                prompt_protocol=protocol,
                fixture=fixture,
                ple_io=ple_io,
                kv_mode=kv_mode,
                exp_flags=','.join(exp_parts),
                df2_width=df2_width,
                input_tokens=len(ids),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                output_ids=out,
                done=line.strip(),
                ttft_s=times[0] - start,
                decode_tps=wall_tps,
                engine_decode_tps=engine_tps,
                **stats,
            )
        ),
        flush=True,
    )
