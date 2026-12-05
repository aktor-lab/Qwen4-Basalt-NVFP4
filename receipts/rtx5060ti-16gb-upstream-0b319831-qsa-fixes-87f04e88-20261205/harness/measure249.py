"""Internal run S128/S256 (SLOTS env) production-scheduling benchmark on RTX 5060 Ti box (16 GB, GPU 0 only), adapted from internal run.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Internal run wire protocol, short calibrated context (CTX env, default 2048; owner directive: skip long prefill) + NEW tokens (default 256).
argv: TAG ARM(base|cand|champ) MODE(mtp|df2) STREAMS PLAN(H|D)
"""
import hashlib
import os
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

TAG, ARM, MODE, STREAMS, PLAN = sys.argv[1:6]
STREAMS = int(STREAMS)
CONTEXT, NEW = int(os.environ.get('CTX', '2048')), int(os.environ.get('NEW', '128'))
MODEL = '/data/models/Qwen4-35B-A3B-NVFP4.basalt'
ENGINES = {
    'base': '/cas/base/basalt',    # parent 20031013, toolchain-matched rebuild (sha256 44a9f3cb...)
    'cand': '/cas/cand/basalt',    # 87f04e88 upstream 0b319831 QSA + session-cache fixes (sha256 33f5f8bf...)
    'champ': '/cas/champ/basalt',  # 16 GB RC2 champion 6278d542 (sha256 a47d58bb...)
}
EXP = f'a3b_down_stream_min=65,host_moe_plan={1 if PLAN == "H" else 0}'
if MODE == 'df2':
    EXP += ',df2_max_t=16,df2_solo_policy=0'
ARGS = [
    ENGINES[ARM], '--serve', '--gpu', '0', '--model', MODEL,
    '--max-running', str(STREAMS), '--max-context', '8192', '--spec', '8', '--expert-profile',
    '/work/qwen4exp-40x256.prof', '--expert-cache', os.environ.get('SLOTS') or '128', '--adapt-swaps', '0', '--peer-adapt-swaps', '0',
    '--kv', 'int8', '--kv-resident', '0', '--ple-io', 'direct', '--suffix-draft', '0', '--prompt-cache', '0',
    '--mmap-experts', '--ram-reserve-mib', '6144', '--vram-reserve-mib', '1024', '--checkpoint-pool-mib', '0',
    '--pool-workers', '8', '--prefill-cpu-share', '0', '--exp', EXP,
    *(['--drafter', 'mtp'] if MODE == 'mtp' else ['--dflash2', '/dflash2']),
]
PADDING = Path('padding.ids').read_text().strip().split(',')
SEPARATOR = Path('separator.ids').read_text().strip().split(',')
PHASES = ('chat', 'thinking', 'code', 'chat')  # phase 0 = cold H0, phases 1..3 = warm-steady


def prompts(phase, fixture):
    suffix = Path(f'{fixture}.ids').read_text().replace(',', ' ').split()
    assert suffix[:3] == ['248045', '846', '198'] and suffix.count('248045') == 2
    count = CONTEXT - len(suffix) - len(SEPARATOR)
    out = []
    for stream in range(STREAMS):
        at = (257 * (phase * 8 + stream)) % len(PADDING)
        loop = PADDING[at:] + PADDING[:at]
        body = (loop * (count // len(loop) + 1))[:count]
        body[0] = str(1000 + phase * 8 + stream)
        ids = suffix[:3] + body + SEPARATOR + suffix[3:]
        assert len(ids) == CONTEXT and ids.count('248045') == 2
        out.append(','.join(ids))
    return out


def request(process, phase, fixture):
    items = prompts(phase, fixture)
    outputs = [[] for _ in items]
    times = [[] for _ in items]
    finished, admissions, admitted = {}, [], set()
    overlap = False
    start = time.monotonic()

    def submit():
        for stream, prompt in enumerate(items):
            if STREAMS == 1:
                command = f'GEN {NEW} temperature=0 {prompt}'
            else:
                more = ' more=1' if stream + 1 < STREAMS else ''
                command = f'BGEN {stream} {NEW} temperature=0{more} {prompt}'
            process.stdin.write(command + '\n')
            process.stdin.flush()

    writer = threading.Thread(target=submit, daemon=True)
    writer.start()
    for line in process.stdout:
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        if key in ('ERR', 'BWAIT', 'BPREEMPT'):
            raise RuntimeError(line.strip())
        if key == 'BADM':
            admitted.add(int(parts[1]))
        if key in ('T', 'BT'):
            now = time.monotonic()
            index = 0 if key == 'T' and STREAMS == 1 else len(admissions) if key == 'T' else int(parts[1])
            ids = [int(token) for token in parts[1 if key == 'T' else 2:]]
            if len(admitted) == STREAMS and not finished:
                overlap = True
            outputs[index].extend(ids)
            times[index].extend([now] * len(ids))
        if key == 'DONE':
            assert int(parts[2]) == CONTEXT, line
            if STREAMS == 1:
                finished[0] = (int(parts[1]), parts[5], float(parts[4]))
            admissions.append(line.strip())
        if key == 'BDONE':
            finished[int(parts[1])] = (int(parts[2]), parts[3], float(parts[4]))
        if len(finished) == STREAMS:
            break
    end = time.monotonic()
    writer.join(timeout=1)
    assert len(finished) == len(admissions) == STREAMS and (STREAMS == 1 or overlap), (finished, admissions, admitted)
    for i, ids in enumerate(outputs):
        count, finish, _ = finished[i]
        assert len(ids) == count and (count == NEW or (count > 1 and finish == 'stop')), (i, len(ids), finished[i])
        assert times[i][-1] > times[i][0], (i, len(ids), finished[i])
    rates = [(len(t) - 1) / (t[-1] - t[0]) for t in times]
    generated = sum(len(o) for o in outputs)
    span = max(t[-1] for t in times) - min(t[0] for t in times)
    ttfts = [t[0] - start for t in times]
    max_ttft = max(ttfts)
    decode_tail_s = (end - start) - max_ttft
    # Inter-window gap telemetry across the synchronized decode tail (timestamps after all streams admitted)
    tail_ts = sorted({ts for stream_ts in times for ts in stream_ts if ts >= start + max_ttft})
    gaps = [b - a for a, b in zip(tail_ts, tail_ts[1:])]
    max_gap_s = max(gaps) if gaps else 0.0
    stalls_ge_500ms = sum(1 for g in gaps if g >= 0.5)
    return dict(
        fixture=fixture, phase=phase, prompt_tokens=[CONTEXT] * STREAMS,
        prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in items], output_ids=outputs,
        decode_tps=sum(rates), stream_decode_tps=rates, agg_decode_tps=(generated - STREAMS) / span,
        e2e_tps=generated / (end - start), generated=generated,
        ttft_s=ttfts, complete_s=end - start, decode_tail_s=decode_tail_s,
        max_tail_gap_s=max_gap_s, stalls_ge_500ms=stalls_ge_500ms,
        engine_done=finished, admission_lines=admissions,
    )


def main():
    with open(f'logs/{TAG}.engine', 'w') as err:
        launched = time.monotonic()
        process = subprocess.Popen(ARGS, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
        try:
            for line in process.stdout:
                if line.startswith('READY'):
                    ready_time = time.monotonic()
                    break
            else:
                raise RuntimeError('missing READY')
            runs = [request(process, phase, fixture) for phase, fixture in enumerate(PHASES)]
            process.stdin.write('QUIT\n')
            process.stdin.flush()
            assert process.wait(timeout=60) == 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    log = Path(f'logs/{TAG}.engine').read_text(errors='replace')
    assert not any(w in log for w in ('SIGSEGV', 'preempted at', 'illegal memory access', 'out of memory'))
    serve = [dict(zip(('prompt', 'read_ms', 'pp_tps', 'gen', 'gen_ms', 'gen_tps', 'acc', 'off'), map(float, m)))
             for m in re.findall(r'basalt serve: prompt (\d+) tokens = \d+ reused \+ \d+ read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)', log)]
    hits = [tuple(map(int, m)) for m in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', log)]
    win = re.findall(r'basalt batch: (\d+) windows, ([\d.]+) rows each: window ([\d.]+) ms \(commit ([\d.]+), draft ([\d.]+)\), between windows ([\d.]+) ms', log)
    kept = re.findall(r'basalt batch: per window: ([\d.]+) slots, ([\d.]+) tokens kept, ([\d.]+) drafts offered, ([\d.]+) accepted', log)
    cpu = re.findall(r'per layer: ([\d.]+) CPU experts \(([\d.]+) entries\), ([\d.]+) VRAM hits', log)
    print(json.dumps(dict(
        authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
        tag=TAG, arm=ARM, mode=MODE, streams=STREAMS, plan=PLAN, args=ARGS, context=CONTEXT, new=NEW,
        startup_s=ready_time - launched, h0=runs[0], warm=runs[1:], serve=serve,
        decode_lookups=sum(b for _, b in hits), decode_hits=sum(a for a, _ in hits),
        dm_device='the MoE tail planned on the device' in log,
        dm_off=sorted(set(re.findall(r'device-planned MoE tail is off: (.*)', log))),
        batch_rows=sorted({int(x) for x in re.findall(r'captured the batch window for (\d+) rows', log)}),
        token_windows=sorted({int(x) for x in re.findall(r'captured the (\d+)-token window', log)}),
        window_up_to=re.findall(r'window up to (\d+) tokens', log),
        batch_windows=win, batch_kept=kept, batch_cpu=cpu,
        vram_free_loaded=re.findall(r'(\d+) MiB of VRAM free with everything loaded', log),
        dcut_lines=sorted(set(l.strip() for l in log.splitlines() if re.search(r'dcut|d-cut|verify width', l, re.I)))[:12],
        ram_lines=sorted(set(l.strip() for l in log.splitlines() if re.search(r'page-locked|pinned|hugepage|THP|CMA|MADV|RAM [\d.]+ GiB free|borrow|complement|defrag', l, re.I)))[:40],
        fallback_lines=sorted(set(l for l in log.splitlines() if re.search(r'fall(s)? ?back|fallback|falling back', l, re.I)))[:20],
    )), flush=True)


if __name__ == '__main__':
    main()
