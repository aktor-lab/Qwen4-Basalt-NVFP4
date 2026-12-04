"""Basalt NVFP4 + DFlash2 measurement runner. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import hashlib
import json
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

(
    tag,
    ctx,
    new,
    spec,
    slots,
    workers,
    swaps,
    profile,
    fixture,
    engine,
    streams,
    ple_io,
    df2_width,
    kv_mode,
    exp_flags,
) = sys.argv[1:16]
streams = int(streams)
df2_width = int(df2_width)

base = pathlib.Path('/data')
fixtures = base / 'source/data/bench'
suffix_path = (
    pathlib.Path('/work') / (fixture + '.ids')
    if fixture in ('technical-prose', 'code', 'structured', 'extended-prose', 'extended-code', 'extended-structured')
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
    workers,
    '--adapt-swaps',
    swaps,
    '--prefill-cpu-share',
    '0',
]
if profile == 'on':
    args += ['--expert-profile', '/data/profile.bin']

exp_parts = []
if exp_flags not in ('', 'none', '-'):
    exp_parts.extend(p for p in exp_flags.split(',') if p)
if df2_width > 0:
    args += ['--dflash2', '/dflash2']
    if not any(p.startswith('df2_max_t=') for p in exp_parts):
        exp_parts.insert(0, f'df2_max_t={df2_width}')
if exp_parts:
    args += ['--exp', ','.join(exp_parts)]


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
    )


with open('logs/' + tag + '.engine', 'w') as err:
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith('READY'):
            break
    else:
        raise RuntimeError('missing READY')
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
    for line in proc.stdout:
        if line.startswith('T '):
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
