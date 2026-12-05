"""Internal run cold 8K ABBA worker on RTX 5060 Ti box (RTX 5060 Ti 16 GB).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: tag ctx new drafter(spec0|dflash2_ext) slots fixture engine streams
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import threading
import time

tag, ctx, new, drafter, slots, fixture, engine, streams = sys.argv[1:9]
ctx_i, new_i, streams_i = int(ctx), int(new), int(streams)
spec = '0' if drafter == 'spec0' else '8'
exp_flags = 'a3b_down_stream_min=65,df2_max_t=8'

base = pathlib.Path('/data')
fixtures = base / 'source/data/bench'
suffix_path = pathlib.Path('/work') / (fixture + '.ids')
suffix = suffix_path.read_text().replace(',', ' ').split()
filler = pathlib.Path('/work/padding.ids').read_text().strip().split(',')
sep = pathlib.Path('/work/separator.ids').read_text().strip().split(',')
assert suffix[:3] == ['248045', '846', '198'] and suffix.count('248045') == 2
n = ctx_i - len(suffix) - len(sep)


def make_ids(stream):
    pos = (257 * stream) % len(filler)
    rotated = filler[pos:] + filler[:pos]
    body = (rotated * (n // len(filler) + 1))[:n]
    result = suffix[:3] + body + sep + suffix[3:]
    assert len(result) == ctx_i and all(t.isdecimal() for t in result)
    assert result.count('248045') == 2
    return result


args = [
    engine,
    '--serve',
    '--gpu', '0',
    '--model', '/data/models/Qwen4-35B-A3B-NVFP4.basalt',
    '--spec', spec,
    '--kv', 'int8',
    '--max-running', str(streams_i),
    '--max-context', str(ctx_i + max(512, new_i)),
    '--ple-io', 'direct',
    '--ram-reserve-mib', '6144',
    '--prompt-cache', '0',
    '--mmap-experts',
    '--kv-resident', '0',
    '--vram-reserve-mib', '1024',
    '--checkpoint-pool-mib', '0',
    '--expert-cache', slots,
    '--pool-workers', '8',
    '--prefill-cpu-share', '0',
    '--adapt-swaps', '0',
    '--peer-adapt-swaps', '0',
    '--suffix-draft', '0',
    '--expert-profile', '/work/qwen4exp-40x256.prof',
]
if drafter == 'dflash2_ext':
    args += ['--dflash2', '/dflash2']
args += ['--exp', exp_flags]


def parse_engine_stats():
    txt = pathlib.Path('logs/' + tag + '.engine').read_text(errors='replace')
    free_m = re.findall(r'(\d+)\s+MiB of VRAM free with everything loaded', txt)
    cache_m = re.findall(r'expert cache (\d+) slots', txt)
    acc_m = re.findall(r'drafts accepted (\d+) of (\d+)', txt)
    hits = [tuple(map(int, m)) for m in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)]
    acc_sum = sum(int(a) for a, _ in acc_m) if acc_m else 0
    off_sum = sum(int(o) for _, o in acc_m) if acc_m else 0
    return dict(
        free_vram_after_load_mib=int(free_m[-1]) if free_m else None,
        expert_cache_slots=int(cache_m[-1]) if cache_m else None,
        drafts_accepted=acc_sum,
        drafts_offered=off_sum,
        acceptance_rate=(acc_sum / off_sum) if off_sum > 0 else None,
        decode_hits=sum(a for a, _ in hits),
        decode_lookups=sum(b for _, b in hits),
        preempted=('preempted at' in txt),
        serve_lines=re.findall(r'basalt serve: .*', txt)[-6:],
    )


with open('logs/' + tag + '.engine', 'w') as err:
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith('READY'):
            break
    else:
        raise RuntimeError('missing READY')

    if streams_i > 1:
        prompts = [','.join(make_ids(i)) for i in range(streams_i)]

        def submit():
            for i, prompt in enumerate(prompts):
                more = ' more=1' if i + 1 < streams_i else ''
                proc.stdin.write(f'BGEN {i} {new_i} temperature=0{more} {prompt}\n')
                proc.stdin.flush()

        submit_time = time.monotonic()
        threading.Thread(target=submit, daemon=True).start()
        outputs = [[] for _ in range(streams_i)]
        timings = [[] for _ in range(streams_i)]
        admissions, admitted, dones, overlap = [], [], {}, False
        for line in proc.stdout:
            fields = line.split()
            if not fields:
                continue
            if fields[0] in ('ERR', 'BWAIT', 'BPREEMPT'):
                proc.kill()
                raise RuntimeError(line.strip())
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
                if len(admitted) == streams_i and not dones:
                    overlap = True
            if fields[0] == 'BDONE':
                dones[int(fields[1])] = line.strip()
            if len(dones) == streams_i:
                break
        end_time = time.monotonic()
        assert overlap and len(admissions) == streams_i and all(int(row.split()[2]) == ctx_i for row in admissions), admissions
        assert all(
            len(o) == int(dones[i].split()[2]) and (len(o) == new_i or (len(o) > 1 and dones[i].split()[3] == 'stop'))
            for i, o in enumerate(outputs)
        ), list(map(len, outputs))
        wall_rates = [(len(t) - 1) / (t[-1] - t[0]) for t in timings]
        eng_rates = [len(outputs[i]) * 1000.0 / float(dones[i].split()[4]) for i in range(streams_i)]
        total_out = sum(len(o) for o in outputs)
        e2e_wall_s = end_time - submit_time
        e2e_tps = total_out / e2e_wall_s
        proc.stdin.write('QUIT\n')
        proc.stdin.flush()
        proc.wait(timeout=30)
        stats = parse_engine_stats()
        print(json.dumps(dict(
            authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
            tag=tag, engine=engine, drafter=drafter, streams=streams_i, slots=int(slots),
            fixture=fixture, exp_flags=exp_flags, input_tokens=ctx_i,
            output_tokens=[len(o) for o in outputs], total_output_tokens=total_out,
            ttft_s=[t[0] - submit_time for t in timings],
            e2e_wall_s=e2e_wall_s, e2e_tps=e2e_tps,
            decode_tps=sum(wall_rates), engine_decode_tps=sum(eng_rates),
            stream_decode_tps=wall_rates, engine_stream_decode_tps=eng_rates,
            prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],
            output_ids=outputs,
            **stats,
        )), flush=True)
        sys.exit(0)

    ids = make_ids(0)
    prompt = ','.join(ids)
    start = time.monotonic()
    proc.stdin.write(f'GEN {new_i} temperature=0 {prompt}\n')
    proc.stdin.flush()
    times, out = [], []
    for line in proc.stdout:
        if line.startswith('T '):
            now = time.monotonic()
            for tok in line.split()[1:]:
                times.append(now)
                out.append(int(tok))
        if line.startswith('ERR'):
            raise RuntimeError(line.strip())
        if line.startswith('DONE'):
            break
    end_time = time.monotonic()
    assert (
        line.startswith('DONE')
        and len(out) == int(line.split()[1])
        and (len(out) == new_i or (len(out) > 1 and line.split()[5] == 'stop'))
        and int(line.split()[2]) == len(ids)
    ), (line, len(out))
    engine_tps = len(out) * 1000.0 / float(line.split()[4])
    wall_tps = (len(out) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else engine_tps
    e2e_wall_s = end_time - start
    e2e_tps = len(out) / e2e_wall_s
    proc.stdin.write('QUIT\n')
    proc.stdin.flush()
    proc.wait(timeout=30)
    stats = parse_engine_stats()
    print(json.dumps(dict(
        authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
        tag=tag, engine=engine, drafter=drafter, streams=1, slots=int(slots),
        fixture=fixture, exp_flags=exp_flags, input_tokens=len(ids),
        output_tokens=len(out), total_output_tokens=len(out),
        ttft_s=times[0] - start, e2e_wall_s=e2e_wall_s, e2e_tps=e2e_tps,
        decode_tps=wall_tps, engine_decode_tps=engine_tps,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        output_ids=out,
        **stats,
    )), flush=True)
