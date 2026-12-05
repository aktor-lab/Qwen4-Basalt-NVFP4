"""Internal run wire benchmark, with no server-layer answer reserve."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from model_file import ModelFile

TAG, ARM, MODE, STREAMS = sys.argv[1:]
STREAMS = int(STREAMS)
CONTEXT, NEW = 2048, 128
MODEL = '/data/models/Qwen4-35B-A3B-NVFP4.basalt'
BASELINE = '/baseline/2e96af17a7af1efdc5549f0eb91113dbdc2f22e9ae50f526ab0f91fa9d2d4b59/basalt'
EXP = 'a3b_down_stream_min=65,host_moe_plan=0'
if ARM == 'B':
    EXP += ',mmap_willneed=1'
if MODE == 'df2':
    EXP += ',df2_max_t=16,df2_solo_policy=0'
ARGS = [
    BASELINE if ARM == 'A' else '/work/cas/candidate', '--serve', '--gpu', '0', '--model', MODEL,
    '--max-running', str(STREAMS), '--max-context', '8192', '--spec', '8', '--expert-profile',
    '/work/qwen4exp-40x256.prof', '--expert-cache', '128', '--adapt-swaps', '0', '--peer-adapt-swaps', '0',
    '--kv', 'int8', '--kv-resident', '0', '--ple-io', 'direct', '--suffix-draft', '0', '--prompt-cache', '0',
    '--mmap-experts', '--ram-reserve-mib', '6144', '--vram-reserve-mib', '1024', '--checkpoint-pool-mib', '0',
    '--pool-workers', '8', '--prefill-cpu-share', '0', '--exp', EXP,
    *(['--drafter', 'mtp'] if MODE == 'mtp' else ['--dflash2', '/dflash2']),
]
PADDING = Path('padding.ids').read_text().strip().split(',')
SEPARATOR = Path('separator.ids').read_text().strip().split(',')


def expert_residency():
    """Sample 128 KiB every 64 MiB with mincore. The mapping is never read."""
    offset, length = ModelFile(MODEL).section('experts')
    page = os.sysconf('SC_PAGE_SIZE')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = ctypes.c_void_p
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    check_bytes, stride = 128 << 10, 64 << 20
    vector = (ctypes.c_ubyte * (check_bytes // page))()
    with open(MODEL, 'rb') as file:
        address = libc.mmap(None, length, 0, 1, file.fileno(), offset)
        if address == ctypes.c_void_p(-1).value:
            return {'error': ctypes.get_errno()}
        try:
            resident, sampled = 0, 0
            for at in range(0, length - check_bytes + 1, stride):
                if libc.mincore(address + at, check_bytes, vector) != 0:
                    return {'error': ctypes.get_errno()}
                resident += sum(value & 1 for value in vector)
                sampled += len(vector)
            return {'resident': resident, 'sampled': sampled}
        finally:
            libc.munmap(address, length)


def arc():
    wanted = {'size', 'hits', 'misses', 'demand_data_hits', 'demand_data_misses', 'prefetch_data_hits', 'prefetch_data_misses'}
    path = Path('/proc/spl/kstat/zfs/arcstats')
    if not path.exists():
        return {}
    fields = [line.split() for line in path.read_text().splitlines()[2:]]
    return {key: int(value) for key, _, value in fields if key in wanted}


def memory(process):
    status = Path(f'/proc/{process.pid}/status').read_text()
    fields = dict(re.findall(r'^(VmRSS|VmHWM|RssAnon|RssFile|VmSwap):\s+(\d+) kB', status, re.M))
    for key in ('memory.current', 'memory.peak', 'memory.swap.current'):
        fields[key] = int(Path('/sys/fs/cgroup', key).read_text()) // 1024
    return {key: int(value) for key, value in fields.items()}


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
    finished = {}
    admissions = []
    admitted = set()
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
    writer.join(timeout=1)
    assert len(finished) == len(admissions) == STREAMS and (STREAMS == 1 or overlap), (finished, admissions, admitted)
    for i, ids in enumerate(outputs):
        count, finish, _ = finished[i]
        assert len(ids) == count and (count == NEW or (count > 1 and finish == 'stop')), (i, len(ids), finished[i])
        assert times[i][-1] > times[i][0], (i, len(ids), finished[i])
    rates = [(len(t) - 1) / (t[-1] - t[0]) for t in times]
    return dict(
        fixture=fixture, phase=phase, prompt_tokens=[CONTEXT] * STREAMS,
        prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in items], output_ids=outputs,
        decode_tps=sum(rates), stream_decode_tps=rates, ttft_s=[t[0] - start for t in times],
        complete_s=max(t[-1] for t in times) - start, engine_done=finished, admission_lines=admissions,
        memory_kib=memory(process),
    )


def main():
    pre_cache, pre_arc = expert_residency(), arc()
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
            ready_arc = arc()
            h0 = request(process, 0, 'chat')
            h0_arc, h0_cache = arc(), expert_residency()
            warm = [request(process, phase, fixture) for phase, fixture in enumerate(('chat', 'thinking', 'code') * 2, 1)]
            final_arc, final_cache = arc(), expert_residency()
            process.stdin.write('QUIT\n')
            process.stdin.flush()
            assert process.wait(timeout=45) == 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    log = Path(f'logs/{TAG}.engine').read_text()
    advice = re.search(r'mmap_willneed: advised (\d+) experts, ([\d.]+) MiB in ([\d.]+) s', log)
    drafts = re.findall(r'drafts accepted (\d+) of (\d+)', log)
    assert bool(advice) == (ARM == 'B')
    assert not advice or int(advice[1]) > 0
    assert not any(word in log for word in ('SIGSEGV', 'preempted at', 'illegal memory access', 'out of memory'))
    assert drafts and sum(int(offered) for _, offered in drafts) > 0
    print(json.dumps(dict(
        tag=TAG, arm=ARM, mode=MODE, streams=STREAMS, args=ARGS, answer_room=0,
        startup_s=ready_time-launched, advice_seconds=float(advice[3]) if advice else 0,
        advised_mib=float(advice[2]) if advice else 0, arc=[pre_arc, ready_arc, h0_arc, final_arc],
        expert_linux_cache=[pre_cache, h0_cache, final_cache],
        h0=h0, warm=warm, drafts=drafts,
    )), flush=True)


if __name__ == '__main__':
    main()
