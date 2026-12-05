"""Internal run c=4 batch parity worker on RTX 5060 Ti box (16 GB low-cache).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: tag engine slots drafter(spec0|dflash2_ext) exp_flags
"""
import json
import pathlib
import subprocess
import sys
import threading

import greedy_identity as gi

tag, engine, slots, drafter, exp_flags = sys.argv[1:6]
model = '/data/models/Qwen4-35B-A3B-NVFP4.basalt'
spec = '0' if drafter == 'spec0' else '8'

extra = [
    '--gpu', '0',
    '--spec', spec,
    '--kv', 'int8',
    '--max-running', '4',
    '--max-context', '8192',
    '--ple-io', 'direct',
    '--ram-reserve-mib', '6144',
    '--prompt-cache', '0',
    '--mmap-experts',
    '--kv-resident', '0',
    '--vram-reserve-mib', '1024',
    '--checkpoint-pool-mib', '0',
    '--expert-cache', slots,
    '--pool-workers', '8',
    '--adapt-swaps', '0',
    '--peer-adapt-swaps', '0',
    '--prefill-cpu-share', '0',
    '--suffix-draft', '0',
    '--expert-profile', '/work/qwen4exp-40x256.prof',
]
if drafter == 'dflash2_ext':
    extra += ['--dflash2', '/dflash2']
exp_parts = [p for p in exp_flags.split(',') if p] if exp_flags not in ('', 'none', '-') else []
if exp_parts:
    extra += ['--exp', ','.join(exp_parts)]

args = gi.build_args(model, extra)
fixtures = pathlib.Path('/data/source/data/bench')
names = ['conv', 'struct', 'prose', 'code']
prompts = [
    ((pathlib.Path('/work/code.ids') if name == 'code' else fixtures / (name + '.ids')).read_text().strip())
    for name in names
]

with open(f'logs/{tag}.err', 'w') as err:
    proc = subprocess.Popen([engine, '--serve', *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith('READY'):
            break
    else:
        raise SystemExit(2)

    def submit():
        for i, p in enumerate(prompts):
            more = ' more=1' if i + 1 < len(prompts) else ''
            proc.stdin.write(f'BGEN {i} 128 temperature=0{more} {p}\n')
            proc.stdin.flush()

    threading.Thread(target=submit, daemon=True).start()
    outputs = [[] for _ in prompts]
    admissions = []
    admitted = []
    dones = {}
    overlap = False
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] in ('ERR', 'BWAIT', 'BPREEMPT'):
            proc.kill()
            print('HARNESS-ABORT: ' + line.strip()[:300], file=sys.stderr, flush=True)
            raise SystemExit(2)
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
            outputs[slot].extend(map(int, ids_out))
            if len(admitted) == len(prompts) and not dones:
                overlap = True
        if fields[0] == 'BDONE':
            dones[int(fields[1])] = line.strip()
        if len(dones) == len(prompts):
            break
    proc.stdin.write('QUIT\n')
    proc.stdin.flush()
    proc.wait(timeout=120)
    assert overlap and len(admissions) == 4 and all(0 < len(o) <= 128 for o in outputs)

print(json.dumps(dict(
    authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
    tag=tag,
    engine=engine,
    slots=int(slots),
    mode='batch',
    drafter=drafter,
    exp_flags=','.join(exp_parts),
    args=args,
    fixtures=names,
    output_ids=outputs,
)))
