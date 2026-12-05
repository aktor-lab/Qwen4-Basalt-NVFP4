"""Internal run Tier-1 exact greedy parity worker (RTX 5060 Ti box 16 GB, RTX 5060 Ti).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: tag engine slots mode(solo|zeroslot) det(0|1) drafter(spec0|drafter_df2|dflash2_ext|drafter_df2_ext) exp_flags
"""
import json
import pathlib
import sys

import greedy_identity as gi

tag, engine, slots, mode, det, drafter, exp_flags = sys.argv[1:8]
model = '/data/models/Qwen4-35B-A3B-NVFP4.basalt'
spec = '0' if drafter == 'spec0' else '8'

extra = [
    '--gpu', '0',
    '--spec', spec,
    '--kv', 'int8',
    '--max-running', '1',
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

if drafter == 'drafter_df2':
    extra += ['--drafter', 'dflash2']
elif drafter == 'dflash2_ext':
    extra += ['--dflash2', '/dflash2']
elif drafter == 'drafter_df2_ext':
    extra += ['--drafter', 'dflash2', '--dflash2', '/dflash2']

if det == '1':
    extra.append('--deterministic-parity')

exp_parts = [p for p in exp_flags.split(',') if p] if exp_flags not in ('', 'none', '-') else []
if exp_parts:
    extra += ['--exp', ','.join(exp_parts)]

args = gi.build_args(model, extra)
fixtures = pathlib.Path('/data/source/data/bench')

if mode == 'solo':
    names = ['conv', 'struct', 'prose']
elif mode == 'zeroslot':
    names = ['conv', 'struct', 'prose', 'conv', 'struct', 'prose']
else:
    raise SystemExit(2)

prompts = [(fixtures / (name + '.ids')).read_text().strip() for name in names]
out = gi.run(tag, engine, args, prompts, 128, pathlib.Path('logs'))
if out is None:
    raise SystemExit(2)

print(json.dumps(dict(
    authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
    tag=tag,
    engine=engine,
    slots=int(slots),
    mode=mode,
    det=int(det),
    drafter=drafter,
    exp_flags=','.join(exp_parts),
    args=args,
    fixtures=names,
    output_ids=out,
)))
