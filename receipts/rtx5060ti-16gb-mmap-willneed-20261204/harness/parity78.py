"""Compare against the earlier run's repeated pinned device-planner oracles."""
import json
from pathlib import Path
import re
import subprocess

results = []
for mode, spec, drafter in [('s0', '0', 'none'), ('mtp8', '8', 'mtp'), ('df2t16', '8', 'df2')]:
    exp = 'a3b_down_stream_min=65,host_moe_plan=0,mmap_willneed=1'
    if drafter == 'df2':
        exp += ',df2_max_t=16,df2_solo_policy=0'
    oracle = Path(f'oracle/S128-batch-{mode}-D-det1-A.json')
    expected = json.loads(oracle.read_text())['output_ids']
    repeat = json.loads(oracle.with_name(oracle.name.replace('-A.json', '-B.json')).read_text())['output_ids']
    assert expected == repeat and [len(ids) for ids in expected] == [128] * 4
    tag = f'parity-{mode}'
    subprocess.run(['bash', 'run-arm.sh', 'identity.py', tag, '/work/cas/candidate', '128', spec, drafter, 'batch', '1', exp], check=True)
    actual = json.loads(Path(f'logs/{tag}.json').read_text())['output_ids']
    log = Path(f'logs/{tag}.err').read_text()
    same = sum(x == y for a, b in zip(expected, actual) for x, y in zip(a, b))
    first_diff = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) if len(a) != len(b) else None) for a, b in zip(expected, actual)]
    advice = re.search(r'mmap_willneed: advised (\d+) experts, ([\d.]+) MiB in ([\d.]+) s', log)
    groups = re.findall(r'round groups: 1 groups x(\d+), 2 groups x(\d+), 3 groups x(\d+), 4 groups x(\d+)', log)
    hits = re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', log)
    offers = re.findall(r'drafts accepted (\d+) of (\d+)', log)
    misses = sum(int(n) - int(h) for h, n in hits)
    result = dict(mode=mode, same=same, total=512, first_diff=first_diff, advice=advice.groups() if advice else None, groups=groups, misses=misses, drafts=offers, passed=expected == actual)
    results.append(result)
    Path('logs/parity-summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    assert expected == actual, 'token-ID parity failed'
    assert advice and int(advice[1]) > 0 and groups and misses > 0
    assert 'captured the batch window for 4 rows' in log and 'the MoE tail planned on the device' in log
    assert drafter == 'none' or sum(int(o) for _, o in offers) > 0
