import json
from pathlib import Path
import re
import sys

def scan(path):
    units = {}
    unit = None
    arch = None
    record = None
    for line in path.read_text().splitlines():
        if line.startswith('['):
            match = re.match(r'^\[[^]]+\] Building CUDA object (.*\.cu\.o)$', line)
            unit = match[1] if match else None
            if unit is not None:
                if unit in units:
                    raise ValueError(f'duplicate CUDA unit {unit}')
                units[unit] = {}
            arch = record = None
        if unit is None:
            continue
        entry = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if entry:
            arch = entry[2]
            record = None
        name = re.search(r'Function properties for (\S+)', line)
        if name:
            symbol = re.sub(r'(GLOBAL__N__|INTERNAL_)[0-9a-f]{8}_', r'\1', name[1])
            record = (arch, symbol)
            units[unit].setdefault(record, [0, 0, 0, 0])
        if record:
            for index, field in enumerate(('smem', 'stack frame', 'spill stores', 'spill loads')):
                value = re.search(rf'(\d+) bytes {field}', line)
                if value:
                    previous = units[unit][record][index]
                    units[unit][record][index] = max(previous, int(value[1]))
    return units

base, candidate = [scan(Path(x)) for x in sys.argv[1:]]
assert base and candidate
missing_units = sorted(candidate.keys() - base.keys())
removed_units = sorted(base.keys() - candidate.keys())
assert not missing_units, missing_units
increases = []
removed = []
added = []
for unit, records in candidate.items():
    for key, values in records.items():
        before = base[unit].get(key)
        if before is None:
            added.append((unit, key))
            before = [0, 0, 0, 0]
        if any(a > b for a, b in zip(values[1:], before[1:])):
            increases.append((unit, key, before, values))
    removed.extend((unit, key) for key in base[unit].keys() - records.keys())

def totals(units):
    rows = [r for unit in units.values() for r in unit.values()]
    return dict(cuda_units=len(units), functions=len(rows), max_static_smem_bytes=max(row[0] for row in rows),
                stack_bytes=sum(row[1] for row in rows), spill_stores_bytes=sum(row[2] for row in rows),
                spill_loads_bytes=sum(row[3] for row in rows))

receipt = dict(baseline=totals(base), candidate=totals(candidate), candidate_added_records=added,
               candidate_removed_records=removed, candidate_missing_units=removed_units,
               new_or_increased_stack_spill_records=increases, max_static_smem_limit_bytes=101376)
receipt['passed'] = receipt['candidate']['max_static_smem_bytes'] <= 101376 and not increases
print(json.dumps(receipt, indent=2))
sys.exit(not receipt['passed'])
