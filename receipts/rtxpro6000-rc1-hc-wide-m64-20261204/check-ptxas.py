#!/usr/bin/env python3
"""Compare installed RC1 ptxas records with internal run, including unrebuilt CUDA objects."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RC1 = Path("/scratch/work/optbot84")
OLD_LOG, NEW_LOG = RC1 / "basalt-ptxas.log", ROOT / "wrapper.log"
LIMIT = 101376
FIELDS = ("stack", "spill_stores", "spill_loads")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def resources(path):
    result = {}
    unit, func = None, None
    for line in path.read_text().splitlines():
        if line.startswith("["):
            match = re.search(r"Building CUDA object ((?:\S+/)?CMakeFiles/\S+\.cu\.o)", line)
            unit = match[1] if match else None
            func = None
            if unit is not None:
                result[unit] = {}
        if unit is None:
            continue
        match = re.search(r"Function properties for (\S+)", line)
        if match:
            name = re.sub(r"(_cu_)[0-9a-f]{8}", r"\1", match[1])
            func = re.sub(r"(_(?:INTERNAL|GLOBAL__N_)_)[0-9a-f]{8}", r"\1", name)
        if func is None:
            continue
        match = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if match:
            result[unit][func] = dict(zip(FIELDS, map(int, match.groups())), smem=0, registers=0)
        match = re.search(r"Used (\d+) registers", line)
        if match and func in result[unit]:
            result[unit][func]["registers"] = int(match[1])
        match = re.search(r"(\d+) bytes smem", line)
        if match and func in result[unit]:
            result[unit][func]["smem"] = int(match[1])
    return result

old = resources(OLD_LOG)
new = resources(NEW_LOG)
unknown, added, missing, increases = [], [], [], []
identical = 0
host_only = []
wide = None
max_static = 0
for unit in sorted(old.keys() | new.keys()):
    before, after = old.get(unit, {}), new.get(unit, {})
    old_object, new_object = RC1 / "build" / unit, ROOT / "build" / unit
    if old_object.is_file() and new_object.is_file() and sha(old_object) == sha(new_object):
        after = before
        identical += 1
    elif unit in old and unit in new and not before and not after:
        for obj in (old_object, new_object):
            dump = subprocess.run(["cuobjdump", "--dump-resource-usage", str(obj)], text=True,
                                  capture_output=True, check=True).stdout
            if re.search(r"Function\s+\S+:", dump):
                unknown.append(unit)
                break
        else:
            host_only.append(unit)
    elif not after:
        unknown.append(unit)
        continue
    for func, vals in after.items():
        prev = before.get(func, {key: 0 for key in FIELDS})
        if func not in before:
            added.append(dict(unit=unit, function=func, **vals))
        if any(vals[key] > prev[key] for key in FIELDS):
            increases.append(dict(unit=unit, function=func, before=prev, after=vals))
        if "hc_fused_wide_kernel" in func:
            wide = dict(**vals, dynamic_smem=72 * 1024, total_smem=72 * 1024 + vals["smem"])
        max_static = max(max_static, vals["smem"])
    for func in before.keys() - after.keys():
        missing.append(dict(unit=unit, function=func, before=before[func]))
missing_risky = [e for e in missing if any(e["before"][k] for k in FIELDS)]
passed = (bool(wide) and wide["total_smem"] <= LIMIT and max_static <= LIMIT
          and not unknown and not increases and not missing_risky)
result = dict(passed=passed, arch="sm_120a", toolchain="CUDA 13.0.88 / GCC 13.3.0",
              baseline_commit="4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
              compare_units=len(old.keys() | new.keys()), identical_objects=identical,
              max_smem_limit=LIMIT, max_static_smem=max_static,
              wide=wide, no_device_function_units=host_only, unknown_units=unknown, added_records=added, removed_records=missing,
              increased_stack_or_spills=increases, removed_nonzero_records=missing_risky,
              baseline_ptxas_sha256=sha(OLD_LOG), candidate_ptxas_sha256=sha(NEW_LOG))
(ROOT / "tier0.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if not isinstance(value, list)}, indent=2))
for key, value in result.items():
    if isinstance(value, list):
        print(f"{key}: {len(value)}")
        for issue in value[:5]:
            print(issue)
sys.exit(0 if passed else 1)
