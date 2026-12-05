"""Run each controlled process-cold ABBA bracket in order, failing closed."""
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys

for mode in ('mtp', 'df2'):
    for streams in (1, 4, 8):
        for rep, arm in enumerate('ABBA'):
            tag = f'{mode}-c{streams}-{arm}{rep}'
            print('START', tag, flush=True)
            subprocess.run(['bash', 'run-arm.sh', 'measure78.py', tag, arm, mode, str(streams)], check=True)
            d = json.loads(Path(f'logs/{tag}.json').read_text())
            monitor = [[float(v) for v in row] for row in csv.reader(Path(f'logs/{tag}.monitor.csv').open())]
            print(tag, 'startup', round(d['startup_s'], 2), 'advice', d['advice_seconds'], 'H0', round(d['h0']['decode_tps'], 2),
                  'warm', round(statistics.median(r['decode_tps'] for r in d['warm']), 2),
                  'min available MiB', int(min(row[2] for row in monitor) / 1024),
                  'min VRAM MiB', int(min(row[6] for row in monitor)), flush=True)
