"""Summarize matched process-cold and warm internal run measurements."""
import argparse
import csv
import json
from pathlib import Path
import random
import re
from statistics import median


def metric(run, key):
    if key == 'warm_tps':
        return median(sample['decode_tps'] for sample in run['warm'])
    if key == 'h0_tps':
        return run['h0']['decode_tps']
    if key == 'h0_ttft_s':
        return max(run['h0']['ttft_s'])
    if key == 'launch_to_first_s':
        return run['startup_s'] + max(run['h0']['ttft_s'])
    if key == 'launch_to_complete_s':
        return run['startup_s'] + run['h0']['complete_s']
    return run[key]


def load_arm(path):
    run = json.loads(path.read_text())
    tag = run['tag']
    with path.with_name(f'{tag}.monitor.csv').open() as stream:
        monitor = [[float(v) for v in row] for row in csv.reader(stream)]
    log = path.with_name(f'{tag}.engine').read_text()
    prompt_lines = re.findall(r'prompt 2048 tokens = (\d+) reused \+ (\d+) read', log)
    expected = run['streams'] * (1 + len(run['warm']))
    assert len(prompt_lines) == expected and set(prompt_lines) == {('0', '2048')}, (tag, len(prompt_lines), expected, set(prompt_lines))
    memory = [sample['memory_kib'] for sample in [run['h0'], *run['warm']]]
    run['monitor'] = dict(
        root_free_bytes=int(min(row[1] for row in monitor)),
        min_host_available_mib=min(row[2] for row in monitor) / 1024,
        host_swap_in_pages=int(monitor[-1][4] - monitor[0][4]),
        host_swap_out_pages=int(monitor[-1][5] - monitor[0][5]),
        min_vram_mib=int(min(row[6] for row in monitor)),
        peak_temp_c=int(max(row[8] for row in monitor)),
        peak_rss_mib=max(m['VmHWM'] for m in memory) / 1024,
        peak_anon_mib=max(m['RssAnon'] for m in memory) / 1024,
        peak_swap_mib=max(m['VmSwap'] for m in memory) / 1024,
        peak_cgroup_memory_mib=max(m['memory.peak'] for m in memory) / 1024,
        peak_cgroup_swap_mib=max(m['memory.swap.current'] for m in memory) / 1024,
    )
    assert run['monitor']['root_free_bytes'] >= 16_000_000_000
    assert run['monitor']['min_host_available_mib'] >= 6144
    assert run['monitor']['peak_swap_mib'] == run['monitor']['peak_cgroup_swap_mib'] == 0
    return run


def points(runs):
    a = [runs[0], runs[3]]
    b = runs[1:3]
    result = {}
    for key in ('startup_s', 'advice_seconds', 'h0_tps', 'h0_ttft_s', 'warm_tps', 'launch_to_first_s', 'launch_to_complete_s'):
        av = [metric(run, key) for run in a]
        bv = [metric(run, key) for run in b]
        baseline, candidate = median(av), median(bv)
        result[key] = dict(A=baseline, B=candidate, delta_pct=100 * (candidate / baseline - 1) if baseline else None,
                           bracket=[metric(run, key) for run in runs])
    for ai, bi in ((0, 1), (3, 2)):
        assert runs[ai]['h0']['prompt_sha256'] == runs[bi]['h0']['prompt_sha256']
        assert [s['prompt_sha256'] for s in runs[ai]['warm']] == [s['prompt_sha256'] for s in runs[bi]['warm']]
    expected = [len(out) for sample in [a[0]['h0'], *a[0]['warm']] for out in sample['output_ids']]
    for run in runs:
        run['h0_ids_equal_to_A0'] = run['h0']['output_ids'] == a[0]['h0']['output_ids']
        run['warm_equal_batches_to_A0'] = sum(x['output_ids'] == y['output_ids'] for x, y in zip(run['warm'], a[0]['warm']))
        out_lengths = [len(out) for sample in [run['h0'], *run['warm']] for out in sample['output_ids']]
        run['output_length_positions_differ_to_A0'] = sum(x != y for x, y in zip(expected, out_lengths))
    result['guardrails'] = {key: [run['monitor'][key] for run in runs] for key in a[0]['monitor']}
    for phase, index in [('before', 0), ('after_h0', 1), ('after_warm', 2)]:
        result[f'linux_page_cache_{phase}_pct'] = [
            100 * run['expert_linux_cache'][index]['resident'] / run['expert_linux_cache'][index]['sampled'] for run in runs
        ]
    if all(len(run['arc']) == 4 and all('demand_data_misses' in snap for snap in run['arc']) for run in runs):
        result['arc_demand_misses'] = {stage: [run['arc'][end]['demand_data_misses'] - run['arc'][start]['demand_data_misses'] for run in runs]
                                       for stage, start, end in [('startup', 0, 1), ('h0', 1, 2), ('warm', 2, 3)]}
    result['h0_exact_all_arms'] = all(run['h0_ids_equal_to_A0'] for run in runs)
    result['warm_equal_batches_all_arms'] = [run['warm_equal_batches_to_A0'] for run in runs]
    result['different_completion_lengths'] = [run['output_length_positions_differ_to_A0'] for run in runs]
    for key in ('warm_tps', 'h0_tps'):
        strongest_a = max(metric(run, key) for run in a)
        weakest_b = min(metric(run, key) for run in b)
        result[key]['conservative_delta_pct'] = 100 * (weakest_b / strongest_a - 1)
    for key in ('h0_ttft_s', 'launch_to_first_s', 'launch_to_complete_s'):
        strongest_a = min(metric(run, key) for run in a)
        weakest_b = max(metric(run, key) for run in b)
        result[key]['conservative_delta_pct'] = 100 * (weakest_b / strongest_a - 1)
    result['h0_tokens_that_match_baseline'] = [sum(x == y for a_ids, r_ids in zip(a[0]['h0']['output_ids'], run['h0']['output_ids'])
                                                  for x, y in zip(a_ids, r_ids)) for run in runs]
    return result


def across_cells(cells, metric_name):
    """Resample complete cells. This describes this panel and cannot control ARC state."""
    rng = random.Random(78)
    effects = [values[metric_name]['delta_pct'] for values in cells.values()]
    resampled = sorted(median(rng.choices(effects, k=len(effects))) for _ in range(10_000))
    return dict(median_pct=median(effects), bootstrap_95_pct=[resampled[250], resampled[9749]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log_dir', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    cells = {}
    for mode in ('mtp', 'df2'):
        for c in (1, 4, 8):
            name = f'{mode}-c{c}'
            paths = [args.log_dir / f'{name}-{arm}{i}.json' for i, arm in enumerate('ABBA')]
            if args.partial and not all(p.is_file() and p.stat().st_size for p in paths):
                continue
            runs = [load_arm(p) for p in paths]
            cells[name] = points(runs)
    overall = {key: across_cells(cells, key) for key in ('startup_s', 'h0_tps', 'h0_ttft_s', 'warm_tps', 'launch_to_first_s', 'launch_to_complete_s')} if cells else {}
    print(json.dumps(dict(cells=cells, overall=overall), indent=2))


if __name__ == '__main__':
    main()
