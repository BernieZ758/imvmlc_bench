"""Aggregate per-fold JSON results into Markdown / LaTeX mean ± std tables."""
import argparse
import json
from pathlib import Path
import numpy as np

from .io import DATASETS


def collect_records(save_dir, setting):
    root = Path(save_dir)
    records = {}
    if not root.is_dir():
        return records
    for method_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        method = method_dir.name
        for ds in DATASETS:
            ds_dir = method_dir / f'{ds}_{setting}'
            if not ds_dir.is_dir():
                continue
            folds = []
            for fp in sorted(ds_dir.glob('fold*.json')):
                try:
                    data = json.loads(fp.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data.get('test'), dict):
                    folds.append(data['test'])
            if folds:
                records.setdefault(method, {})[ds] = folds
    return records


def format_cell(values, latex=False):
    if not values:
        return '—'
    arr = np.asarray(values, dtype=np.float64) * 100.0
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    sep = ' $\\pm$ ' if latex else ' ± '
    return f'{mean:.2f}{sep}{std:.2f} (n={len(arr)})' if not latex else f'{mean:.2f}{sep}{std:.2f}'


def render_table(records, metric, latex=False):
    methods = sorted(records.keys())
    headers = ['Method', *DATASETS, '5-Avg']
    lines = []
    if latex:
        lines.append(f'% Metric: {metric}')
        lines.append(' & '.join(headers) + ' \\\\')
        lines.append('\\hline')
    else:
        lines.append(f'### {metric} (mean ± std, %)')
        lines.append('| ' + ' | '.join(headers) + ' |')
        lines.append('|---|' + '|'.join(['---:'] * (len(DATASETS) + 1)) + '|')

    for method in methods:
        ds_map = records[method]
        row_cells = [method]
        ds_means = []
        for ds in DATASETS:
            folds = ds_map.get(ds, [])
            vals = [f[metric] for f in folds if metric in f and f[metric] is not None]
            if vals:
                ds_means.append(float(np.mean(vals)) * 100.0)
            row_cells.append(format_cell(vals, latex=latex))
        avg_cell = f'{np.mean(ds_means):.2f}' if len(ds_means) == len(DATASETS) else (
            f'{np.mean(ds_means):.2f}*' if ds_means else '—'
        )
        row_cells.append(avg_cell)
        if latex:
            lines.append(' & '.join(row_cells) + ' \\\\')
        else:
            lines.append('| ' + ' | '.join(row_cells) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Summarize multi-fold iMvMLC baseline results')
    parser.add_argument('--save_dir', default='results')
    parser.add_argument('--setting', default='vm0.5_lm0.5_tr0.7')
    parser.add_argument('--metrics', nargs='+', default=['AP', '1-RL', 'AUC', '1-OE', '1-HL', '1-Cov'])
    parser.add_argument('--latex', action='store_true')
    args = parser.parse_args()

    records = collect_records(args.save_dir, args.setting)
    if not records:
        print(f'No fold results found under {args.save_dir} for setting {args.setting}.')
        return
    for metric in args.metrics:
        print(render_table(records, metric, latex=args.latex))
        print()


if __name__ == '__main__':
    main()
