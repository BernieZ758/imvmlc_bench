"""Unified CLI runner for all 8 dual-missing iMvMLC baselines."""
import argparse
import gc
import json
from pathlib import Path
import sys
import traceback
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters import METHODS, get_adapter
from common.io import (
    DATASETS,
    is_fold_done,
    resolve_mvmlc_paths,
    result_path,
    save_fold_result,
    setting_tag,
)
from common.summarize import collect_records, render_table


def resolve_device(requested):
    if requested == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    return requested


def main():
    parser = argparse.ArgumentParser(description='Run unified iMvMLC baselines under 70/15/15 official folds')
    parser.add_argument('--method', nargs='+', choices=[*METHODS, 'all'], required=True)
    parser.add_argument('--dataset', nargs='+', choices=[*DATASETS, 'all'], required=True)
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--data_dir', required=True, help='Root directory containing <dataset>/*.mat folders')
    parser.add_argument('--save_dir', required=True, help='Directory where per-fold JSON results are saved')
    parser.add_argument('--mask_view_ratio', type=float, default=0.5)
    parser.add_argument('--mask_label_ratio', type=float, default=0.5)
    parser.add_argument('--training_sample_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--patience', type=int, default=None, help='Early stopping patience in epochs (<=0 disables; default is method-specific)')
    parser.add_argument('--seed_base', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--continue_on_error', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()

    methods = list(METHODS) if 'all' in args.method else list(dict.fromkeys(args.method))
    datasets = list(DATASETS) if 'all' in args.dataset else list(dict.fromkeys(args.dataset))
    device = resolve_device(args.device)
    failures = []

    for method in methods:
        adapter = get_adapter(method)
        for dataset in datasets:
            data_path, fold_path = resolve_mvmlc_paths(
                args.data_dir,
                dataset,
                args.mask_view_ratio,
                args.mask_label_ratio,
                args.training_sample_ratio,
            )
            for fold in args.folds:
                out_file = result_path(
                    args.save_dir,
                    method,
                    dataset,
                    fold,
                    args.mask_view_ratio,
                    args.mask_label_ratio,
                    args.training_sample_ratio,
                )
                if not args.overwrite and is_fold_done(out_file):
                    print(f'[SKIP] {method} | {dataset} | fold={fold} -> {out_file}', flush=True)
                    continue

                print(f'[RUN ] {method} | {dataset} | fold={fold} | device={device}', flush=True)
                try:
                    result = adapter.run_fold(
                        data_path,
                        fold_path,
                        dataset,
                        fold,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        patience=args.patience,
                        seed=args.seed_base + fold,
                        num_workers=args.num_workers,
                        training_ratio=args.training_sample_ratio,
                        val_ratio=args.val_ratio,
                        device=device,
                    )
                    save_fold_result(out_file, result)
                    t = result['test']
                    print(json.dumps({
                        'status': 'ok',
                        'method': method,
                        'dataset': dataset,
                        'fold': fold,
                        'best_epoch': result['best_epoch'],
                        'AP': round(t['AP'] * 100, 2),
                        '1-RL': round(t['1-RL'] * 100, 2),
                        'AUC': round(t['AUC'] * 100, 2),
                        '1-OE': round(t['1-OE'] * 100, 2),
                        'seconds': result['elapsed_seconds'],
                    }, ensure_ascii=False), flush=True)
                except Exception as exc:
                    traceback.print_exc()
                    failures.append(f'{method}/{dataset}/fold{fold}: {exc}')
                    if not args.continue_on_error:
                        raise
                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if args.summarize:
        setting = setting_tag(args.mask_view_ratio, args.mask_label_ratio, args.training_sample_ratio)
        records = collect_records(args.save_dir, setting)
        if records:
            print()
            for metric in ('AP', '1-RL', 'AUC', '1-OE'):
                print(render_table(records, metric))
                print()

    if failures:
        print('FAILURES:', failures, file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
