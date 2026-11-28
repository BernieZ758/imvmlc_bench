# iMvMLC Baselines Benchmark (70/15/15 Official Protocol)

Unified PyTorch baseline benchmark repository for **Dual-Missing Incomplete Multi-View Multi-Label Classification** (50% missing views + 50% missing training labels, official 70%/15%/15% train/val/test folds).

> `.gitignore` strictly excludes `*.mat`, `*.pt`, `*.pth`, `results/`, `data/`, and `logs/` so datasets and checkpoints are never committed to GitHub.

## Baselines Included

| Method | Venue | Year | Source |
|---|---|---:|---|
| `scsd` | ICLR | 2026 | `xuy11/SCSD` |
| `pcve` | ICLR | 2026 | `justsmart/PCVE` |
| `v2l` | IEEE TPAMI | 2026 | `justsmart/V2L` |
| `rank` | IEEE TPAMI | 2025 | `justsmart/RANK` |
| `sip` | ICML | 2024 | `justsmart/SIP` |
| `updgd_net` | ACM MM | 2024 | `aba122/UPDGD-Net` |
| `tsien` | AAAI | 2024 | `KevinTan10/TSIEN` |
| `mtd` | NeurIPS | 2023 | `justsmart/MTD` |

## Unified Protocol Guarantees

- **Same splits & masks**: All 8 methods load the exact same `MVMLC-DATA` `.mat` and `MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat` with strict `70% / 15% / 15%` (`train / val / test`).
- **Validation-locked selection**: Every baseline selects its best epoch strictly on the `15%` validation split by `AP + 1-RL + AUC`, then evaluates the `15%` test split once.
- **Same metric implementation**: All results are computed by `common/metrics.py` (`AP`, `1-HL`, `1-RL`, `AUC`, `1-OE`, `1-Cov`, `macro_f1`, `micro_f1`).
- **Colab resume-friendly**: Completed `fold{k}.json` files are automatically skipped unless `--overwrite` is passed.

## Quick Commands

### Local 2-epoch smoke test (Corel5k fold 0)

```bash
python run_baseline.py --method pcve --dataset corel5k --folds 0 --epochs 2 --data_dir /path/to/MVMLC-DATA --save_dir results
```

### Colab full 5-fold run

```bash
# Run one method on one dataset (5 folds)
python run_baseline.py --method scsd --dataset corel5k --folds 0 1 2 3 4 --data_dir /content/drive/MyDrive/imvmlc_exp/MVMLC-DATA --save_dir /content/drive/MyDrive/imvmlc_exp/results --summarize

# Run all 8 methods across all 5 datasets
python run_baseline.py --method all --dataset all --folds 0 1 2 3 4 --data_dir /content/drive/MyDrive/imvmlc_exp/MVMLC-DATA --save_dir /content/drive/MyDrive/imvmlc_exp/results --continue_on_error --summarize
```

### Generate Markdown / LaTeX summary tables anytime

```bash
python -m common.summarize --save_dir /content/drive/MyDrive/imvmlc_exp/results
python -m common.summarize --save_dir /content/drive/MyDrive/imvmlc_exp/results --latex
```
