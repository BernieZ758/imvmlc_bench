"""Shared dataset path resolution, fold result I/O, and seeding utilities."""
import gc
import json
import os
import random
import tempfile
from pathlib import Path
import numpy as np
import scipy.io
from sklearn.preprocessing import StandardScaler
import torch

DATASETS = ('corel5k', 'pascal07', 'espgame', 'iaprtc12', 'mirflickr')


def _find_case_insensitive(parent, target_name):
    direct = parent / target_name
    if direct.exists():
        return direct
    if parent.is_dir():
        lowered = target_name.lower()
        for entry in parent.iterdir():
            if entry.name.lower() == lowered:
                return entry
    return direct


def resolve_mvmlc_paths(
    data_dir,
    dataset,
    mask_view_ratio=0.5,
    mask_label_ratio=0.5,
    training_sample_ratio=0.7,
):
    """Locate the raw six-view .mat and official dual-missing fold .mat for a dataset."""
    root = Path(data_dir)
    ds_dir = _find_case_insensitive(root, dataset)
    ds_name = ds_dir.name if ds_dir.exists() else dataset

    data_filename = f'{ds_name}_six_view.mat'
    fold_filename = (
        f'{ds_name}_six_view_MaskRatios_{mask_view_ratio}'
        f'_LabelMaskRatio_{mask_label_ratio}'
        f'_TraindataRatio_{training_sample_ratio}.mat'
    )
    data_path = _find_case_insensitive(ds_dir, data_filename)
    fold_path = _find_case_insensitive(ds_dir, fold_filename)

    missing = [str(p) for p in (data_path, fold_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f'Missing MVMLC dataset file(s) for "{dataset}" under {root}. '
            f'Expected: {data_path} and {fold_path}'
        )
    return data_path, fold_path


def setting_tag(mask_view_ratio=0.5, mask_label_ratio=0.5, training_sample_ratio=0.7):
    return f'vm{mask_view_ratio}_lm{mask_label_ratio}_tr{training_sample_ratio}'


def result_path(
    save_dir,
    method,
    dataset,
    fold,
    mask_view_ratio=0.5,
    mask_label_ratio=0.5,
    training_sample_ratio=0.7,
):
    tag = setting_tag(mask_view_ratio, mask_label_ratio, training_sample_ratio)
    return Path(save_dir) / method / f'{dataset}_{tag}' / f'fold{fold}.json'


def save_fold_result(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=path.parent, delete=False
    ) as staged:
        staged.write(content)
        temp_path = Path(staged.name)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def is_fold_done(path):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and isinstance(data.get('test'), dict) and 'AP' in data['test']


def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def log_epoch(
    method,
    dataset,
    fold_idx,
    epoch,
    total_epochs,
    val_metrics,
    best_epoch,
    elapsed,
    *,
    every=10,
    force=False,
    prefix=None,
):
    """Print flushed epoch progress at epoch 1, every N epochs, final epoch, or early stop."""
    if not (force or epoch == 0 or (epoch + 1) % every == 0 or (epoch + 1) == total_epochs):
        return
    tag = f'{method}/{dataset}/f{fold_idx}' + (f'/{prefix}' if prefix else '')
    print(
        f"  [{tag}] ep {epoch + 1}/{total_epochs} | "
        f"val AP={val_metrics['AP'] * 100:.2f} "
        f"1-RL={val_metrics['1-RL'] * 100:.2f} "
        f"AUC={val_metrics['AUC'] * 100:.2f} | "
        f"best_ep={best_epoch + 1} | {elapsed:.1f}s",
        flush=True,
    )


def load_dual_missing_mat(mat_path, fold_mat_path, fold_idx=0, fill_mode='zero'):
    """Low-RAM equivalent of loadMfDIMvMlDataFromMat (converts one view at a time to float32)."""
    data = scipy.io.loadmat(mat_path)
    raw_views = list(data['X'][0])
    labels = data['label'].astype(np.float32, copy=False)
    del data

    if labels.min() == -1:
        labels = (labels + 1.0) * 0.5
    if labels.shape[0] in raw_views[0].shape:
        total_sample_num = labels.shape[0]
    elif labels.shape[1] in raw_views[0].shape:
        total_sample_num = labels.shape[1]
    else:
        raise ValueError('Label dimensions do not match the number of samples')
    if total_sample_num != labels.shape[0]:
        labels = labels.T
    labels = np.ascontiguousarray(labels, dtype=np.float32)

    datafold = scipy.io.loadmat(fold_mat_path)
    inc_view_indicator = np.array(datafold['folds_data'][0, fold_idx], dtype=np.int32)
    inc_label_indicator = np.array(datafold['folds_label'][0, fold_idx], dtype=np.int32)
    sample_index = np.array(datafold['folds_sample_index'][0, fold_idx], dtype=np.int32).reshape(-1) - 1
    del datafold

    labels = labels[sample_index]
    inc_view_indicator = inc_view_indicator[sample_index]
    inc_label_indicator = inc_label_indicator[sample_index]
    assert inc_view_indicator.shape[0] == inc_label_indicator.shape[0] == sample_index.shape[0] == labels.shape[0]

    inc_mv_data = []
    for v in range(len(raw_views)):
        v_raw = raw_views[v]
        raw_views[v] = None
        if v_raw.shape[0] != total_sample_num:
            v_raw = v_raw.T
        v_arr = v_raw[sample_index, :].astype(np.float32, copy=False)
        del v_raw
        v_arr = StandardScaler(copy=False).fit_transform(v_arr)
        if v_arr.dtype != np.float32:
            v_arr = v_arr.astype(np.float32, copy=False)
        if fill_mode == 'zero':
            v_arr *= inc_view_indicator[:, v:v + 1]
        elif fill_mode == 'randn':
            missing = (inc_view_indicator[:, v] != 1)
            n_miss = int(missing.sum())
            if n_miss > 0:
                v_arr[missing] = np.random.randn(n_miss, v_arr.shape[1]).astype(np.float32)
        else:
            raise ValueError(f'Unknown fill_mode: {fill_mode}')
        inc_mv_data.append(np.ascontiguousarray(v_arr, dtype=np.float32))
    del raw_views

    inc_labels = (labels * inc_label_indicator).astype(np.float32, copy=False)
    gc.collect()
    return inc_mv_data, inc_labels, labels, inc_view_indicator, inc_label_indicator, total_sample_num
