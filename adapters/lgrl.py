"""Author-provided LGRL on the common MVMLC fold protocol."""
import json
import math
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.io
import torch

from adapters import baseline_context
from common.io import seed_everything
from common.metrics import evaluate_multilabel


def _convert(data_path, fold_path, index_path, fold_idx, training_ratio, val_ratio):
    from MLdateset import MultiViewData
    data = scipy.io.loadmat(data_path)
    views = tuple(np.asarray(v) for v in data['X'].flat)
    labels = np.asarray(data['label'], dtype=np.float32)
    n = views[0].shape[0] if views[0].shape[0] in labels.shape else views[0].shape[1]
    if labels.shape[0] != n:
        labels = labels.T
    if labels.min() == -1:
        labels = (labels + 1) * 0.5
    views = tuple(v if v.shape[0] == n else v.T for v in views)
    if labels.shape[0] != n or any(v.shape[0] != n for v in views):
        raise ValueError('Mismatched dataset sample axes')
    if not np.isin(labels, (0, 1)).all():
        raise ValueError('Expected binary labels')
    raw = MultiViewData(views, labels, tuple(f'view_{i+1}' for i in range(len(views))))
    del data

    folds = scipy.io.loadmat(fold_path)
    order = folds['folds_sample_index'][0, fold_idx].reshape(-1).astype(np.int64) - 1
    vm = np.asarray(folds['folds_data'][0, fold_idx])
    lm = np.asarray(folds['folds_label'][0, fold_idx])
    if order.size != n or np.any(order < 0) or np.any(order >= n) or np.unique(order).size != n:
        raise ValueError('Invalid fold permutation')
    if vm.shape != (n, len(views)) or lm.shape != labels.shape:
        raise ValueError('Unexpected fold mask shape')
    nt = math.ceil(n * training_ratio)
    nv = math.ceil(n * val_ratio)
    parts = dict(train=order[:nt], val=order[nt:nt+nv], test=order[nt+nv:])
    payload = {'label_M': lm[parts['train']]}
    for name, ids in parts.items():
        payload[f'{name}_indices'] = ids
        payload[f'mask_{name}'] = vm[ids]
    scipy.io.savemat(index_path, payload)
    return raw


def run_fold(data_path, fold_path, dataset, fold_idx, *, epochs=None,
             batch_size=None, lr=None, patience=None, seed=42, num_workers=0,
             training_ratio=0.7, val_ratio=0.15, device='cuda:0'):
    with baseline_context('lgrl'):
        import train
        from MLdateset import load_split
        from evaluate import TensorPartition, predict_partition, partition_metrics, load_checkpoint
        from model import LGIMVML

        seed_everything(seed)
        dev = torch.device(device)
        cfg = dict(epochs=30 if epochs is None else int(epochs),
                   batch_size=128 if batch_size is None else int(batch_size),
                   patience=10 if patience is None else max(0, int(patience)),
                   lr=float(train.LEARNING_RATE), weight_decay=float(train.WEIGHT_DECAY),
                   ema_decay=float(train.EMA_DECAY))
        if lr is not None and lr != cfg['lr']:
            raise ValueError('LGRL uses author-provided learning rate; omit --lr')
        if cfg['epochs'] < 1 or cfg['batch_size'] < 1:
            raise ValueError('epochs and batch_size must be positive')
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix='lgrl_fold_') as tmp:
            out = Path(tmp)
            index_path = out / 'index.mat'
            raw = _convert(data_path, fold_path, index_path, fold_idx, training_ratio, val_ratio)
            args = SimpleNamespace(**cfg, dataset=dataset, seed=seed, out=out,
                                   data=Path(data_path), index=index_path,
                                   label_missing_rate=float(1 - scipy.io.loadmat(index_path)['label_M'].mean()),
                                   feature_missing_rate=0.5, threads=torch.get_num_threads())
            split = load_split(raw, index_path, include_test=False)
            train.fit(args, split, dev)
            report = json.loads((out / 'validation.json').read_text(encoding='utf-8'))
            checkpoint = load_checkpoint(out / 'best.pt')
            del split
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            split = load_split(raw, index_path, include_test=True)
            model = LGIMVML(split.view_dims, split.n_labels).to(dev)
            model.load_state_dict(checkpoint['model'])
            test = TensorPartition(split.test, dev)
            pred = predict_partition(model, test, cfg['batch_size'])
            official_test = partition_metrics(test, pred)
            metrics = evaluate_multilabel(pred, split.test.labels)
            validation = dict(report['validation'])
            validation['macro_f1'] = validation.pop('Macro-F1')
            validation['micro_f1'] = validation.pop('Micro-F1')
            return dict(method='lgrl', dataset=dataset, fold=fold_idx, seed=seed,
                        best_epoch=int(report['best_epoch'])-1,
                        epochs_run=int(report['epochs_run']), hyperparams=cfg,
                        elapsed_seconds=round(time.monotonic()-start, 2),
                        validation=validation, test=metrics,
                        author_test=official_test, preprocessing=split.metadata)
