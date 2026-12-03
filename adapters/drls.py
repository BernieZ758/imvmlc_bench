"""DRLS (CVPR 2025): author two-stage training on shared benchmark folds."""
import copy
import logging
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.optim import Adam
import yaml
from adapters import baseline_context
from common.io import seed_everything, log_epoch
from common.metrics import evaluate_multilabel, selection_score


@torch.no_grad()
def _evaluate(loader, encoder, model, device):
    encoder.eval()
    model.eval()
    preds, labels = [], []
    for views, y, mask, _ in loader:
        views = [v.to(device) for v in views]
        mask = mask.float().to(device)
        z, mu, sca, fmu, fsca, samples = encoder(views, mask=mask)
        out = model(views, z, samples, mu, sca, fmu, fsca, mask=mask)
        preds.append(out[8].cpu().numpy())
        labels.append(y.numpy())
    return evaluate_multilabel(np.concatenate(preds), np.concatenate(labels))


def run_fold(data_path, fold_path, dataset, fold_idx, *, epochs=None,
             batch_size=None, lr=None, patience=None, seed=42, num_workers=0,
             training_ratio=0.7, val_ratio=0.15, device='cuda:0'):
    # Upstream has explicit cuda:0 allocations; fail early rather than silently change device.
    if torch.device(device).type != 'cuda' or torch.device(device).index not in (None, 0):
        raise ValueError('DRLS upstream requires CUDA device 0')
    dev = torch.device('cuda:0')
    with baseline_context('drls') as repo:
        import MLdataset
        import train_twostage as upstream
        from model_new import get_model_second
        from model_VAE_new import VAE_consist, VAE_consist_encoder
        from myloss import Loss
        from utils import binary_adj
        cfg = yaml.safe_load((repo / 'config' / f'{dataset}.yaml').read_text())
        cfg.update(pre_epochs=0, patience=int(patience or 0))
        if epochs is not None: cfg['epochs_second'] = int(epochs)
        if batch_size is not None: cfg['batch_size'] = int(batch_size)
        if lr is not None: cfg['lr'] = float(lr)
        if min(cfg['epochs_first'], cfg['epochs_second'], cfg['batch_size']) <= 0:
            raise ValueError('Epochs and batch size must be positive')
        upstream.args = SimpleNamespace(**cfg)
        logger = logging.getLogger('drls.upstream')
        seed_everything(seed)
        fold_data = MLdataset.loadMfDIMvMlDataFromMat(str(data_path), str(fold_path), fold_idx)
        loaders = {}
        for mode in ('train', 'val', 'test'):
            loader, ds = MLdataset.getIncDataloader(
                str(data_path), str(fold_path), training_ratio=training_ratio,
                val_ratio=val_ratio, fold_idx=fold_idx, mode=mode,
                batch_size=cfg['batch_size'], shuffle=mode == 'train', num_workers=num_workers,
                fold_data=fold_data)
            loaders[mode] = loader
            if mode == 'train': train_ds = ds
        labels = torch.as_tensor(train_ds.cur_labels, dtype=torch.float32, device=dev)
        adj = labels.T @ labels
        adj = adj / (torch.diag(adj).unsqueeze(1) + 1e-10)
        adj.fill_diagonal_(0.)
        target = binary_adj(adj)
        n_cls = train_ds.classes_num
        first = VAE_consist(train_ds.d_list, cfg['z_dim'], n_cls).to(dev)
        second = get_model_second(train_ds.d_list, num_classes=n_cls, z_dim=cfg['z_dim'],
                                 adj=adj, inp=torch.eye(n_cls, device=dev), rand_seed=0)
        # Author model constructor seeds internally; restore fold seed for training.
        seed_everything(seed)
        loss = Loss()
        opt = Adam(first.parameters(), lr=cfg['lr'])
        start = time.monotonic()
        best_loss = float('inf')
        best_first = None
        best_first_epoch = 0
        for ep in range(cfg['epochs_first']):
            losses, first = upstream.train_first(loaders['train'], first, loss, opt, None, ep, logger)
            if losses.avg <= best_loss:
                best_loss = losses.avg
                best_first = copy.deepcopy(first.state_dict())
                best_first_epoch = ep
            if ep % 10 == 0 or ep + 1 == cfg['epochs_first']:
                print(f'  [drls/{dataset}/f{fold_idx}/stage1] ep {ep+1}/{cfg["epochs_first"]} loss={losses.avg:.5f}', flush=True)
        first.load_state_dict(best_first)
        encoder = VAE_consist_encoder(first).to(dev)
        opt = Adam([{'params': encoder.parameters(), 'lr': cfg['lr']/10},
                    {'params': list(second.get_VGAE_para()), 'lr': cfg['lr']*10},
                    {'params': list(second.get_other_para()), 'lr': cfg['lr']}])
        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        for ep in range(cfg['epochs_second']):
            _, second, encoder, predictions, embedding = upstream.train_second(
                loaders['train'], encoder, second, loss, opt, None, ep, logger, target)
            del predictions, embedding
            val = _evaluate(loaders['val'], encoder, second, dev)
            score = selection_score(val)
            if score >= best_score:
                best_score, best_epoch, best_val = score, ep, val
                best_state = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(second.state_dict()))
            stopping = cfg['patience'] > 0 and ep - best_epoch > cfg['patience']
            log_epoch('drls', dataset, fold_idx, ep, cfg['epochs_second'], val, best_epoch,
                      time.monotonic()-start, every=10, force=stopping, prefix='stage2')
            if stopping: break
        encoder.load_state_dict(best_state[0]); second.load_state_dict(best_state[1])
        return dict(method='drls', dataset=dataset, fold=fold_idx, seed=seed, hyperparams=cfg,
                    best_epoch=best_epoch, best_epoch_first=best_first_epoch, epochs_run=ep+1,
                    elapsed_seconds=round(time.monotonic()-start, 2), validation=best_val,
                    test=_evaluate(loaders['test'], encoder, second, dev))
