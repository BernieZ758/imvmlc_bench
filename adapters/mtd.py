"""Adapter for MTD (NeurIPS 2023)."""
import copy
import time
import numpy as np
import torch
from torch.optim import SGD

from adapters import baseline_context
from common.io import log_epoch, seed_everything
from common.metrics import evaluate_multilabel, selection_score


def _eval_split(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, label, inc_V_ind, _ in loader:
            data = [v.to(device) for v in data]
            inc_V_ind = inc_V_ind.float().to(device)
            _, pred, _, _, _ = model(data, inc_V_ind, mode='test', sigma=0)
            preds.append(pred.cpu().numpy())
            labels.append(label.numpy())
    return evaluate_multilabel(np.concatenate(preds, axis=0), np.concatenate(labels, axis=0))


def run_fold(
    data_path,
    fold_path,
    dataset,
    fold_idx,
    *,
    epochs=None,
    batch_size=None,
    lr=None,
    patience=None,
    seed=42,
    num_workers=0,
    training_ratio=0.7,
    val_ratio=0.15,
    device='cuda:0',
):
    with baseline_context('mtd'):
        import MLdataset
        from model import get_model
        from myloss import Loss

        seed_everything(seed)
        dev = torch.device(device)

        cfg = {
            'epochs': int(epochs if epochs is not None else 200),
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 0.1),
            'patience': int(patience if patience is not None else 30),
            'momentum': 0.9,
            'n_z': 512,
            'alpha': 1e-4,
            'beta': 1e-3 if dataset == 'mirflickr' else 1e-4,
            'gamma': 0.1,
            'sigma': 0.25,
        }

        train_loader, train_ds = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='train', batch_size=cfg['batch_size'],
            shuffle=False, num_workers=num_workers,
        )
        val_loader, _ = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='val', batch_size=cfg['batch_size'],
            shuffle=False, num_workers=num_workers,
        )
        test_loader, _ = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='test', batch_size=cfg['batch_size'],
            shuffle=False, num_workers=num_workers,
        )

        model = get_model(n_stacks=4, n_input=train_ds.d_list, n_z=cfg['n_z'], Nlabel=train_ds.classes_num, device=dev)
        loss_model = Loss(0.2, train_ds.classes_num, dev)
        optimizer = SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'])

        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        best_state = copy.deepcopy(model.state_dict())
        start_time = time.monotonic()
        epochs_run = 0

        for epoch in range(cfg['epochs']):
            model.train()
            for data, label, inc_V_ind, inc_L_ind in train_loader:
                data = [v.to(dev) for v in data]
                label = label.to(dev)
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)

                x_bar_list, target_pre, fusion_z, share_zs, viewsp_zs = model(
                    data, inc_V_ind, mode='train', sigma=cfg['sigma']
                )
                loss_cont = loss_model.cont_loss(share_zs, viewsp_zs, inc_V_ind)
                loss_cl = loss_model.weighted_BCE_loss(target_pre, label, inc_L_ind)
                loss_lgp = loss_model.label_graph2(fusion_z, label, inc_L_ind)
                loss_ae = sum(loss_model.wmse_loss(x_bar, data[iv], inc_V_ind[:, iv]) for iv, x_bar in enumerate(x_bar_list))
                loss = loss_cl + loss_cont * cfg['beta'] + cfg['gamma'] * loss_ae + loss_lgp * cfg['alpha']

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            epochs_run = epoch + 1
            val_metrics = _eval_split(model, val_loader, dev)
            score = selection_score(val_metrics)
            if score >= best_score:
                best_score, best_epoch, best_val = score, epoch, val_metrics
                best_state = copy.deepcopy(model.state_dict())
            stopping = cfg['patience'] > 0 and (epoch - best_epoch) >= cfg['patience']
            log_epoch('mtd', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping)
            if stopping:
                print(f'  [mtd/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, dev)
        return {
            'method': 'mtd',
            'dataset': dataset,
            'fold': fold_idx,
            'seed': seed,
            'hyperparams': cfg,
            'best_epoch': best_epoch,
            'epochs_run': epochs_run,
            'elapsed_seconds': round(time.monotonic() - start_time, 2),
            'validation': best_val,
            'test': test_metrics,
        }
