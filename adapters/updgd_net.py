"""Adapter for UPDGD-Net (ACM MM 2024)."""
import copy
import time
import numpy as np
import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from adapters import baseline_context
from common.io import log_epoch, seed_everything
from common.metrics import evaluate_multilabel, selection_score


@torch.no_grad()
def _uncertainty(model, t_mc, loader, device):
    model.train()
    mean_preds, uncerts = [], []
    for data, _, inc_V_ind, _, _ in loader:
        data = [v.to(device) for v in data]
        inc_V_ind = inc_V_ind.float().to(device)
        sum_p = 0
        sum_sq = 0
        for _ in range(t_mc):
            pred, _, _, _ = model([v.clone() for v in data], mask=inc_V_ind.clone())
            p = pred[0].detach().cpu()
            sum_p = sum_p + p
            sum_sq = sum_sq + p.pow(2)
        mean_p = sum_p / t_mc
        unc = (sum_sq / t_mc) - mean_p.pow(2)
        mean_preds.append(mean_p)
        uncerts.append(unc)

    all_mean = torch.cat(mean_preds, dim=0)
    all_unc = torch.cat(uncerts, dim=0)
    min_val = all_unc.min(dim=0, keepdim=True).values
    max_val = all_unc.max(dim=0, keepdim=True).values
    unc_norm = (all_unc - min_val) / (max_val - min_val).clamp_min(1e-8)
    return unc_norm, all_mean


def _pseudo_label_indicator(uncert, inverted_inc_L_ind, ratio):
    inv_t = torch.as_tensor(inverted_inc_L_ind)
    flat_unc = uncert.flatten()
    flat_inv = inv_t.flatten()
    valid_unc = flat_unc[flat_inv.bool()]
    num_samples = min(int(ratio * valid_unc.size(0)), valid_unc.size(0))
    g = torch.zeros_like(inv_t)
    if num_samples > 0:
        _, selected = torch.topk(valid_unc, num_samples, largest=False, sorted=True)
        orig_idx = torch.nonzero(flat_inv, as_tuple=False).squeeze(-1)[selected]
        g.view(-1)[orig_idx] = 1
    return g


def _eval_split(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, label, inc_V_ind, _, _ in loader:
            data = [v.to(device) for v in data]
            inc_V_ind = inc_V_ind.float().to(device)
            pred, _, _, _ = model(data, mask=inc_V_ind)
            preds.append(pred[0].cpu().numpy())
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
    with baseline_context('updgd_net'):
        import MLdataset
        from model import get_model
        from myloss import Loss

        seed_everything(seed)
        dev = torch.device(device)

        cfg = {
            'epochs': int(epochs if epochs is not None else 500),
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 0.02),
            'patience': int(patience if patience is not None else 40),
            'momentum': 0.9,
            'd_model': 512,
            'n_layers': 6,
            'heads': 4,
            'dropout': 0.3,
            'exponent': 2,
            'alpha': 10.0,
            'beta': 0.1,
            'T': 5,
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

        model = get_model(
            len(train_ds.d_list), train_ds.d_list,
            d_model=cfg['d_model'], n_layers=cfg['n_layers'], heads=cfg['heads'],
            classes_num=train_ds.classes_num, dropout=cfg['dropout'],
            exponent=cfg['exponent'], device=dev,
        ).to(dev)
        loss_model = Loss()
        optimizer = SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'])
        scheduler = StepLR(optimizer, step_size=200, gamma=0.90)

        predict_y = torch.tensor(train_ds.cur_labels, dtype=torch.float32)
        origin_inc_L = train_ds.cur_inc_L_ind.copy()
        inverted_inc_L = np.logical_not(origin_inc_L)
        origin_labels = train_ds.cur_labels.copy()
        ratio = 0.01
        growth_rate = 1.0 / max(cfg['epochs'], 1)
        g_mask = torch.zeros_like(torch.tensor(inverted_inc_L))

        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        best_state = copy.deepcopy(model.state_dict())
        start_time = time.monotonic()
        epochs_run = 0

        for epoch in range(cfg['epochs']):
            model.train()
            train_preds = []
            for batch_idx, (data, label, inc_V_ind, inc_L_ind, _) in enumerate(train_loader):
                s_idx = cfg['batch_size'] * batch_idx
                e_idx = s_idx + label.size(0)
                ori_inv_L = torch.tensor(inverted_inc_L[s_idx:e_idx, :]).to(dev)
                predict = predict_y[s_idx:e_idx, :].to(dev)
                g_batch = g_mask[s_idx:e_idx, :].to(dev)

                data = [v.to(dev) for v in data]
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)
                label = label.to(dev)

                v_mask_3d = inc_V_ind.unsqueeze(-1)
                for v in range(len(data)):
                    data[v] = data[v].mul(v_mask_3d[:, v, :])

                weighted_inv_L = ori_inv_L * g_batch
                pred, _, x_tran, cls_tokens = model(data, mask=inc_V_ind)
                train_preds.append(pred[0].detach().cpu())

                cont_loss2, _, _ = loss_model.contrastive_loss2(x_tran, label, inc_V_ind, inc_L_ind, predict, epoch)
                cont_loss3 = loss_model.contrastive_loss3(label, cls_tokens, inc_L_ind)
                cls_loss1 = loss_model.weighted_BCE_loss(pred[0], label, inc_L_ind)
                cls_loss2 = loss_model.weighted_BCE_loss(pred[0], label, weighted_inv_L)
                loss = cls_loss1 + cls_loss2 + cfg['alpha'] * cont_loss2 + cfg['beta'] * cont_loss3

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            scheduler.step()
            predict_y = torch.cat(train_preds, dim=0)

            epochs_run = epoch + 1
            val_metrics = _eval_split(model, val_loader, dev)
            score = selection_score(val_metrics)
            if score >= best_score:
                best_score, best_epoch, best_val = score, epoch, val_metrics
                best_state = copy.deepcopy(model.state_dict())
            stopping = cfg['patience'] > 0 and (epoch - best_epoch) >= cfg['patience']
            log_epoch('updgd_net', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=5, force=stopping)
            if stopping:
                print(f'  [updgd_net/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

            if epoch + 1 < cfg['epochs']:
                ratio += growth_rate
                unc, pseudo_labels = _uncertainty(model, cfg['T'], train_loader, dev)
                g_mask = _pseudo_label_indicator(unc, inverted_inc_L, ratio) * torch.tensor(inverted_inc_L)
                train_ds.cur_labels = origin_labels + np.multiply(pseudo_labels.numpy(), inverted_inc_L)

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, dev)
        return {
            'method': 'updgd_net',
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
