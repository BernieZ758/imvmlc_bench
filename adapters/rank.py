"""Adapter for RANK (IEEE TPAMI 2025)."""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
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
            _, pred, _, _, _, _ = model(data, inc_V_ind)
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
    with baseline_context('rank'):
        import MLdataset
        from model_wf import get_model
        from myloss import Loss

        seed_everything(seed)
        dev = torch.device(device)

        cfg = {
            'epochs': int(epochs if epochs is not None else 250),
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 0.1),
            'patience': int(patience if patience is not None else 30),
            'momentum': 0.9,
            'n_z': 512,
            'alpha': 1.0 if dataset in ('corel5k', 'espgame', 'iaprtc12') else 0.1,
            'beta': 0.97,
            'gamma': 0.1,
            'sigma': 0.0 if dataset in ('corel5k', 'pascal07') else 0.5,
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

        labels_t = torch.tensor(train_ds.cur_labels).float().to(dev)
        dep_graph = torch.matmul(labels_t.T, labels_t)
        dep_graph = dep_graph / (torch.diag(dep_graph).unsqueeze(1) + 1e-10)
        dep_graph[dep_graph <= cfg['sigma']] = 0.0
        dep_graph.fill_diagonal_(1.0)

        model = get_model(n_stacks=4, n_input=train_ds.d_list, n_z=cfg['n_z'], Nlabel=train_ds.classes_num, device=dev)
        loss_model = Loss(cfg['alpha'], train_ds.classes_num, dev)
        optimizer = SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'])

        all_z = torch.tensor([], device=dev)
        all_label = torch.tensor([], device=dev)
        all_inc_V = torch.tensor([], device=dev)
        all_inc_L = torch.tensor([], device=dev)

        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        best_state = copy.deepcopy(model.state_dict())
        start_time = time.monotonic()
        epochs_run = 0

        for epoch in range(cfg['epochs']):
            model.train()
            for i, (data, label, inc_V_ind, inc_L_ind) in enumerate(train_loader):
                data = [v.to(dev) for v in data]
                label = label.to(dev)
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)

                x_bar_list, target_pre, _, individual_zs, individual_preds, dis_score = model(data, inc_V_ind)
                z_nvd = torch.stack(individual_zs, dim=1)
                if epoch == 0:
                    all_z = torch.cat((all_z, z_nvd.clone().detach()), dim=0)
                else:
                    all_z[i * cfg['batch_size']:i * cfg['batch_size'] + label.size(0), :, :] = z_nvd.clone().detach()

                tru_score = torch.abs((
                    label.unsqueeze(1) * torch.log(individual_preds + 1e-10)
                    + (1 - label.unsqueeze(1)) * torch.log(1 - individual_preds + 1e-10)
                ) * inc_L_ind.unsqueeze(1)).sum(-1) / inc_L_ind.unsqueeze(1).sum(-1)
                tru_score[(1 - inc_V_ind).bool()] = 1e9
                tru_score = F.softmax(-tru_score, dim=-1)

                loss_dis = torch.abs((tru_score * torch.log(dis_score + 1e-10)).sum()) / dis_score.shape[0]
                loss_gp = loss_model.grather_positive_pairs(individual_zs, inc_V_ind)
                loss_cl = loss_model.New_CE9(target_pre, label, inc_L_ind, dep_graph)
                loss_lg = (
                    loss_model.all_label_guide(z_nvd, label, inc_V_ind, inc_L_ind, all_z, all_label, all_inc_V, all_inc_L, i, cfg['batch_size'])
                    if epoch > 0 else 0.0
                )
                loss_ae = sum(loss_model.wmse_loss(x_bar, data[iv], inc_V_ind[:, iv]) for iv, x_bar in enumerate(x_bar_list))
                loss = loss_cl + cfg['gamma'] * loss_ae + loss_gp * (1 - cfg['beta'] ** epoch) + cfg['alpha'] * loss_lg + loss_dis

                if epoch == 0:
                    all_label = torch.cat((all_label, label), dim=0)
                    all_inc_V = torch.cat((all_inc_V, inc_V_ind), dim=0)
                    all_inc_L = torch.cat((all_inc_L, inc_L_ind), dim=0)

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
            log_epoch('rank', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping)
            if stopping:
                print(f'  [rank/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, dev)
        return {
            'method': 'rank',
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
