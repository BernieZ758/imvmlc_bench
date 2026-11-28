"""Adapter for PCVE (ICLR 2026)."""
import copy
import time
import numpy as np
import torch
from torch.optim import Adam

from adapters import baseline_context
from common.io import log_epoch, seed_everything
from common.metrics import evaluate_multilabel, selection_score


def _eval_split(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, label, inc_V_ind, _, row_index in loader:
            data = [v.to(device) for v in data]
            inc_V_ind = inc_V_ind.float().to(device)
            row_index = row_index.to(device)
            *_, pred, _, _, _, _, _, _ = model(data, row_index, mask=inc_V_ind)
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
    with baseline_context('pcve'):
        import MLdataset
        from model_new import get_model
        from myloss_new import Loss

        seed_everything(seed)
        dev = torch.device(device)

        cfg = {
            'epochs': int(epochs if epochs is not None else 150),
            'pre_epochs': 10,
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 1e-3),
            'patience': int(patience if patience is not None else 30),
            'z_dim': 512,
            'alpha': 1.0,
            'beta': 1.0,
            'gamma': 0.1,
            'sigma': 0.1,
        }

        train_loader, train_ds = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='train', batch_size=cfg['batch_size'],
            shuffle=True, num_workers=num_workers,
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

        labels = torch.tensor(train_ds.cur_labels).float().to(dev)
        dep_graph = torch.matmul(labels.T, labels)
        dep_graph = dep_graph / (torch.diag(dep_graph).unsqueeze(1) + 1e-10)
        dep_graph.fill_diagonal_(0.0)

        model = get_model(train_ds.d_list, num_classes=train_ds.classes_num, z_dim=cfg['z_dim'], adj=dep_graph, rand_seed=0).to(dev)
        loss_model = Loss()
        optimizer = Adam(model.parameters(), lr=cfg['lr'])

        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        best_state = copy.deepcopy(model.state_dict())
        start_time = time.monotonic()
        epochs_run = 0

        for epoch in range(cfg['epochs']):
            model.train()
            for data, label, inc_V_ind, inc_L_ind, row_index in train_loader:
                data = [v.to(dev) for v in data]
                label = label.to(dev)
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)
                row_index = row_index.to(dev)

                _, views_dis_mu, views_dis_var, _, _, xr_list, pred, _, _, _, cross_enc_mu, cross_enc_var, _ = model(
                    data, row_index, mask=inc_V_ind
                )
                loss_cl = loss_model.weighted_BCE_loss(pred[0], label, inc_L_ind)
                uc_corh = loss_model.uni_comb_corh_loss(
                    cross_enc_mu[0], cross_enc_var[0], views_dis_mu[0], views_dis_var[0], inc_V_ind
                )
                if epoch >= cfg['pre_epochs']:
                    uc_corh = (uc_corh + loss_model.uni_comb_corh_loss(
                        cross_enc_mu[1], cross_enc_var[1], views_dis_mu[1], views_dis_var[1], inc_V_ind
                    )) / 2

                loss_mse = 0.0
                for v in range(len(data)):
                    l1 = loss_model.weighted_wmse_loss(xr_list[0][v], data[v], inc_V_ind[:, v], reduction='mean')
                    if epoch >= cfg['pre_epochs']:
                        l2 = loss_model.weighted_wmse_loss(xr_list[1][v], data[v], inc_V_ind[:, v], reduction='mean')
                        loss_mse += (l1 + l2) / 2
                    else:
                        loss_mse += l1

                loss_vsp_kl = loss_model.view_specific_perm_KL(
                    cross_enc_mu[0], cross_enc_var[0], cross_enc_mu[1], cross_enc_var[1], inc_V_ind
                )
                if epoch >= cfg['pre_epochs']:
                    loss_vsp_kl = (loss_vsp_kl + loss_model.view_specific_perm_KL(
                        cross_enc_mu[1], cross_enc_var[1], cross_enc_mu[0], cross_enc_var[0], inc_V_ind
                    )) / 2

                contras = loss_model.contrastive_loss(views_dis_mu[0], inc_V_ind, temperature=0.1)
                loss = (
                    loss_cl
                    + loss_mse * cfg['alpha']
                    + loss_vsp_kl * cfg['beta']
                    + contras * cfg['gamma']
                    + uc_corh * cfg['sigma']
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            epochs_run = epoch + 1
            val_metrics = _eval_split(model, val_loader, dev)
            score = selection_score(val_metrics)
            if score >= best_score:
                best_score, best_epoch, best_val = score, epoch, val_metrics
                best_state = copy.deepcopy(model.state_dict())
            stopping = cfg['patience'] > 0 and epoch >= cfg['pre_epochs'] and (epoch - best_epoch) >= cfg['patience']
            log_epoch('pcve', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping)
            if stopping:
                print(f'  [pcve/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, dev)
        return {
            'method': 'pcve',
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
