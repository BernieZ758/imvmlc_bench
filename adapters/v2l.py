"""Adapter for V2L (IEEE TPAMI 2026)."""
import copy
import time
import numpy as np
import torch
from torch.optim import Adam

from adapters import baseline_context
from common.io import log_epoch, seed_everything
from common.metrics import evaluate_multilabel, selection_score


def _build_bce_driven_weights(preds_views, label, inc_L_ind, inc_V_ind, loss_model):
    per_view_losses = []
    for v in range(preds_views.shape[0]):
        view_label_mask = inc_L_ind * inc_V_ind[:, v:v + 1]
        per_view_losses.append(loss_model.weighted_BCE_loss(preds_views[v].detach(), label, view_label_mask, reduction='none'))
    per_view_losses = torch.stack(per_view_losses, dim=-1)
    view_mask = inc_V_ind.unsqueeze(1)
    target_logits = (-per_view_losses).masked_fill(view_mask <= 0, -1e9)
    weights = torch.softmax(target_logits, dim=-1) * view_mask
    return (weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)).detach()


def _masked_mse_loss(prediction, target, weight):
    diff = (prediction - target) ** 2 * weight
    return diff.sum() / (weight.sum() + 1e-8)


def _eval_split(model, loader, latefus_weight, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for data, label, inc_V_ind, _, row_index in loader:
            data = [v.clone().to(device) for v in data]
            inc_V_ind = inc_V_ind.float().to(device)
            row_index = row_index.float().to(device)
            out = model(data, row_index, mask=inc_V_ind, latefus_weight=latefus_weight)
            preds.append(out[6][0].cpu().numpy())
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
    with baseline_context('v2l'):
        import MLdataset
        from model_acti import get_model
        from myloss_new import Loss

        seed_everything(seed)
        dev = torch.device(device)

        default_epochs = 50 if dataset in ('pascal07', 'mirflickr') else 200
        cfg = {
            'epochs': int(epochs if epochs is not None else default_epochs),
            'pre_epochs': 0,
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 1e-3),
            'patience': int(patience if patience is not None else 30),
            'z_dim': 512,
            'alpha': 1.0,
            'beta': 0.1 if dataset in ('pascal07', 'mirflickr') else 1.0,
            'gamma': 0.1,
            'sigma': 0.1,
            'theta': 1.0,
            'omega': 0.6 if dataset == 'mirflickr' else 0.5,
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
                data = [v.clone().to(dev) for v in data]
                label = label.to(dev)
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)
                row_index = row_index.float().to(dev)

                (_, views_dis_mu, views_dis_var, _, _, xr_list, pred, _, _, _,
                 cross_enc_mu, cross_enc_var, _, preds_views, perception_weights) = model(
                    data, row_index, mask=inc_V_ind, latefus_weight=cfg['omega']
                )

                loss_cl = loss_model.weighted_BCE_loss(pred[0], label, inc_L_ind)
                loss_cl_views = torch.tensor(0.0, device=dev)
                valid_views = 0
                for v in range(preds_views[0].shape[0]):
                    vmask = inc_L_ind * inc_V_ind[:, v:v + 1]
                    if torch.sum(vmask).item() == 0:
                        continue
                    loss_cl_views += loss_model.weighted_BCE_loss(preds_views[0][v], label, vmask)
                    valid_views += 1
                if valid_views > 0:
                    loss_cl_views = loss_cl_views / valid_views

                loss_perception = torch.tensor(0.0, device=dev)
                if epoch >= cfg['pre_epochs']:
                    bce_w = _build_bce_driven_weights(preds_views[0], label, inc_L_ind, inc_V_ind, loss_model)
                    sup_mask = inc_L_ind.unsqueeze(-1) * inc_V_ind.unsqueeze(1)
                    loss_perception = _masked_mse_loss(perception_weights[0], bce_w, sup_mask)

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
                    loss_cl + loss_cl_views
                    + loss_perception * cfg['theta']
                    + loss_mse * cfg['alpha']
                    + loss_vsp_kl * cfg['beta']
                    + contras * cfg['gamma']
                    + uc_corh * cfg['sigma']
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            epochs_run = epoch + 1
            val_metrics = _eval_split(model, val_loader, cfg['omega'], dev)
            score = selection_score(val_metrics)
            if score >= best_score:
                best_score, best_epoch, best_val = score, epoch, val_metrics
                best_state = copy.deepcopy(model.state_dict())
            stopping = cfg['patience'] > 0 and (epoch - best_epoch) >= cfg['patience']
            log_epoch('v2l', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping)
            if stopping:
                print(f'  [v2l/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, cfg['omega'], dev)
        return {
            'method': 'v2l',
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
