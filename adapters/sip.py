"""Adapter for SIP (ICML 2024)."""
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
        for data, label, inc_V_ind, _ in loader:
            data = [v.to(device) for v in data]
            inc_V_ind = inc_V_ind.float().to(device)
            _, _, _, _, _, _, _, qc_z, _, _, _ = model(data, mask=inc_V_ind)
            preds.append(qc_z.cpu().numpy())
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
    with baseline_context('sip'):
        import MLdataset
        from model_new import get_model
        from myloss import Loss

        seed_everything(seed)
        dev = torch.device(device)

        default_epochs = 200 if dataset == 'corel5k' else (50 if dataset == 'pascal07' else 100)
        beta_map = {
            'corel5k': 1e-3,
            'mirflickr': 1e-3,
            'pascal07': 1.0,
            'iaprtc12': 1.0,
            'espgame': 0.1,
        }
        cfg = {
            'epochs': int(epochs if epochs is not None else default_epochs),
            'pre_epochs': 0,
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 1e-3),
            'patience': int(patience if patience is not None else 30),
            'z_dim': 512,
            'alpha': 1.0,
            'beta': beta_map.get(dataset, 1e-3),
            'gamma': 0.0,
            'sigma': 0.1 if dataset == 'mirflickr' else 1.0,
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

        model = get_model(train_ds.d_list, num_classes=train_ds.classes_num, z_dim=cfg['z_dim'], adj=None, rand_seed=0).to(dev)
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
            for data, label, inc_V_ind, inc_L_ind in train_loader:
                data = [v.to(dev) for v in data]
                label = label.to(dev)
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)

                z_sample, uniview_mu, uniview_sca, fusion_mu, fusion_sca, xr_list, label_emb_sample, pred, _, _, _ = model(
                    data, mask=inc_V_ind
                )
                loss_cl = loss_model.weighted_BCE_loss(pred, label, inc_L_ind)
                z_c_loss = loss_model.z_c_loss_new(z_sample, label, label_emb_sample, inc_L_ind)
                cohr_loss = loss_model.corherent_loss(uniview_mu, uniview_sca, fusion_mu, fusion_sca, mask=inc_V_ind)
                loss_mse = sum(
                    loss_model.weighted_wmse_loss(data[v], xr_list[v], inc_V_ind[:, v], reduction='mean')
                    for v in range(len(data))
                )
                loss = loss_cl + loss_mse * cfg['alpha'] + z_c_loss * cfg['beta'] + cohr_loss * cfg['sigma']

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
            log_epoch('sip', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping)
            if stopping:
                print(f'  [sip/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, dev)
        return {
            'method': 'sip',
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
