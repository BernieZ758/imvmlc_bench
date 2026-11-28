"""Adapter for TSIEN (AAAI 2024)."""
import copy
import time
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from adapters import baseline_context
from common.io import log_epoch, seed_everything
from common.metrics import evaluate_multilabel, selection_score


def _initialize(model):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0.0)


@torch.no_grad()
def _eval_first(loader, model, view_idx, device):
    model.eval()
    preds, labels = [], []
    for data, label, inc_V_ind, _ in loader:
        x_v = data[view_idx].to(device)
        m_v = inc_V_ind[:, view_idx].float().unsqueeze(1).to(device)
        pred, _, _ = model(x_v, m_v)
        preds.append(pred.cpu())
        labels.append(label)
    return float(nn.BCELoss()(torch.cat(preds, dim=0), torch.cat(labels, dim=0)))


@torch.no_grad()
def _eval_second(loader, model_first, model_second, device):
    for m in model_first:
        m.eval()
    model_second.eval()
    preds, labels = [], []
    for data, label, inc_V_ind, _ in loader:
        inc_V_ind = inc_V_ind.float().to(device)
        data = [v.to(device) for v in data]
        feats = [model_first[v](data[v], inc_V_ind[:, v].unsqueeze(1), 0)[1].detach() for v in range(len(data))]
        pred, _ = model_second(feats, inc_V_ind)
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
    with baseline_context('tsien'):
        import MLdataset
        from loss import LossFirstStage, LossSecondStage
        from model import ModelFirst, ModelSecond

        seed_everything(seed)
        dev = torch.device(device)

        alpha_map = {'corel5k': 45.0, 'pascal07': 500.0, 'espgame': 100.0, 'mirflickr': 200.0, 'iaprtc12': 100.0}
        gamma_map = {'corel5k': 15.0, 'pascal07': 100.0, 'espgame': 60.0, 'mirflickr': 30.0, 'iaprtc12': 100.0}
        cfg = {
            'epochs': int(epochs if epochs is not None else 1000),
            'batch_size': int(batch_size if batch_size is not None else 128),
            'lr': float(lr if lr is not None else 1e-4),
            'weight_decay_first': 0.01,
            'weight_decay_second': 1.0,
            'dropout': 0.2,
            'd_emb_second': 512 if dataset == 'corel5k' else 768,
            'n_enc_layer_second': 2,
            'n_dec_layer_second': 2,
            'alpha': alpha_map.get(dataset, 45.0),
            'beta': 0.01,
            'gamma': gamma_map.get(dataset, 15.0),
            'theta': 0.8,
            'patience_first': 50,
            'patience_second': int(patience if patience is not None else 60),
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

        d_list = train_ds.d_list
        n_view = len(d_list)
        n_cls = train_ds.classes_num

        model_first = [ModelFirst(d_list[v], n_cls, cfg['theta'], 0).to(dev) for v in range(n_view)]
        model_second = ModelSecond(
            d_list, cfg['d_emb_second'], cfg['n_enc_layer_second'], cfg['n_dec_layer_second'],
            n_cls, cfg['theta'], cfg['dropout'],
        ).to(dev)
        for m in model_first:
            _initialize(m)
        _initialize(model_second)

        loss_first = LossFirstStage(cfg['beta']).to(dev)
        loss_second = LossSecondStage(cfg['alpha'], cfg['gamma']).to(dev)
        opt_first = [AdamW(m.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay_first']) for m in model_first]
        opt_second = AdamW(model_second.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay_second'])

        start_time = time.monotonic()

        # Stage 1: per-view encoder pretraining
        for v in range(n_view):
            best_bce = float('inf')
            best_ep_v = 0
            best_state_v = copy.deepcopy(model_first[v].state_dict())
            m = model_first[v]
            ep_run_v = 0
            for epoch in range(cfg['epochs']):
                m.train()
                for data, label, inc_V_ind, inc_L_ind in train_loader:
                    x_v = data[v].to(dev)
                    y = label.to(dev)
                    m_v = inc_V_ind[:, v].float().unsqueeze(1).to(dev)
                    l_m = inc_L_ind.float().to(dev)
                    pred, _, (mu, std) = m(x_v, m_v)
                    loss = loss_first(pred, y, mu, std, m_v, l_m)
                    opt_first[v].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt_first[v].step()

                ep_run_v = epoch + 1
                train_bce = _eval_first(train_loader, m, v, dev)
                val_bce = _eval_first(val_loader, m, v, dev)
                if val_bce < best_bce:
                    best_bce, best_ep_v = val_bce, epoch
                    best_state_v = copy.deepcopy(m.state_dict())
                if train_bce < val_bce and (epoch - best_ep_v > cfg['patience_first']):
                    break
            model_first[v].load_state_dict(best_state_v)
            print(
                f'  [tsien/{dataset}/f{fold_idx}] stage1 view {v + 1}/{n_view} done '
                f'(ep {ep_run_v}, best_bce={best_bce:.4f}, {time.monotonic() - start_time:.1f}s)',
                flush=True,
            )

        # Stage 2: cross-view fusion & classification
        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        best_state = copy.deepcopy(model_second.state_dict())
        epochs_run = 0

        for m in model_first:
            m.eval()

        for epoch in range(cfg['epochs']):
            model_second.train()
            for data, label, inc_V_ind, inc_L_ind in train_loader:
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)
                data = [v.to(dev) for v in data]
                feats = [model_first[v](data[v], inc_V_ind[:, v].unsqueeze(1), 0)[1].detach() for v in range(n_view)]
                label = label.to(dev)
                pred, rec_r = model_second(feats, inc_V_ind)
                loss = loss_second(pred, label, inc_V_ind, inc_L_ind, feats, rec_r)
                opt_second.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_second.parameters(), 1.0)
                opt_second.step()

            epochs_run = epoch + 1
            val_metrics = _eval_second(val_loader, model_first, model_second, dev)
            score = selection_score(val_metrics)
            if score >= best_score:
                best_score, best_epoch, best_val = score, epoch, val_metrics
                best_state = copy.deepcopy(model_second.state_dict())
            stopping = cfg['patience_second'] > 0 and epoch > 150 and (epoch - best_epoch > cfg['patience_second'])
            log_epoch('tsien', dataset, fold_idx, epoch, cfg['epochs'], val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping, prefix='stage2')
            if stopping:
                print(f'  [tsien/{dataset}/f{fold_idx}/stage2] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model_second.load_state_dict(best_state)
        test_metrics = _eval_second(test_loader, model_first, model_second, dev)
        return {
            'method': 'tsien',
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
