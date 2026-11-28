"""Adapter for SCSD (ICLR 2026)."""
from types import SimpleNamespace
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from adapters import baseline_context
from common.io import log_epoch, seed_everything
from common.metrics import evaluate_multilabel, selection_score


def _eval_split(model, loader, device):
    model.eval()
    model.quantize.reset_cluster_size(device)
    preds, labels = [], []
    with torch.no_grad():
        for data, label, inc_V_ind, _ in loader:
            data = [v.to(device) for v in data]
            inc_V_ind = inc_V_ind.float().to(device)
            _, pred, _, _, _ = model(data, mask=inc_V_ind, return_recon=False)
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
    with baseline_context('scsd') as repo_dir:
        import MLdataset
        from loss import Loss
        from model import Net
        from utils import get_config, get_param_groups

        seed_everything(seed)
        dev = torch.device(device)

        cfg = SimpleNamespace(
            lr=1e-3,
            weight_decay=1e-3,
            epochs=500,
            z_dim=512,
            hidden_size=3,
            num_tokens=2048,
            codebook_dim=4,
            decay=0.99,
            batch_size=128,
            patience=20,
            warmup_epoch=0,
            dropout_rate=0.0,
            alpha=0.1,
            tau=5.0,
            lambd=0.1,
        )
        cfg = get_config(cfg, str(repo_dir / 'config' / f'{dataset}.yaml'))
        if epochs is not None:
            cfg.epochs = int(epochs)
        if batch_size is not None:
            cfg.batch_size = int(batch_size)
        if lr is not None:
            cfg.lr = float(lr)
        if patience is not None:
            cfg.patience = int(patience)
        hidden_dim = []
        current = cfg.z_dim * 4
        for _ in range(cfg.hidden_size):
            hidden_dim.append(current)
            next_dim = current // 2
            if next_dim < cfg.z_dim and cfg.hidden_size >= 3:
                next_dim = cfg.z_dim
            current = next_dim

        train_loader, train_ds = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='train', batch_size=cfg.batch_size,
            shuffle=True, num_workers=num_workers,
        )
        val_loader, _ = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='val', batch_size=cfg.batch_size,
            shuffle=False, num_workers=num_workers,
        )
        test_loader, _ = MLdataset.getIncDataloader(
            str(data_path), str(fold_path),
            training_ratio=training_ratio, val_ratio=val_ratio,
            fold_idx=fold_idx, mode='test', batch_size=cfg.batch_size,
            shuffle=False, num_workers=num_workers,
        )

        labels = torch.tensor(train_ds.cur_labels).float().to(dev)
        dep_graph = torch.matmul(labels.T, labels)
        dep_graph = dep_graph / (torch.diag(dep_graph).unsqueeze(1) + 1e-10)
        dep_graph.fill_diagonal_(0.0)
        dep_graph = (dep_graph + dep_graph.T) / 2
        dep_graph = dep_graph / (dep_graph.sum(dim=1, keepdim=True) + 1e-9)

        model = Net(
            train_ds.d_list, train_ds.classes_num, cfg.z_dim, hidden_dim,
            cfg.num_tokens, cfg.codebook_dim, cfg.decay, cfg.dropout_rate,
            dep_graph, cfg.tau,
        ).to(dev)
        loss_model = Loss()
        param_groups = get_param_groups(model, weight_decay=cfg.weight_decay)
        try:
            optimizer = AdamW(param_groups, lr=cfg.lr, fused=(dev.type == 'cuda'))
        except TypeError:
            optimizer = AdamW(param_groups, lr=cfg.lr)

        best_score = -float('inf')
        best_epoch = 0
        best_val = None
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        start_time = time.monotonic()
        epochs_run = 0

        for epoch in range(cfg.epochs):
            if epoch < cfg.warmup_epoch:
                lr_scale = (epoch + 1) / cfg.warmup_epoch
                for pg in optimizer.param_groups:
                    pg['lr'] = cfg.lr * lr_scale

            model.train()
            model.quantize.reset_cluster_size(dev)
            for data, label, inc_V_ind, inc_L_ind in train_loader:
                data = [v.to(dev) for v in data]
                label = label.to(dev)
                inc_V_ind = inc_V_ind.float().to(dev)
                inc_L_ind = inc_L_ind.float().to(dev)

                xrec_list, pred, loss_quantize, _, pred_list = model(data, mask=inc_V_ind)
                loss_cl = loss_model.weighted_BCE_loss(pred, label, inc_L_ind)
                teacher_pred = pred.detach()
                loss_distill = 0.0
                for v in range(len(pred_list)):
                    valid_mask = inc_V_ind[:, v].unsqueeze(-1)
                    student_pred = pred_list[v]
                    d_loss = F.binary_cross_entropy(student_pred, teacher_pred, reduction='none')
                    d_loss = (d_loss * valid_mask).sum() / (valid_mask.sum() + 1e-9)
                    s_loss = loss_model.weighted_BCE_loss(student_pred, label, inc_L_ind, reduction='none')
                    fuse_mask = valid_mask * inc_L_ind
                    s_loss = (s_loss * fuse_mask).sum() / (fuse_mask.sum() + 1e-9)
                    loss_distill += cfg.lambd * d_loss + (1 - cfg.lambd) * s_loss

                loss_mse = 0.0
                for v in range(len(data)):
                    for j in range(len(data)):
                        loss_mse += loss_model.weighted_wmse_loss_sum(
                            data[j], xrec_list[v][j],
                            (inc_V_ind[:, v].int() & inc_V_ind[:, j].int()).float(),
                            reduction='mean',
                        )
                loss_mse = torch.mean(loss_mse / torch.sum(inc_V_ind, dim=1))
                loss = loss_cl + loss_mse * cfg.alpha + loss_quantize + loss_distill

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
                optimizer.step()

            epochs_run = epoch + 1
            val_metrics = _eval_split(model, val_loader, dev)
            score = selection_score(val_metrics)
            if score >= best_score:
                best_score, best_epoch, best_val = score, epoch, val_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stopping = cfg.patience > 0 and (epoch - best_epoch) > cfg.patience
            log_epoch('scsd', dataset, fold_idx, epoch, cfg.epochs, val_metrics, best_epoch, time.monotonic() - start_time, every=10, force=stopping)
            if stopping:
                print(f'  [scsd/{dataset}/f{fold_idx}] early stop at ep {epoch + 1} (best_ep={best_epoch + 1})', flush=True)
                break

        model.load_state_dict(best_state)
        test_metrics = _eval_split(model, test_loader, dev)
        return {
            'method': 'scsd',
            'dataset': dataset,
            'fold': fold_idx,
            'seed': seed,
            'hyperparams': vars(cfg),
            'best_epoch': best_epoch,
            'epochs_run': epochs_run,
            'elapsed_seconds': round(time.monotonic() - start_time, 2),
            'validation': best_val,
            'test': test_metrics,
        }
