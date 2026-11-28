"""Standard multi-label evaluation metrics (AP, 1-HL, 1-RL, AUC, 1-OE, 1-Cov, F1)."""
import numpy as np


def compute_rank(y_prob):
    """1-based descending label rank per sample (1 = highest predicted probability)."""
    n, num_labels = y_prob.shape
    rank = np.zeros_like(y_prob, dtype=np.int64)
    for i in range(n):
        order = y_prob[i].argsort()
        asc = np.empty_like(order)
        asc[order] = np.arange(num_labels)
        rank[i] = num_labels - asc
    return rank


def average_precision(y_prob, y_true):
    num_samples = len(y_true)
    rank = compute_rank(y_prob)
    precision = 0.0
    for i in range(num_samples):
        pos_mask = y_true[i] > 0.5
        positive = int(pos_mask.sum())
        if positive > 0:
            rank_i = rank[i, pos_mask]
            order = rank_i.argsort()
            ranks = np.empty_like(order)
            ranks[order] = np.arange(len(rank_i))
            ranks = ranks + 1
            precision += float(np.sum(ranks / rank_i)) / positive
    return precision / num_samples


def hamming_loss(y_pred, y_true):
    return float(np.mean(y_pred != (y_true > 0.5)))


def ranking_loss(y_prob, y_true):
    num_samples = len(y_true)
    loss = 0.0
    for i in range(num_samples):
        prob_pos = y_prob[i, y_true[i] > 0.5]
        prob_neg = y_prob[i, y_true[i] < 0.5]
        if prob_pos.size and prob_neg.size:
            pairs = int(np.sum(prob_neg[:, None] >= prob_pos[None, :]))
            loss += pairs / (prob_neg.size * prob_pos.size)
    return loss / num_samples


def one_error(y_prob, y_true):
    top_idx = np.argmax(y_prob, axis=1)
    return float(np.mean(y_true[np.arange(len(y_true)), top_idx] < 0.5))


def coverage(y_prob, y_true):
    num_samples, num_labels = y_true.shape
    rank = compute_rank(y_prob)
    total = 0.0
    for i in range(num_samples):
        pos_mask = y_true[i] > 0.5
        if pos_mask.any():
            total += float(rank[i, pos_mask].max())
    return (total / num_samples - 1.0) / num_labels


def adapted_auc(y_prob, y_true):
    """Multi-label ranking AUC (mlc_auc) matching the standard incomplete-MVML benchmark."""
    n, num_labels = y_true.shape
    is_pos = (y_true > 0.5) if y_true.min() >= 0 else (y_true > -1)
    total_pos = float(is_pos.sum())
    total_neg = float(n * num_labels - total_pos)
    if total_pos == 0 or total_neg == 0:
        return 0.0
    order_desc = np.argsort(y_prob, axis=1)[:, ::-1]
    sorted_pos = is_pos[np.arange(n)[:, None], order_desc]
    tp = np.cumsum(sorted_pos, axis=1).sum(axis=0).astype(np.float64)
    k = np.arange(1, num_labels + 1, dtype=np.float64)
    fp = n * k - tp
    tpr = tp / total_pos
    fpr = fp / total_neg
    area = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    denom = float(fpr[-1] - fpr[0])
    return area / denom if denom != 0 else 0.0


def f1_scores(y_pred, y_true):
    y_bin = y_true > 0.5
    tp_per_label = np.sum(y_pred * y_bin, axis=0)
    denom_per_label = np.sum(y_pred, axis=0) + np.sum(y_bin, axis=0)
    valid = denom_per_label > 0
    macro = float(2.0 * np.sum(tp_per_label[valid] / denom_per_label[valid]) / y_true.shape[1])
    total_denom = float(np.sum(y_pred) + np.sum(y_bin))
    micro = float(2.0 * np.sum(y_pred * y_bin) / total_denom) if total_denom > 0 else 0.0
    return macro, micro


def evaluate_multilabel(y_prob, y_true, threshold=0.5):
    y_pred = y_prob > threshold
    macro_f1, micro_f1 = f1_scores(y_pred, y_true)
    return {
        'AP': float(average_precision(y_prob, y_true)),
        '1-HL': float(1.0 - hamming_loss(y_pred, y_true)),
        '1-RL': float(1.0 - ranking_loss(y_prob, y_true)),
        'AUC': float(adapted_auc(y_prob, y_true)),
        '1-OE': float(1.0 - one_error(y_prob, y_true)),
        '1-Cov': float(1.0 - coverage(y_prob, y_true)),
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
    }


def selection_score(metrics):
    return metrics['AP'] + metrics['1-RL'] + metrics['AUC']
