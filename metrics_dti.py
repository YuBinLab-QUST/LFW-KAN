import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    matthews_corrcoef,
    average_precision_score
)


def get_auc(y_true, y_pred):
    try:
        return roc_auc_score(y_true, y_pred)
    except:
        return 0.0


def get_aupr(y_true, y_pred):
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_pred)
        return auc(recall, precision)
    except:
        return 0.0


def get_accuracy(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)
    return accuracy_score(y_true, y_pred_binary)


def get_f1(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)
    return f1_score(y_true, y_pred_binary)


def get_precision(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)
    return precision_score(y_true, y_pred_binary)


def get_recall(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)
    return recall_score(y_true, y_pred_binary)


def get_mcc(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)
    return matthews_corrcoef(y_true, y_pred_binary)


def get_specificity(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def get_bedroc(y_true, y_pred, alpha=20.0):
    try:
        n = len(y_true)
        n_actives = sum(y_true)

        indices = np.argsort(y_pred)[::-1]
        sorted_labels = np.array(y_true)[indices]

        sum_exp = 0.0
        for i in range(n):
            if sorted_labels[i] == 1:
                sum_exp += np.exp(-alpha * (i + 1) / n)

        ri_sum = n_actives / n * (1 - np.exp(-alpha)) / (np.exp(alpha / n) - 1)
        random_sum = n_actives * (1 - np.exp(-alpha)) / (n * (np.exp(alpha / n) - 1))

        bedroc = sum_exp / ri_sum
        normalized_bedroc = (sum_exp - random_sum) / (ri_sum - random_sum)

        return bedroc, normalized_bedroc
    except:
        return 0.0, 0.0


def get_ef(y_true, y_pred, percentage=0.01):
    try:
        n = len(y_true)
        n_actives = sum(y_true)
        k = int(n * percentage)

        indices = np.argsort(y_pred)[::-1]
        sorted_labels = np.array(y_true)[indices]

        actives_in_top_k = sum(sorted_labels[:k])

        expected_random = k * n_actives / n

        ef = actives_in_top_k / expected_random if expected_random > 0 else 0.0

        return ef
    except:
        return 0.0


def get_roc_curves(y_true, y_pred):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    return fpr, tpr, thresholds


def get_pr_curves(y_true, y_pred):
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    return precision, recall, thresholds


def get_early_precision(y_true, y_pred, top_percentages=[0.01, 0.02, 0.05, 0.1]):
    n = len(y_true)
    results = {}

    for percentage in top_percentages:
        k = int(n * percentage)
        indices = np.argsort(y_pred)[::-1]
        sorted_labels = np.array(y_true)[indices]

        actives_in_top_k = sum(sorted_labels[:k])
        precision_at_k = actives_in_top_k / k if k > 0 else 0.0

        results[f'EP@{int(percentage * 100)}%'] = precision_at_k

    return results


def get_all_metrics(y_true, y_pred, threshold=0.5):
    y_pred_binary = (np.array(y_pred) >= threshold).astype(int)

    metrics = {
        'AUC': get_auc(y_true, y_pred),
        'AUPR': get_aupr(y_true, y_pred),
        'Accuracy': get_accuracy(y_true, y_pred, threshold),
        'F1': get_f1(y_true, y_pred, threshold),
        'Precision': get_precision(y_true, y_pred, threshold),
        'Recall': get_recall(y_true, y_pred, threshold),
        'Specificity': get_specificity(y_true, y_pred, threshold),
        'MCC': get_mcc(y_true, y_pred, threshold),
        'AP': average_precision_score(y_true, y_pred)
    }

    ep_results = get_early_precision(y_true, y_pred)
    metrics.update(ep_results)

    metrics['EF1%'] = get_ef(y_true, y_pred, 0.01)
    metrics['EF5%'] = get_ef(y_true, y_pred, 0.05)
    metrics['EF10%'] = get_ef(y_true, y_pred, 0.10)

    return metrics


def print_metrics(metrics):
    print("\n" + "=" * 60)
    print("Binary classification evaluation metrics")
    print("=" * 60)

    for name, value in metrics.items():
        if name in ['AUC', 'AUPR', 'Accuracy', 'F1', 'Precision', 'Recall', 'Specificity', 'MCC', 'AP']:
            print(f"{name:<15}: {value:.4f}")
        elif name.startswith('EP@') or name.startswith('EF'):
            print(f"{name:<15}: {value:.4f}")

    print("=" * 60)