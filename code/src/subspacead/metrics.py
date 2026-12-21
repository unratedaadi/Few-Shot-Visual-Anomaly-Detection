import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, roc_curve, auc


def safe_auc(labels, scores):
    labels = np.asarray(labels).ravel()
    return float(roc_auc_score(labels, np.asarray(scores).ravel())) if len(np.unique(labels)) == 2 else None


def aupro(masks, scores, limit=0.3, steps=200):
    """Integrate mean connected-region overlap up to a fixed FPR."""
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(scores)
    if masks.shape != scores.shape or masks.ndim != 3:
        raise ValueError("expected matching N,H,W arrays")
    weights = np.ones(masks.shape, dtype=np.float64)
    count = 0
    for i, mask in enumerate(masks):
        components, n = label(mask)
        if n:
            sizes = np.bincount(components.ravel())
            weights[i][mask] = 1.0 / sizes[components[mask]]
            count += n
    if not count or masks.all():
        return None
    fpr, pro, _ = roc_curve(masks.ravel(), scores.ravel(), sample_weight=weights.ravel(),
                            drop_intermediate=False)
    stop = np.searchsorted(fpr, limit, side="right")
    return float(auc(np.r_[fpr[:stop], limit],
                     np.r_[pro[:stop], np.interp(limit, fpr, pro)]) / limit)
