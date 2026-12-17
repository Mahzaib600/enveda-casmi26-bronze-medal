import numpy as np

def zscore_blend(scores_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted z-score fusion across orthogonal molecular scorers."""
    acc = np.zeros_like(scores_list[0], dtype=np.float64)
    for arr, w in zip(scores_list, weights):
        ok = np.isfinite(arr)
        if ok.sum() >= 2 and np.std(arr[ok]) > 1e-8:
            z = np.zeros_like(arr, dtype=np.float64)
            z[ok] = (arr[ok] - np.mean(arr[ok])) / np.std(arr[ok])
            acc += w * z
    return acc / max(sum(weights), 1e-8)
