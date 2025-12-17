import numpy as np

__all__ = [
    'logistic_to_unit_interval',
    'logistic_orbit',
    'neurochaos_features_for_scalar',
    'neurochaos_transform',
]


def logistic_to_unit_interval(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def logistic_orbit(q: float, y0: float, max_iter: int) -> np.ndarray:
    y = y0
    orbit = np.empty(max_iter, dtype=np.float32)
    for i in range(max_iter):
        y = q * y * (1.0 - y)
        orbit[i] = y
    return orbit


def neurochaos_features_for_scalar(
    x_norm: float,
    q_list,
    max_iter: int,
    eps: float,
    n_bins: int,
) -> np.ndarray:
    x01 = logistic_to_unit_interval(x_norm)
    feats = []
    for q in q_list:
        orbit = logistic_orbit(q, y0=0.1, max_iter=max_iter)
        diffs = np.abs(orbit - x01)
        hits_mask = diffs < eps
        hit_indices = np.where(hits_mask)[0]
        firing_time = float(hit_indices[0] + 1) if len(hit_indices) > 0 else float(max_iter)
        firing_rate = float(np.mean(hits_mask))
        energy = float(np.mean(orbit ** 2))
        hist, _ = np.histogram(orbit, bins=n_bins, range=(0.0, 1.0), density=True)
        p = hist + 1e-12
        p = p / p.sum()
        entropy = float(-np.sum(p * np.log(p)))
        feats.extend([firing_time, firing_rate, energy, entropy])
    return np.asarray(feats, dtype=np.float32)


def neurochaos_transform(
    X: np.ndarray,
    q_list,
    max_iter: int,
    eps: float,
    n_bins: int,
) -> np.ndarray:
    n_samples, window = X.shape
    all_feats = []
    for i in range(n_samples):
        row_feats = []
        for x in X[i]:
            feats = neurochaos_features_for_scalar(
                x_norm=float(x),
                q_list=q_list,
                max_iter=max_iter,
                eps=eps,
                n_bins=n_bins,
            )
            row_feats.append(feats)
        row_feats = np.concatenate(row_feats, axis=0)
        all_feats.append(row_feats)
    X_ch = np.stack(all_feats, axis=0)
    return X_ch.astype(np.float32)
