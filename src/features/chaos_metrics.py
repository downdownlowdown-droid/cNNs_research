import numpy as np
import pandas as pd
import math

# ============================================================
# Вспомогательные функции
# ============================================================
def _to_1d_array(x):
    if isinstance(x, pd.Series):
        x = x.values
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    return x

# ============================================================
# 1. Базовые статистики и хвосты
# ============================================================
def basic_stats(x):
    """
    x: 1D array-like
    Возвращает mean, std, skewness, kurtosis (excess).
    """
    x = _to_1d_array(x)
    n = len(x)
    if n < 2:
        return np.nan, np.nan, np.nan, np.nan

    mu = x.mean()
    sigma = x.std(ddof=1)
    if sigma == 0:
        return mu, 0.0, 0.0, 0.0

    m3 = np.mean((x - mu)**3)
    m4 = np.mean((x - mu)**4)
    skew = m3 / sigma**3
    kurt = m4 / sigma**4 - 3.0   # эксцесс
    return mu, sigma, skew, kurt


def hill_tail_index(x, tail_frac=0.1):
    """
    Индекс Хилла для правого хвоста.
    tail_frac: доля самых больших наблюдений, например 0.1 (10%).
    Возвращает оценку alpha (tail index). Меньше alpha → тяжелее хвост.
    """
    x = _to_1d_array(x)
    x = np.sort(x)
    n = len(x)
    if n < 10:
        return np.nan

    k = int(max(5, tail_frac * n))
    if k >= n:
        k = n - 1

    tail = x[-k:]
    x_k = x[-k-1]
    if x_k <= 0 or np.any(tail <= 0):
        # для логарифма нужны положительные; если не так — вернём nan
        return np.nan

    logs = np.log(tail) - np.log(x_k)
    alpha_inv = np.mean(logs)
    if alpha_inv <= 0:
        return np.nan
    alpha = 1.0 / alpha_inv
    return alpha

# ============================================================
# 2. Hurst exponent (R/S)
# ============================================================
def hurst_rs(x, min_window=16, max_window=None, num_windows=10):
    """
    Оценка показателя Хёрста методом R/S.
    Возвращает H.
    """
    x = _to_1d_array(x)
    n = len(x)
    if n < 2 * min_window:
        return np.nan

    if max_window is None:
        max_window = n // 4

    # логарифмически распределенные размеры окон
    ws = np.unique(np.logspace(np.log10(min_window),
                               np.log10(max_window),
                               num=num_windows).astype(int))
    rs_vals = []
    for w in ws:
        if w < 2:
            continue
        num_segments = n // w
        if num_segments < 2:
            continue
        rs_seg = []
        for i in range(num_segments):
            seg = x[i*w:(i+1)*w]
            seg = seg - seg.mean()
            y = np.cumsum(seg)
            R = y.max() - y.min()
            S = seg.std(ddof=1)
            if S > 0:
                rs_seg.append(R / S)
        if len(rs_seg) > 0:
            rs_vals.append((w, np.mean(rs_seg)))

    if len(rs_vals) < 2:
        return np.nan

    ws_arr = np.array([w for w, rs in rs_vals])
    rs_arr = np.array([rs for w, rs in rs_vals])
    log_w = np.log(ws_arr)
    log_rs = np.log(rs_arr)
    # линейная регрессия
    A = np.vstack([log_w, np.ones_like(log_w)]).T
    m, c = np.linalg.lstsq(A, log_rs, rcond=None)[0]
    H = m
    return H

# ============================================================
# 3. Fn — уровень шума
# ============================================================
def noise_level_fn(x):
    """
    Fn = 1 - std(diff(x)) / std(x)
    Чем больше Fn → тем "гладче" ряд (меньше шума).
    """
    x = _to_1d_array(x)
    if len(x) < 2:
        return np.nan
    dx = np.diff(x)
    sx = x.std(ddof=1)
    sdx = dx.std(ddof=1)
    if sx == 0:
        return np.nan
    fn = 1.0 - sdx / sx
    return fn

# ============================================================
# 4. Интегральная автокорреляция
# ============================================================
def autocorrelation(x, max_lag=50):
    """
    Возвращает массив ACF[1..max_lag].
    """
    x = _to_1d_array(x)
    n = len(x)
    if n < 2:
        return np.full(max_lag, np.nan)
    x = x - x.mean()
    var = np.dot(x, x)
    if var == 0:
        return np.full(max_lag, np.nan)
    acf = []
    for k in range(1, max_lag+1):
        if k >= n:
            acf.append(np.nan)
        else:
            c = np.dot(x[:-k], x[k:])
            acf.append(c / var)
    return np.array(acf)


def integrated_acf(x, max_lag=50):
    """
    Интегральная автокорреляция: сумма |ACF(k)| по лагам.
    """
    acf = autocorrelation(x, max_lag=max_lag)
    if np.all(np.isnan(acf)):
        return np.nan
    return np.nansum(np.abs(acf))

# ============================================================
# 5. Спектральный показатель β
# ============================================================
def spectral_beta(x, fmin_frac=0.01, fmax_frac=0.5):
    """
    Оценка β в S(f) ~ f^{-β} по FFT.
    fmin_frac, fmax_frac: диапазон частот как доля от Nyquist.
    """
    x = _to_1d_array(x)
    n = len(x)
    if n < 16:
        return np.nan
    x = x - x.mean()
    # односторонний спектр
    freqs = np.fft.rfftfreq(n, d=1.0)
    psd = np.abs(np.fft.rfft(x))**2
    # убираем нулевую частоту
    freqs = freqs[1:]
    psd = psd[1:]
    if len(freqs) == 0:
        return np.nan

    nyquist = freqs.max()
    fmin = fmin_frac * nyquist
    fmax = fmax_frac * nyquist

    mask = (freqs >= fmin) & (freqs <= fmax) & (psd > 0)
    if mask.sum() < 5:
        return np.nan

    f_sel = freqs[mask]
    psd_sel = psd[mask]

    log_f = np.log(f_sel)
    log_psd = np.log(psd_sel)
    A = np.vstack([log_f, np.ones_like(log_f)]).T
    m, c = np.linalg.lstsq(A, log_psd, rcond=None)[0]
    beta = -m  # S ~ f^{-β}
    return beta

# ============================================================
# 6. Корреляционная размерность (очень простая GP-оценка)
# ============================================================
def delay_embedding(x, m, tau):
    """
    Реконструкция фазового пространства.
    Возвращает массив shape (N_embed, m).
    """
    x = _to_1d_array(x)
    n = len(x)
    N = n - (m-1)*tau
    if N <= 0:
        return np.empty((0, m))
    embedded = np.empty((N, m), dtype=float)
    for i in range(m):
        embedded[:, i] = x[i*tau : i*tau+N]
    return embedded


def correlation_dimension(x, m=3, tau=1, r_bins=20, r_frac=(0.01, 0.5), max_pairs=5000):
    """
    Grassberger–Procaccia: грубая оценка D_c для фиксированного m.
    Возвращает D_c или nan.
    """
    X = delay_embedding(x, m=m, tau=tau)
    N = len(X)
    if N < 10:
        return np.nan

    # случайно выбираем пары точек, чтобы не считать все N^2
    rng = np.random.default_rng(42)
    idx_i = rng.integers(0, N, size=max_pairs)
    idx_j = rng.integers(0, N, size=max_pairs)
    mask = idx_i != idx_j
    idx_i, idx_j = idx_i[mask], idx_j[mask]
    if len(idx_i) < 10:
        return np.nan
    dists = np.linalg.norm(X[idx_i] - X[idx_j], axis=1)
    dists = dists[dists > 0]
    if len(dists) < 10:
        return np.nan

    dmin, dmax = np.quantile(dists, r_frac[0]), np.quantile(dists, r_frac[1])
    if dmin <= 0 or dmax <= dmin:
        return np.nan

    rs = np.logspace(np.log10(dmin), np.log10(dmax), r_bins)
    C = []
    for r in rs:
        C.append(np.mean(dists < r))
    C = np.array(C)
    mask = (C > 0) & (C < 1)
    if mask.sum() < 5:
        return np.nan

    log_r = np.log(rs[mask])
    log_C = np.log(C[mask])
    A = np.vstack([log_r, np.ones_like(log_r)]).T
    m_slope, c = np.linalg.lstsq(A, log_C, rcond=None)[0]
    D_c = m_slope
    return D_c

# ============================================================
# 7. Ляпунов (Розенштейн, приближенно)
# ============================================================
def lyapunov_rosenstein(x, m=3, tau=1, max_t=20, min_separation=10):
    """
    Оценка максимального показателя Ляпунова по Розенштейну.
    x: ряд
    m, tau: параметры embedding
    max_t: максимальное время для отслеживания расхождений
    min_separation: минимальное расстояние по времени между соседями
    """
    X = delay_embedding(x, m=m, tau=tau)
    N = len(X)
    if N <= max_t + min_separation + 1:
        return np.nan

    # предвычисляем расстояния
    # в целях скорости считаем по подмножеству точек
    rng = np.random.default_rng(42)
    idx_base = rng.integers(0, N-max_t, size=min(500, N-max_t))
    dists = np.full((len(idx_base), N), np.inf)
    for k, i in enumerate(idx_base):
        d = np.linalg.norm(X[i] - X, axis=1)
        # запрещаем ближних по времени
        d[np.abs(np.arange(N) - i) < min_separation] = np.inf
        dists[k] = d

    # ищем ближайшего соседа для каждой базовой точки
    j_idx = np.argmin(dists, axis=1)
    d0 = dists[np.arange(len(idx_base)), j_idx]
    valid = np.isfinite(d0) & (d0 > 0)
    idx_base = idx_base[valid]
    j_idx = j_idx[valid]
    d0 = d0[valid]
    if len(idx_base) < 10:
        return np.nan

    # отслеживаем расхождение во времени
    ln_d = []
    ts = np.arange(1, max_t+1)
    for t in ts:
        di_t = []
        for i, j in zip(idx_base, j_idx):
            if i + t >= N or j + t >= N:
                continue
            di = np.linalg.norm(X[i+t] - X[j+t])
            if di > 0:
                di_t.append(np.log(di))
        if len(di_t) == 0:
            ln_d.append(np.nan)
        else:
            ln_d.append(np.mean(di_t))
    ln_d = np.array(ln_d)
    mask = np.isfinite(ln_d)
    if mask.sum() < 5:
        return np.nan

    t_sel = ts[mask]
    ln_sel = ln_d[mask]
    A = np.vstack([t_sel, np.ones_like(t_sel)]).T
    slope, intercept = np.linalg.lstsq(A, ln_sel, rcond=None)[0]
    lambda1 = slope
    return float(lambda1)

# ============================================================
# 8. Permutation entropy
# ============================================================
from itertools import permutations

def permutation_entropy(x, m=3, tau=1, normalize=True):
    """
    Permutation entropy (Bandt & Pompe).
    m: embedding dimension
    tau: шаг
    normalize: делить ли на log(m!)
    """
    x = _to_1d_array(x)
    n = len(x)
    if n < (m-1)*tau + 1:
        return np.nan

    # формируем шаблоны
    patterns = {}
    for i in range(n - (m-1)*tau):
        window = x[i:i+m*tau:tau]
        ranks = tuple(np.argsort(window))
        patterns[ranks] = patterns.get(ranks, 0) + 1

    counts = np.array(list(patterns.values()), dtype=float)
    probs = counts / counts.sum()
    H = -np.sum(probs * np.log(probs + 1e-12))
    if normalize:
        H /= np.log(math.factorial(m))
    return H

# ============================================================
# 9. Lempel–Ziv complexity (бинаризованный ряд)
# ============================================================
def lz_complexity_binary(x):
    """
    Lempel-Ziv complexity для бинарной последовательности (строка из '0','1').
    """
    s = ''.join(str(int(v)) for v in x)
    n = len(s)
    i = 0
    c = 1
    k = 1
    l = 1
    while True:
        if s[i+k-1] == s[l+k-1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > 1:
                i += 1
                if i == l:
                    c += 1
                    l += k
                    if l + 1 > n:
                        break
                    i = 0
                    k = 1
            else:
                c += 1
                l += 1
                if l + 1 > n:
                    break
                i = 0
                k = 1
    return c


def lz_complexity(x, method="median"):
    """
    Алгоритмическая сложность Lempel–Ziv.
    x: ряд; сначала бинаризуем, затем считаем complexity.
    method: "median" или "mean" — порог для бинаризации.
    """
    x = _to_1d_array(x)
    n = len(x)
    if n < 10:
        return np.nan
    if method == "median":
        thr = np.median(x)
    else:
        thr = np.mean(x)
    b = (x > thr).astype(int)
    c = lz_complexity_binary(b)
    # нормируем (простая нормировка по длине)
    # верхняя оценка ~ n/log n
    norm = n / np.log2(n)
    return c / norm

# ============================================================
# 10. Обёртка: посчитать все метрики для ряда
# ============================================================
def compute_all_metrics(x,
                        max_lag_acf=50,
                        hurst_min_window=16,
                        hurst_num_windows=10,
                        hill_tail_frac=0.1,
                        beta_fmin_frac=0.01,
                        beta_fmax_frac=0.5,
                        cd_m=3,
                        cd_tau=1,
                        lyap_m=3,
                        lyap_tau=1,
                        lyap_max_t=20):
    x = _to_1d_array(x)

    mu, sigma, skew, kurt = basic_stats(x)
    hill_alpha = hill_tail_index(x, tail_frac=hill_tail_frac)
    H = hurst_rs(x, min_window=hurst_min_window,
                 max_window=None,
                 num_windows=hurst_num_windows)
    Fn = noise_level_fn(x)
    int_acf = integrated_acf(x, max_lag=max_lag_acf)
    beta = spectral_beta(x, fmin_frac=beta_fmin_frac,
                         fmax_frac=beta_fmax_frac)
    Dc = correlation_dimension(x, m=cd_m, tau=cd_tau)
    lyap = lyapunov_rosenstein(x, m=lyap_m, tau=lyap_tau,
                               max_t=lyap_max_t)
    perm_ent = permutation_entropy(x, m=3, tau=1, normalize=True)
    lz = lz_complexity(x)

    return {
        "mean": mu,
        "std": sigma,
        "skew": skew,
        "kurtosis": kurt,
        "hill_alpha": hill_alpha,
        "hurst_H": H,
        "noise_Fn": Fn,
        "integrated_acf": int_acf,
        "spectral_beta": beta,
        "corr_dimension_Dc": Dc,
        "lyapunov_lambda1": lyap,
        "perm_entropy": perm_ent,
        "lz_complexity": lz,
    }
