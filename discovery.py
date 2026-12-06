import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC
from config import Config


def _zs(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-12)


def _allowed(names, cfg, src, dst):
    exo = set(cfg.exogenous_list())
    if names[dst] in exo:
        return False
    if names[src] == cfg.target and src != dst:
        return False
    return True


def _col_scale(X_raw):
    sc = np.ones(X_raw.shape[1])
    for i in range(X_raw.shape[1]):
        v = np.unique(X_raw[:, i])
        if len(v) == 2:
            p = float(np.mean(X_raw[:, i] == v.max()))
            sc[i] = float(np.clip(np.sqrt(max(p * (1 - p), 1e-6)) / 0.5, 0.4, 1.0))
    return sc


def discover_lasso(df: pd.DataFrame, cfg: Config) -> dict:
    names, L = list(df.columns), cfg.max_lag
    raw = df.values.astype(float)
    X = _zs(raw)
    n, d = X.shape
    scale = _col_scale(raw)
    tgt = names.index(cfg.target)
    Z = np.hstack([X[L - lag:n - lag] for lag in range(1, L + 1)])
    zscale = np.tile(scale, L)
    others = [i for i in range(d) if i != tgt]
    edges = {}
    for j in range(d):
        if names[j] in set(cfg.exogenous_list()):
            continue
        y = X[L:, j]
        A, sc, meta = Z, zscale, [(c % d, c // d + 1) for c in range(Z.shape[1])]
        if j == tgt and cfg.contemporaneous:
            A = np.hstack([Z, X[L:, others]])
            sc = np.concatenate([zscale, scale[others]])
            meta = meta + [(i, 0) for i in others]
        m = LassoLarsIC(criterion="bic").fit(A, y)
        for c in np.nonzero(np.abs(m.coef_) > cfg.min_coef * sc)[0]:
            i, lag = meta[c]
            if _allowed(names, cfg, i, j):
                edges[(names[i], int(lag), names[j])] = float(m.coef_[c])
    return edges


def discover_pcmci(df: pd.DataFrame, cfg: Config) -> dict:
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    import tigramite.data_processing as pp
    names = list(df.columns)
    tdf = pp.DataFrame(_zs(df.values.astype(float)), var_names=names)
    pc = PCMCI(dataframe=tdf, cond_ind_test=ParCorr(), verbosity=0)
    res = pc.run_pcmci(tau_min=1, tau_max=cfg.max_lag, pc_alpha=0.05, alpha_level=cfg.alpha)
    p, v = res["p_matrix"], res["val_matrix"]
    edges = {}
    for i in range(len(names)):
        for j in range(len(names)):
            for lag in range(1, cfg.max_lag + 1):
                if p[i, j, lag] < cfg.alpha and _allowed(names, cfg, i, j):
                    edges[(names[i], lag, names[j])] = float(v[i, j, lag])
    return edges


def discover(df: pd.DataFrame, cfg: Config) -> dict:
    return discover_pcmci(df, cfg) if cfg.backend == "pcmci" else discover_lasso(df, cfg)


def stability(df: pd.DataFrame, cfg: Config, B=None, seed=None):
    B = B or cfg.n_boot
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    n = len(df)
    w = min(n, max(int(cfg.window_frac * n), 8 * cfg.max_lag + 60))
    members, count = [], {}
    for _ in range(B):
        lo = int(rng.integers(0, n - w + 1))
        e = discover(df.iloc[lo:lo + w], cfg)
        members.append((lo, lo + w, e))
        for k in e:
            count[k] = count.get(k, 0) + 1
    return {k: c / B for k, c in count.items()}, members


def consensus(freq: dict, cfg: Config) -> dict:
    return {k: f for k, f in freq.items() if f >= cfg.stab_threshold}


def sliding_graphs(df: pd.DataFrame, cfg: Config, size: int, step: int, B=8):
    out = []
    size = min(size, len(df))
    for lo in range(0, len(df) - size + 1, max(step, 1)):
        freq, _ = stability(df.iloc[lo:lo + size].reset_index(drop=True), cfg, B=B, seed=lo)
        out.append({"start": lo, "end": lo + size, "freq": freq, "edges": consensus(freq, cfg)})
    return out


def graph_changes(windows):
    rows = []
    for k, w in enumerate(windows):
        cur = {e for e in w["edges"] if e[0] != e[2]}
        prev = {e for e in windows[k - 1]["edges"] if e[0] != e[2]} if k else set()
        rows.append({"window": k, "start": w["start"], "end": w["end"],
                     "appeared": sorted(cur - prev) if k else [], "disappeared": sorted(prev - cur) if k else []})
    return rows


def edge_timeline(windows):
    keys = sorted({e for w in windows for e in w["freq"] if e[0] != e[2]})
    mat = pd.DataFrame(0.0, index=[f"{s}(t-{l}) -> {d}" for s, l, d in keys],
                       columns=[f"{w['start']}-{w['end']}" for w in windows])
    for (s, l, d) in keys:
        for k, w in enumerate(windows):
            mat.iloc[keys.index((s, l, d)), k] = w["freq"].get((s, l, d), 0.0)
    return mat