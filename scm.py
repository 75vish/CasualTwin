import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from config import Config


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LearnedSCM:
    def __init__(self, edges: dict, cfg: Config, thr: float, kind: str = "continuous"):
        self.edges, self.cfg, self.thr, self.kind = edges, cfg, thr, kind

    def fit(self, df: pd.DataFrame, ridge=1.0):
        cfg, L = self.cfg, self.cfg.max_lag
        self.names = list(df.columns)
        self.X = df.values.astype(float)
        n, d = self.X.shape
        self.mu, self.sd = self.X.mean(0), self.X.std(0) + 1e-12
        self.tgt = self.names.index(cfg.target)
        ix = {nm: i for i, nm in enumerate(self.names)}
        exo = set(cfg.exogenous_list())
        self.nodes = []
        for j, nm in enumerate(self.names):
            if nm in exo:
                self.nodes.append({"type": "exo"})
                continue
            par = {(ix[s], lag) for (s, lag, dst) in self.edges if dst == nm and s in ix}
            par.add((j, 1))
            par = sorted(par)
            idx = np.array([i for i, _ in par])
            lags = np.array([l for _, l in par])
            F = np.column_stack([self.X[L - lag:n - lag, i] for i, lag in par])
            y = self.X[L:, j]
            if j == self.tgt and self.kind == "binary":
                node = self._fit_logit(F, y)
            else:
                Fm, ym = F.mean(0), y.mean()
                A = (F - Fm).T @ (F - Fm) + ridge * np.eye(F.shape[1])
                coef = np.linalg.solve(A, (F - Fm).T @ (y - ym))
                icpt = ym - Fm @ coef
                node = {"type": "ridge", "coef": coef, "icpt": icpt, "res": y - (icpt + F @ coef)}
            node.update(idx=idx, lags=lags)
            self.nodes.append(node)
        return self

    def _fit_logit(self, F, y):
        pos = float(y.sum())
        if pos < 1 or pos > len(y) - 1:
            return {"type": "const", "p": (pos + 0.5) / (len(y) + 1)}
        fm, fs = F.mean(0), F.std(0) + 1e-12
        m = LogisticRegression(C=1.0, max_iter=400).fit((F - fm) / fs, y)
        return {"type": "logit", "coef": m.coef_[0], "icpt": float(m.intercept_[0]), "fm": fm, "fs": fs}

    def rollout(self, do=None, R=None, steps=None, seed=0, init="random"):
        cfg, L = self.cfg, self.cfg.max_lag
        R, steps = R or cfg.rollouts, steps or cfg.steps
        burn = cfg.burn if init == "random" else 0
        rng = np.random.default_rng(seed)
        n, d = self.X.shape
        T = L + burn + steps
        x = np.zeros((R, T, d))
        if init == "random":
            starts = rng.integers(0, n - L, R)
            for k in range(L):
                x[:, k, :] = self.X[starts + k]
        else:
            x[:, :L, :] = self.X[-L:][None]
        do_i = {self.names.index(k): float(v) for k, v in (do or {}).items()}
        for i, v in do_i.items():
            x[:, :L, i] = v
        fail = np.zeros((R, T))
        order = [j for j in range(d) if j != self.tgt] + [self.tgt]
        lo, hi = self.mu - 12 * self.sd, self.mu + 12 * self.sd
        for t in range(L, T):
            for j in order:
                node = self.nodes[j]
                u = rng.random(R)
                typ = node["type"]
                if typ == "exo":
                    val = self.X[(u * n).astype(int), j]
                elif typ == "ridge":
                    m = node["icpt"] + x[:, t - node["lags"], node["idx"]] @ node["coef"]
                    r = node["res"]
                    val = np.clip(m + r[(u * len(r)).astype(int)], lo[j], hi[j])
                else:
                    if typ == "const":
                        p = np.full(R, node["p"])
                    else:
                        z = ((x[:, t - node["lags"], node["idx"]] - node["fm"]) / node["fs"]) @ node["coef"] + node["icpt"]
                        p = _sigmoid(z)
                    val = (u < p).astype(float)
                    fail[:, t] = p
                if j in do_i:
                    val = np.full(R, do_i[j])
                x[:, t, j] = val
            if self.kind != "binary":
                v = x[:, t, self.tgt]
                fail[:, t] = (v > self.thr) if cfg.failure_direction == "high" else (v < self.thr)
        s = L + burn
        return x[:, s:, :], fail[:, s:]

    def metric(self, do=None, mode="steady", seed=0):
        if mode == "current":
            _, f = self.rollout(do, steps=self.cfg.horizon, seed=seed, init="recent")
            return float((1.0 - np.prod(1.0 - f, axis=1)).mean())
        _, f = self.rollout(do, seed=seed, init="random")
        return float(f.mean())

    def means(self, do=None, mode="steady", seed=0):
        if mode == "current":
            x, _ = self.rollout(do, steps=self.cfg.horizon, seed=seed, init="recent")
        else:
            x, _ = self.rollout(do, seed=seed, init="random")
        return x.mean(axis=(0, 1))

    def trajectory(self, do=None, seed=0):
        x, f = self.rollout(do, steps=self.cfg.horizon, seed=seed, init="recent")
        tg = x[:, :, self.tgt]
        return {"mean": tg.mean(0), "q10": np.quantile(tg, 0.1, axis=0), "q90": np.quantile(tg, 0.9, axis=0),
                "risk": f.mean(0)}

    def coef_table(self):
        rows = []
        for j, node in enumerate(self.nodes):
            if node["type"] in ("exo", "const"):
                continue
            for k, (i, lag) in enumerate(zip(node["idx"], node["lags"])):
                if node["type"] == "ridge":
                    c = float(node["coef"][k])
                    sc = c * self.sd[i] / self.sd[j]
                else:
                    sc = float(node["coef"][k])
                    c = sc / float(node["fs"][k])
                rows.append({"source": self.names[i], "lag": int(lag), "target": self.names[j],
                             "coefficient": c, "std_coefficient": sc})
        return pd.DataFrame(rows)