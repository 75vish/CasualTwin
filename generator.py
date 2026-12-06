from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class TrueSystem:
    names: list
    target: str
    edges: dict
    edges2: dict
    ar: np.ndarray
    nonlinear: np.ndarray
    noise: np.ndarray
    hidden: list
    max_lag: int = 2
    thr: float = 0.0

    @property
    def d(self):
        return len(self.names)

    def _W(self, edges):
        W = np.zeros((self.max_lag + 1, self.d, self.d))
        for (i, lag, j), w in edges.items():
            W[lag, i, j] = w
        return W

    def simulate(self, T, R=1, seed=0, do=None, burn=50, regime=None):
        rng = np.random.default_rng(seed)
        L, d = self.max_lag, self.d
        W1, W2 = self._W(self.edges), self._W(self.edges2)
        tot = T + burn
        x = np.zeros((R, tot, d))
        do_idx = {self.names.index(k): v for k, v in (do or {}).items()}
        for t in range(L, tot):
            reg2 = (regime == 2) or (regime is None and t - burn >= T // 2)
            W = W2 if reg2 else W1
            s = sum(x[:, t - lag, :] @ W[lag] for lag in range(1, L + 1))
            out = np.where(self.nonlinear, np.tanh(s), s)
            x[:, t, :] = self.ar * x[:, t - 1, :] + out + self.noise * rng.standard_normal((R, d))
            for i, v in do_idx.items():
                x[:, t, i] = v
        for i, v in do_idx.items():
            x[:, :, i] = v
        return x[:, burn:, :]

    def failure_prob(self, do=None, R=400, T=80, seed=123, regime=2):
        x = self.simulate(T, R, seed, do, regime=regime)
        return float((x[:, 20:, self.names.index(self.target)] > self.thr).mean())

    def observe(self, T=2000, seed=0):
        x = self.simulate(T, 1, seed)[0]
        df = pd.DataFrame(x, columns=self.names)
        return df.drop(columns=[self.names[i] for i in self.hidden])

    def true_edges(self, observed_only=True, regime=2):
        e = self.edges if regime == 1 else self.edges2
        hid = set(self.hidden)
        out = {(self.names[i], lag, self.names[j]) for (i, lag, j) in e
               if not (observed_only and (i in hid or j in hid))}
        out |= {(self.names[i], 1, self.names[i]) for i in range(self.d) if not (observed_only and i in hid)}
        return out

    def ancestors_of_target(self, regime=2):
        e = self.edges if regime == 1 else self.edges2
        tgt = self.names.index(self.target)
        anc, frontier = set(), {tgt}
        while frontier:
            new = {i for (i, _, j) in e if j in frontier} - anc - {tgt}
            anc |= new
            frontier = new
        return {self.names[i] for i in anc}


def generate(seed=0, d=8, edge_prob=0.16, n_hidden=0, regime_shift=True, max_lag=2):
    rng = np.random.default_rng(seed)
    names = [f"V{i}" for i in range(d - 1)] + ["stress"]
    tgt = d - 1
    edges = {}
    for i in range(d - 1):
        for j in range(d):
            if i == j:
                continue
            if rng.random() < edge_prob or (j == tgt and rng.random() < 0.18):
                edges[(i, int(rng.integers(1, max_lag + 1)), j)] = float(rng.choice([-1, 1]) * rng.uniform(0.4, 0.9))
    parents_t = [i for (i, _, j) in edges if j == tgt]
    while len(set(parents_t)) < 2:
        i = int(rng.integers(0, d - 1))
        edges[(i, int(rng.integers(1, max_lag + 1)), tgt)] = float(rng.choice([-1, 1]) * rng.uniform(0.5, 0.9))
        parents_t = [k for (k, _, j) in edges if j == tgt]
    probe = TrueSystem(names, "stress", edges, edges, np.zeros(d), np.zeros(d, bool), np.ones(d), [], max_lag)
    anc = {names.index(a) for a in probe.ancestors_of_target()}
    non_anc = [i for i in range(d - 1) if i not in anc]
    if non_anc and anc:
        dec = int(rng.choice(non_anc))
        src = int(rng.choice(sorted(anc)))
        if src != dec:
            edges[(src, 1, dec)] = float(rng.choice([-1, 1]) * rng.uniform(0.6, 0.9))
    ar = rng.uniform(0.3, 0.6, d)
    nonlinear = rng.random(d) < 0.4
    noise = rng.uniform(0.5, 1.0, d)
    for _ in range(30):
        C = np.zeros((d * max_lag, d * max_lag))
        for (i, lag, j), w in edges.items():
            C[j, (lag - 1) * d + i] += w
        for j in range(d):
            C[j, j] += ar[j]
        C[d:, :-d] = np.eye(d * (max_lag - 1))
        if max(abs(np.linalg.eigvals(C))) < 0.85:
            break
        edges = {k: v * 0.9 for k, v in edges.items()}
    edges2 = dict(edges)
    if regime_shift:
        ct = sorted([k for k in edges2 if k[2] == tgt], key=lambda k: -abs(edges2[k]))
        if len(ct) > 2:
            edges2.pop(ct[0])
        parents = {k[0] for k in edges2 if k[2] == tgt}
        pool = [i for i in range(d - 1) if i not in parents]
        i = int(rng.choice(pool)) if pool else int(rng.integers(0, d - 1))
        edges2[(i, 1, tgt)] = float(rng.choice([-1, 1]) * 0.9)
    hidden = []
    if n_hidden:
        hidden = [int(h) for h in rng.choice(list(range(d - 1)), size=n_hidden, replace=False)]
    sysm = TrueSystem(names, "stress", edges, edges2, ar, nonlinear, noise, hidden, max_lag)
    base = sysm.simulate(3000, 1, seed=999, regime=2)[0, :, tgt]
    sysm.thr = float(np.quantile(base, 0.9))
    return sysm