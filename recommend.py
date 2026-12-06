from dataclasses import dataclass
from typing import Optional, List
import numpy as np
import pandas as pd
import networkx as nx
from config import Config
from ingest import clean, is_binary
from discovery import stability, consensus, sliding_graphs, graph_changes, edge_timeline
from scm import LearnedSCM


@dataclass
class Rec:
    changes: List[dict]
    base: float
    new: float
    reduction: float
    lo: float
    hi: float
    robust: bool
    mode: str
    kind: str = "single"
    partial: bool = False
    explanation: str = ""
    caveat: str = ""
    downstream: Optional[pd.DataFrame] = None

    @property
    def variable(self):
        return self.changes[0]["variable"]

    @property
    def new_value(self):
        return self.changes[0]["value"]

    @property
    def delta_std(self):
        return self.changes[0]["delta_std"]

    @property
    def pct_change(self):
        return self.changes[0]["pct_change"]

    @property
    def base_prob(self):
        return self.base

    @property
    def new_prob(self):
        return self.new

    def text(self):
        parts = []
        for c in self.changes:
            verb = "Increase" if c["delta_std"] > 0 else "Decrease"
            if c["binary"]:
                parts.append(f"set {c['variable']} to {int(c['value'])}")
            elif c["pct_change"] is not None:
                parts.append(f"{verb.lower()} {c['variable']} by {abs(c['pct_change']):.1f}% ({abs(c['delta_std']):.2f} std)")
            else:
                parts.append(f"{verb.lower()} {c['variable']} by {abs(c['delta_std']):.2f} std")
        s = " and ".join(parts)
        return s[0].upper() + s[1:]


class CausalTwin:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.warnings = []

    def fit(self, df: pd.DataFrame):
        cfg = self.cfg
        if cfg.target not in df.columns:
            raise ValueError(f"Target '{cfg.target}' is not a column of the data.")
        self.df = df.reset_index(drop=True)
        tgt = self.df[cfg.target]
        self.kind = "binary" if is_binary(tgt) else "continuous"
        if self.kind == "binary":
            if tgt.sum() < 5:
                raise ValueError("The failure label has fewer than 5 failures, there is too little to learn from.")
            if tgt.sum() > len(tgt) - 5:
                raise ValueError("The failure label is almost always 1, check that the right column was chosen.")
            self.thr = 0.5
        else:
            if cfg.failure_threshold is not None:
                self.thr = float(cfg.failure_threshold)
            elif cfg.failure_direction == "low":
                self.thr = float(tgt.quantile(1 - cfg.failure_quantile))
            else:
                self.thr = float(tgt.quantile(cfg.failure_quantile))
        if cfg.contemporaneous is None:
            cfg.contemporaneous = self.kind == "binary"
        self.exogenous = [c for c in cfg.exogenous_list() if c in self.df.columns]
        self.actionable = [c for c in cfg.actionable_list(self.df.columns) if self.df[c].std() > 1e-12]
        if not self.actionable:
            raise ValueError("No actionable variables with any variation, choose variables you can change.")
        self.freq, members = stability(self.df, cfg)
        self.graph_edges = consensus(self.freq, cfg)
        if not any(e[2] == cfg.target and e[0] != cfg.target for e in self.graph_edges):
            self.warnings.append("No stable causes of the target were found. The data may lack signal, "
                                 "have too few rows, or the causes may act within one time step.")
        into = [e for e in self.graph_edges if e[2] == cfg.target and e[0] != cfg.target]
        lag0 = [e[0] for e in into if e[1] == 0]
        if lag0:
            self.warnings.append("Same-time-step links into the target were used (" + ", ".join(sorted(set(lag0))) +
                                 "). Their direction is assumed (variable -> target), not learned. If the target is a "
                                 "symptom of these variables, interventions on them are unreliable.")
        self.members = [LearnedSCM(e, cfg, self.thr, self.kind).fit(self.df.iloc[lo:hi].reset_index(drop=True))
                        for lo, hi, e in members]
        self.point = LearnedSCM(self.graph_edges, cfg, self.thr, self.kind).fit(self.df)
        self.mu, self.sd = self.df.mean(), self.df.std()
        self.lo_, self.hi_ = self.df.min(), self.df.max()
        self.binary_cols = {c for c in self.df.columns if is_binary(self.df[c])}
        self.effects, self.pair_effects, self.rec = None, None, None
        self.status = "fitted"
        return self

    def _mode(self, mode):
        return mode or self.cfg.objective

    def _seed(self):
        return self.cfg.seed + 1

    def history_rate(self):
        t = self.df[self.cfg.target]
        if self.kind == "binary":
            return float(t.mean())
        return float((t > self.thr).mean() if self.cfg.failure_direction == "high" else (t < self.thr).mean())

    def current_risk(self):
        cfg, s = self.cfg, self._seed()
        cur = np.array([m.metric({}, "current", s) for m in self.members])
        std = np.array([m.metric({}, "steady", s) for m in self.members])
        return {"horizon_steps": cfg.horizon, "current_risk": float(np.median(cur)),
                "current_lo": float(np.quantile(cur, 0.05)), "current_hi": float(np.quantile(cur, 0.95)),
                "steady_rate": float(np.median(std)), "history_rate": self.history_rate()}

    def candidates(self, v):
        out = []
        if v in self.binary_cols:
            for val in (0.0, 1.0):
                out.append((val, (val - self.mu[v]) / self.sd[v]))
        else:
            for d in self.cfg.deltas:
                for sgn in (-1, 1):
                    val = float(self.mu[v] + sgn * d * self.sd[v])
                    if self.lo_[v] - 1e-9 <= val <= self.hi_[v] + 1e-9:
                        out.append((val, sgn * d))
        return out

    def sweep(self, mode=None):
        mode, s = self._mode(mode), self._seed()
        base = np.array([m.metric({}, mode, s) for m in self.members])
        eff = {}
        for v in self.actionable:
            for val, dstd in self.candidates(v):
                red = np.array([b - m.metric({v: val}, mode, s) for m, b in zip(self.members, base)])
                eff[(v, round(dstd, 4))] = {"value": val, "red": red}
        self.effects, self.base_arr, self.sweep_mode = eff, base, mode
        self.base_prob = float(np.median(base))
        return eff

    def _change(self, v, val, dstd):
        mu, sd = self.mu[v], self.sd[v]
        pct = float((val - mu) / abs(mu) * 100) if abs(mu) > 0.5 * sd and v not in self.binary_cols else None
        return {"variable": v, "value": float(val), "delta_std": float(dstd), "pct_change": pct,
                "binary": v in self.binary_cols}

    def recommend(self, mode=None, allow_pairs=True):
        cfg, mode = self.cfg, self._mode(mode)
        if self.effects is None or self.sweep_mode != mode:
            self.sweep(mode)
        base = self.base_prob
        need = min(cfg.min_reduction, 0.5 * base)
        best_by_var = {}
        for (v, d), e in self.effects.items():
            med = float(np.median(e["red"]))
            if v not in best_by_var or med > best_by_var[v][2]:
                best_by_var[v] = (d, e["value"], med)
        self.negligible = [v for v, (_, _, med) in best_by_var.items() if med < 0.01]
        self.best_by_var = best_by_var
        if base < 0.01:
            self.status = "low_risk"
            self.rec = None
            return None
        pick = None
        for (v, d), e in sorted(self.effects.items(), key=lambda kv: abs(kv[0][1])):
            med = float(np.median(e["red"]))
            if med >= need and (pick is None or abs(d) < abs(pick[1]) or
                                (abs(d) == abs(pick[1]) and med > pick[3])):
                pick = (v, d, e, med)
        if pick:
            v, d, e, med = pick
            red = e["red"]
            self.rec = Rec([self._change(v, e["value"], d)], base, base - med, med,
                           float(np.quantile(red, 0.05)), float(np.quantile(red, 0.95)),
                           bool(np.quantile(red, 0.05) > 0), mode)
            self.status = "single"
        elif allow_pairs:
            self.rec = self._pair(mode, need)
        if self.rec is None and self.status not in ("pair", "partial"):
            self.status = "none"
        if self.rec:
            self.rec.explanation = self.explain([c["variable"] for c in self.rec.changes])
            lag0 = {e[0] for e in self.graph_edges if e[2] == cfg.target and e[1] == 0}
            lag_pos = {e[0] for e in self.graph_edges if e[2] == cfg.target and e[1] > 0}
            hinge = set()
            for c in self.rec.changes:
                G = nx.DiGraph([(s, d) for (s, l, d) in self.graph_edges if s != d])
                if c["variable"] in G and cfg.target in G and nx.has_path(G, c["variable"], cfg.target):
                    for p in nx.all_simple_paths(G, c["variable"], cfg.target, cutoff=4):
                        if p[-2] in lag0 and p[-2] not in lag_pos:
                            hinge.add(p[-2])
                        else:
                            hinge = set()
                            break
            if hinge and "No stable directed path" not in self.rec.explanation:
                self.rec.caveat = ("This recommendation relies on a same-time-step link (" + ", ".join(sorted(hinge)) +
                                   " -> target) whose direction is assumed, not learned.")
            if "No stable directed path" in self.rec.explanation:
                self.rec.robust = False
                self.rec.caveat = ("No stable causal path from the changed variable to the target was found in the graph. "
                                   "The predicted effect comes from weak or unstable links, so treat it as a hint, not a recommendation.")
            self.rec.downstream = self.downstream({c["variable"]: c["value"] for c in self.rec.changes}, mode)
        return self.rec

    def _pair(self, mode, need):
        s = self._seed()
        top = sorted(self.best_by_var.items(), key=lambda kv: -kv[1][2])[:4]
        top = [(v, d, val) for v, (d, val, med) in top if med > 0.005]
        best, partial = None, None
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                (va, da, xa), (vb, db, xb) = top[a], top[b]
                for k in sorted(self.cfg.deltas):
                    ca = None if va in self.binary_cols else float(self.mu[va] + np.sign(da) * k * self.sd[va])
                    cb = None if vb in self.binary_cols else float(self.mu[vb] + np.sign(db) * k * self.sd[vb])
                    ca = xa if ca is None else ca
                    cb = xb if cb is None else cb
                    if not (self.lo_[va] <= ca <= self.hi_[va] and self.lo_[vb] <= cb <= self.hi_[vb]):
                        continue
                    red = np.array([bs - m.metric({va: ca, vb: cb}, mode, s)
                                    for m, bs in zip(self.members, self.base_arr)])
                    med = float(np.median(red))
                    cand = (med, k, va, ca, da, vb, cb, db, red)
                    if partial is None or med > partial[0]:
                        partial = cand
                    if med >= need and (best is None or k < best[1] or (k == best[1] and med > best[0])):
                        best = cand
        pick, kind = (best, "pair") if best else (partial, "partial")
        if pick is None:
            return None
        med, k, va, ca, da, vb, cb, db, red = pick
        self.status = "pair" if best else "partial"
        sa = np.sign(da) * k if va not in self.binary_cols else da
        sb = np.sign(db) * k if vb not in self.binary_cols else db
        return Rec([self._change(va, ca, sa), self._change(vb, cb, sb)], self.base_prob, self.base_prob - med, med,
                   float(np.quantile(red, 0.05)), float(np.quantile(red, 0.95)),
                   bool(np.quantile(red, 0.05) > 0 and best is not None), mode, kind="pair", partial=best is None)

    def explain(self, variables):
        G = nx.DiGraph()
        for (s, lag, dst), f in self.graph_edges.items():
            if s != dst:
                G.add_edge(s, dst, f=f)
        tgt, lines = self.cfg.target, []
        for var in variables:
            if var not in G or tgt not in G or not nx.has_path(G, var, tgt):
                lines.append(f"No stable directed path from {var} to {tgt} was found in the consensus graph.")
                continue
            paths = sorted(nx.all_simple_paths(G, var, tgt, cutoff=4),
                           key=lambda p: -min(G[a][b]["f"] for a, b in zip(p, p[1:])))
            p = paths[0]
            st = min(G[a][b]["f"] for a, b in zip(p, p[1:]))
            lines.append(" -> ".join(p) + f"  (weakest-link edge stability {st:.0%})")
        return "\n".join(lines)

    def downstream(self, do, mode=None, min_shift=0.05):
        mode, s = self._mode(mode), self._seed()
        a = self.point.means({}, mode, s)
        b = self.point.means(do, mode, s)
        rows = []
        for i, nm in enumerate(self.point.names):
            if nm in do:
                continue
            shift = (b[i] - a[i]) / self.sd[nm]
            if abs(shift) >= min_shift:
                rows.append({"variable": nm, "before": float(a[i]), "after": float(b[i]), "shift_in_std": float(shift)})
        out = pd.DataFrame(rows, columns=["variable", "before", "after", "shift_in_std"])
        return out.reindex(out.shift_in_std.abs().sort_values(ascending=False).index).reset_index(drop=True)

    def what_if(self, do: dict, mode=None):
        mode, s = self._mode(mode), self._seed()
        base = np.array([m.metric({}, mode, s) for m in self.members])
        new = np.array([m.metric(do, mode, s) for m in self.members])
        red = base - new
        traj_b, traj_n = self.point.trajectory({}, s), self.point.trajectory(do, s)
        return {"mode": mode, "base": float(np.median(base)), "new": float(np.median(new)),
                "reduction": float(np.median(red)), "lo": float(np.quantile(red, 0.05)),
                "hi": float(np.quantile(red, 0.95)), "downstream": self.downstream(do, mode),
                "traj_base": traj_b, "traj_new": traj_n}

    def edge_table(self):
        ct = self.point.coef_table()
        rows = []
        for (s, lag, d), f in sorted(self.graph_edges.items(), key=lambda kv: -kv[1]):
            m = ct[(ct.source == s) & (ct.lag == lag) & (ct.target == d)]
            rows.append({"source": s, "lag": lag, "target": d, "stability": f,
                         "coefficient": float(m.coefficient.iloc[0]) if len(m) else np.nan,
                         "std_coefficient": float(m.std_coefficient.iloc[0]) if len(m) else np.nan})
        return pd.DataFrame(rows, columns=["source", "lag", "target", "stability", "coefficient", "std_coefficient"])

    def correlation_ranking(self):
        c = self.df[self.actionable].corrwith(self.df[self.cfg.target]).fillna(0.0)
        return c.reindex(c.abs().sort_values(ascending=False).index)

    def detect_regime(self, B=5):
        n = len(self.df)
        size = max(n // 5, 8 * self.cfg.max_lag + 80)
        w = sliding_graphs(self.df, self.cfg, size, max(size // 2, 1), B)
        tgt = self.cfg.target
        sets = [{(e[0], e[1]) for e in x["edges"] if e[2] == tgt and e[0] != tgt} for x in w]
        start = None
        for k in range(1, len(sets)):
            union = sets[k] | sets[k - 1]
            jac = len(sets[k] & sets[k - 1]) / len(union) if union else 1.0
            if jac < 0.6:
                start = w[k]["start"]
        return start

    def dynamic_graph(self, size=None, step=None, B=6):
        n = len(self.df)
        size = size or max(n // 4, 8 * self.cfg.max_lag + 80)
        step = step or max(size // 2, 1)
        w = sliding_graphs(self.df, self.cfg, size, step, B)
        return {"windows": w, "changes": graph_changes(w), "timeline": edge_timeline(w)}


def build_twin(raw: pd.DataFrame, cfg: Config, events: pd.DataFrame = None):
    df, report = clean(raw, cfg, events)
    exo = list(dict.fromkeys(cfg.exogenous_list() + [c for c in report["events"] if c in df.columns]))
    cfg.exogenous = exo
    twin = CausalTwin(cfg).fit(df)
    return twin, report