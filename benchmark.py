import argparse
import numpy as np
import pandas as pd
from config import Config
from generator import generate
from recommend import CausalTwin


def run(n_systems, hidden, boot, adapt):
    rows = []
    for seed in range(n_systems):
        system = generate(seed, n_hidden=hidden)
        df = system.observe(T=2000, seed=seed)
        cfg = Config(target="stress", failure_threshold=system.thr, n_boot=boot, rollouts=200, steps=50)
        twin = CausalTwin(cfg).fit(df)
        if adapt:
            start = twin.detect_regime()
            if start is not None and len(df) - start >= 400:
                twin = CausalTwin(cfg).fit(df.iloc[start:].reset_index(drop=True))
        rec = twin.recommend()
        truth = system.true_edges()
        found = set(twin.graph_edges)
        tp = len(found & truth)
        prec = tp / len(found) if found else 0.0
        rec_ = tp / len(truth) if truth else 0.0
        base = system.failure_prob()
        anc = system.ancestors_of_target()
        row = {"seed": seed, "edge_precision": prec, "edge_recall": rec_, "base": base,
               "solved": rec is not None}
        if rec is not None:
            do = {c["variable"]: c["value"] for c in rec.changes}
            true_new = system.failure_prob(do)
            row.update({
                "causal_true_reduction": base - true_new,
                "causal_pred_reduction": rec.reduction,
                "causal_is_ancestor": all(c["variable"] in anc for c in rec.changes),
                "robust": rec.robust,
            })
            mu, sd = df.mean(), df.std()
            top = twin.correlation_ranking().index[0]
            sign = 1 if df[top].corr(df["stress"]) > 0 else -1
            val = float(mu[top] - sign * np.mean([abs(c["delta_std"]) for c in rec.changes]) * sd[top])
            row["corr_true_reduction"] = base - system.failure_prob({top: val})
            row["corr_is_ancestor"] = top in anc
        rows.append(row)
        print(f"system {seed}: P {prec:.2f} R {rec_:.2f} base {base:.3f} "
              f"causal {row.get('causal_true_reduction', float('nan')):.3f} "
              f"corr {row.get('corr_true_reduction', float('nan')):.3f}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=1)
    ap.add_argument("--boot", type=int, default=10)
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--out", default="benchmark_results.csv")
    a = ap.parse_args()
    res = run(a.n, a.hidden, a.boot, a.adapt)
    res.to_csv(a.out, index=False)
    s = res[res["solved"]]
    print("\nSummary")
    print(f"systems: {len(res)} | recommendation produced: {len(s)}")
    print(f"edge precision {res.edge_precision.mean():.2f} | edge recall {res.edge_recall.mean():.2f}")
    print(f"recommended variable is a true cause of target: {s.causal_is_ancestor.mean():.0%}")
    print(f"mean true failure-prob reduction, causal engine: {s.causal_true_reduction.mean():.3f}")
    print(f"mean true failure-prob reduction, correlation baseline: {s.corr_true_reduction.mean():.3f}")
    ok = 0.03
    print(f"intervention actually works (true drop >= {ok}): causal {(s.causal_true_reduction >= ok).mean():.0%} | correlation {(s.corr_true_reduction >= ok).mean():.0%}")
    print(f"most-correlated variable is a true cause of the target in {s.corr_is_ancestor.mean():.0%} of systems")
    print(f"causal engine beats correlation baseline in {(s.causal_true_reduction > s.corr_true_reduction + 0.005).mean():.0%} of systems")
    print(f"mean |predicted - true reduction|: {(s.causal_pred_reduction - s.causal_true_reduction).abs().mean():.3f}")


if __name__ == "__main__":
    main()