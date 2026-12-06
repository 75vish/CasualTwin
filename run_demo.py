import argparse
from config import Config
from generator import generate
from recommend import CausalTwin


def edge_scores(found, truth):
    f = set(found)
    tp = len(f & truth)
    return (tp / len(f) if f else 0.0), (tp / len(truth) if truth else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--backend", default="lasso")
    ap.add_argument("--hidden", type=int, default=1)
    ap.add_argument("--boot", type=int, default=15)
    ap.add_argument("--adapt", action="store_true")
    a = ap.parse_args()

    system = generate(a.seed, n_hidden=a.hidden)
    df = system.observe(T=2000, seed=a.seed)
    cfg = Config(target="stress", failure_threshold=system.thr, backend=a.backend, n_boot=a.boot)
    twin = CausalTwin(cfg).fit(df)
    full = twin
    start = twin.detect_regime()
    print(f"Regime change detected near row: {start}")
    if a.adapt and start is not None and len(df) - start >= 400:
        twin = CausalTwin(cfg).fit(df.iloc[start:].reset_index(drop=True))
        print(f"Refit on the latest regime (rows {start}-{len(df)})")

    p, r = edge_scores(twin.graph_edges, system.true_edges())
    print(f"Stable edges: {len(twin.graph_edges)} | precision {p:.2f} recall {r:.2f}")
    risk = twin.current_risk()
    print(f"Failure risk in the next {risk['horizon_steps']} steps: {risk['current_risk']:.0%} "
          f"(90% interval {risk['current_lo']:.0%} to {risk['current_hi']:.0%})")
    print(f"Per-step failure rate: model {risk['steady_rate']:.3f} | history {risk['history_rate']:.3f}")

    print("\nCorrelation ranking with target:")
    print(twin.correlation_ranking().round(3).to_string())

    rec = twin.recommend()
    if rec is None:
        print(f"\nNo recommendation ({twin.status}).")
        return
    print(f"\nRecommendation: {rec.text()}")
    print(f"Predicted failure probability: {rec.base:.3f} -> {rec.new:.3f}")
    print(f"Reduction {rec.reduction:.3f} (90% interval {rec.lo:.3f} to {rec.hi:.3f}), robust={rec.robust}")
    print(f"Causal path: {rec.explanation}")
    print(f"Negligible effect: {', '.join(twin.negligible) or 'none'}")
    print("Downstream effects:")
    print(rec.downstream.head(5).round(3).to_string(index=False))

    do = {c["variable"]: c["value"] for c in rec.changes}
    base_true = system.failure_prob()
    new_true = system.failure_prob(do)
    print(f"\nGround truth check: {base_true:.3f} -> {new_true:.3f} (true reduction {base_true - new_true:.3f})")
    top = twin.correlation_ranking().index[0]
    sign = 1 if df[top].corr(df["stress"]) > 0 else -1
    mag = sum(abs(c["delta_std"]) for c in rec.changes) / len(rec.changes)
    val = float(df[top].mean() - sign * mag * df[top].std())
    corr_true = system.failure_prob({top: val})
    print(f"Correlation baseline picks {top}: {base_true:.3f} -> {corr_true:.3f} (true reduction {base_true - corr_true:.3f})")

    dyn = full.dynamic_graph(size=700, step=300)
    print("\nDynamic graph, edges appearing or disappearing between windows:")
    for c in dyn["changes"]:
        print(f"  rows {c['start']}-{c['end']}: +{[f'{s}(t-{l})->{d}' for s, l, d in c['appeared']]} "
              f"-{[f'{s}(t-{l})->{d}' for s, l, d in c['disappeared']]}")


if __name__ == "__main__":
    main()