import traceback
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from config import Config
from ingest import clean, is_binary, detect_time_col, event_feature_names, looks_like_event_log, event_log_to_frame
from generator import generate
from demo_data import cloud_service
from recommend import CausalTwin

st.set_page_config(page_title="CausalTwin", layout="wide")
S = st.session_state


def read_csv(file):
    return pd.read_csv(file, sep=None, engine="python")


def draw_graph(edges, target, highlight=None, title=""):
    nodes = sorted({e[0] for e in edges} | {e[2] for e in edges} | {target})
    if len(nodes) == 1:
        return None
    others = [n for n in nodes if n != target]
    pos = {target: (0.0, 0.0)}
    for i, n in enumerate(others):
        a = 2 * np.pi * i / max(len(others), 1)
        pos[n] = (np.cos(a) * 1.0, np.sin(a) * 1.0)
    fig = go.Figure()
    for (s, lag, d), val in edges.items():
        if s == d:
            continue
        stab = val["stability"] if isinstance(val, dict) else val
        sign = val.get("sign", 1) if isinstance(val, dict) else 1
        x0, y0 = pos[s]
        x1, y1 = pos[d]
        hot = highlight and (s, d) in highlight
        color = "#e4572e" if hot else ("#2a9d8f" if sign >= 0 else "#c1121f")
        fig.add_annotation(x=x1 * 0.88 + x0 * 0.12, y=y1 * 0.88 + y0 * 0.12, ax=x0, ay=y0, xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.2,
                           arrowwidth=1 + 5 * stab, arrowcolor=color, opacity=0.85)
        fig.add_trace(go.Scatter(x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers",
                                 marker=dict(size=10, opacity=0),
                                 hovertext=f"{s}(t-{lag}) -> {d}<br>stability {stab:.0%}", hoverinfo="text",
                                 showlegend=False))
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                             text=nodes, textposition="top center",
                             marker=dict(size=[26 if n == target else 18 for n in nodes],
                                         color=["#e4572e" if n == target else "#264653" for n in nodes]),
                             hoverinfo="text", showlegend=False))
    fig.update_layout(height=520, title=title, xaxis=dict(visible=False, range=[-1.5, 1.5]),
                      yaxis=dict(visible=False, range=[-1.5, 1.5]), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def edges_with_sign(twin):
    et = twin.edge_table()
    out = {}
    for _, r in et.iterrows():
        out[(r.source, int(r.lag), r.target)] = {"stability": float(r.stability),
                                                 "sign": 1 if (r.coefficient if r.coefficient == r.coefficient else 1) >= 0 else -1}
    return out


def guess_target(df, cols):
    def numeric(c):
        return pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.9
    for p in ("failure", "fail", "anomaly", "fault", "label", "alarm", "target", "stress", "latency"):
        for c in cols:
            if p in c.lower() and numeric(c):
                return c
    for c in reversed(cols):
        if numeric(c):
            return c
    return cols[-1]


def pct(x):
    return f"{100 * x:.1f}%"


st.title("CausalTwin")
st.caption("A causal digital twin: discovers why a system fails, simulates interventions, and recommends the smallest fix.")

with st.sidebar:
    st.header("1. Data")
    source = st.radio("Source", ["Upload files", "Demo: cloud service (with events)", "Demo: random simulated system"])
    raw, events, truth, raw_run = None, None, None, None
    if source == "Upload files":
        f = st.file_uploader("Time-series CSV", type=["csv", "txt", "tsv"])
        fe = st.file_uploader("Event log CSV (optional: time column + event type column)", type=["csv", "txt", "tsv"])
        if f is not None:
            try:
                raw = read_csv(f)
            except Exception as e:
                st.error(f"Could not read the file: {e}")
        if fe is not None:
            try:
                events = read_csv(fe)
            except Exception as e:
                st.error(f"Could not read the event file: {e}")
    elif source.startswith("Demo: cloud"):
        raw, events = cloud_service()
    else:
        seed = st.number_input("System seed", 0, 999, 6)
        truth = generate(int(seed), n_hidden=1)
        raw = truth.observe(T=2000, seed=int(seed))

    if raw is not None:
        raw.columns = [str(c).strip() for c in raw.columns]
        if looks_like_event_log(raw):
            try:
                raw, step = event_log_to_frame(raw)
                events = None
                st.info(f"This file looks like an event log, so it was turned into event counts per time bin ({step}). "
                        "Pick one event type as the failure and the others as things you can change.")
            except ValueError as e:
                st.error(str(e))
                st.stop()
        elif sum(pd.to_numeric(raw[c], errors="coerce").notna().mean() >= 0.9 for c in raw.columns) < 2:
            st.error("This file needs at least 2 numeric columns (sensor readings or a failure label). "
                     "If it is an event log, it should have a time column and an event-type column.")
            st.stop()
        cols = list(raw.columns)
        tdet = detect_time_col(raw)
        default_target = guess_target(raw, [c for c in cols if c != tdet])
        st.header("2. Setup")
        time_col = st.selectbox("Time column", ["(none)"] + cols, index=(cols.index(tdet) + 1) if tdet in cols else 0)
        tcols = [c for c in cols if c != (None if time_col == "(none)" else time_col)]
        target = st.selectbox("Failure / target column", tcols, index=tcols.index(default_target) if default_target in tcols else 0)
        ignore = st.multiselect("Columns to ignore", [c for c in cols if c not in (target, time_col)],
                                default=["failure"] if "failure" in cols and target != "failure" else [])
        evt_names = []
        if events is not None:
            evt_names = event_feature_names(events)
        pool = [c for c in cols if c not in (target, time_col) and c not in ignore]
        default_act = [c for c in ["pool_size"] if c in pool] or pool[: min(4, len(pool))]
        actionable = st.multiselect("Actionable variables (things you can change)", pool + [e for e in evt_names if e not in pool],
                                    default=default_act)
        raw_run = raw
        tnum = pd.to_numeric(raw[target], errors="coerce")
        if tnum.notna().mean() < 0.9:
            vals = [str(v) for v in raw[target].dropna().astype(str).value_counts().index[:50]]
            fail_val = st.selectbox("Value of the target that means failure", vals, index=len(vals) - 1 if len(vals) > 1 else 0)
            raw_run = raw.copy()
            raw_run[target] = (raw[target].astype(str) == fail_val).astype(int)
            tnum = raw_run[target]
        tkind_binary = False
        try:
            tkind_binary = is_binary(tnum.dropna())
        except Exception:
            pass
        if tkind_binary:
            st.info("Target looks like a 0/1 failure label.")
            direction, thr_mode, thr_val = "high", "label", None
        else:
            direction = st.radio("Failure means target is", ["high", "low"], horizontal=True)
            thr_mode = st.radio("Failure threshold", ["percentile", "value"], horizontal=True)
            if thr_mode == "percentile":
                thr_val = st.slider("Percentile", 0.50, 0.99, 0.90, 0.01)
            else:
                thr_val = st.number_input("Threshold value", value=float(tnum.quantile(0.9)))
        with st.expander("Advanced"):
            backend = st.selectbox("Discovery backend", ["lasso", "pcmci"])
            max_lag = st.slider("Max lag (time steps)", 1, 6, 3)
            n_boot = st.slider("Stability resamples", 6, 30, 12)
            horizon = st.slider("Risk horizon (steps)", 6, 120, 24)
            objective = st.radio("Optimise for", ["steady", "current"], horizontal=True,
                                 format_func=lambda x: "Long-run failure rate" if x == "steady" else "Risk from the current state")
            contemp = st.selectbox("Same-time-step effects on target", ["auto", "yes", "no"])
            adapt = st.checkbox("Adapt to the latest regime if a change is detected", value=True)
        run = st.button("Run CausalTwin", type="primary")
    else:
        run = False

if raw is None:
    st.info("Upload a time-series CSV (and optionally an event log) in the sidebar, or pick a demo dataset.")
    st.stop()

if run:
    try:
        with st.spinner("Cleaning data, discovering causes, building the twin..."):
            keep = [c for c in raw.columns if c not in ignore]
            cfg = Config(
                target=target, actionable=[a for a in actionable if not a.startswith("evt_")] +
                [a for a in actionable if a.startswith("evt_")],
                time_col=None if time_col == "(none)" else time_col, backend=backend, max_lag=max_lag, n_boot=n_boot,
                horizon=horizon, objective=objective, failure_direction=direction,
                failure_quantile=thr_val if thr_mode == "percentile" else 0.9,
                failure_threshold=thr_val if thr_mode == "value" else None,
                contemporaneous={"auto": None, "yes": True, "no": False}[contemp])
            df, report = clean(raw_run[keep], cfg, events)
            cfg.exogenous = [c for c in report["events"] if c in df.columns]
            cfg.actionable = [a for a in cfg.actionable if a in df.columns]
            twin = CausalTwin(cfg).fit(df)
            regime = twin.detect_regime()
            adapted = None
            if adapt and regime is not None and len(df) - regime >= 400:
                twin = CausalTwin(cfg).fit(df.iloc[regime:].reset_index(drop=True))
                adapted = regime
            rec = twin.recommend()
            risk = twin.current_risk()
        S.update(twin=twin, report=report, rec=rec, risk=risk, regime=regime, adapted=adapted, dyn=None,
                 full_df=df, truth=truth if source.startswith("Demo: random") else None, cfg=cfg)
    except ValueError as e:
        st.error(str(e))
        S.pop("twin", None)
    except Exception as e:
        st.error(f"Something went wrong ({type(e).__name__}): {e}")
        with st.expander("Details"):
            st.code(traceback.format_exc())
        S.pop("twin", None)

if "twin" not in S:
    st.subheader("Preview")
    st.dataframe(raw.head(20), width="stretch")
    st.caption("Choose the target and actionable variables, then press Run CausalTwin.")
    st.stop()

twin, report, rec, risk, cfg = S["twin"], S["report"], S["rec"], S["risk"], S["cfg"]
tabs = st.tabs(["Overview", "Causal graph", "Dynamic graph", "Recommendation", "What-if", "Validation", "Method & limits"])

with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Failure risk, next {risk['horizon_steps']} steps", pct(risk["current_risk"]),
              help=f"90% interval {pct(risk['current_lo'])} to {pct(risk['current_hi'])}")
    c2.metric("Per-step failure rate (model)", pct(risk["steady_rate"]))
    c3.metric("Per-step failure rate (history)", pct(risk["history_rate"]))
    st.caption(f"Risk interval across the model ensemble: {pct(risk['current_lo'])} to {pct(risk['current_hi'])}.")
    for w in report["warnings"] + twin.warnings:
        st.warning(w)
    if S.get("adapted") is not None:
        st.info(f"A change in causal structure was detected near row {S['adapted']}. The twin was refit on the latest regime.")
    elif S.get("regime") is not None:
        st.info(f"A change in causal structure was detected near row {S['regime']}.")
    if report["events"]:
        st.success("Event types turned into binary features: " + ", ".join(report["events"]))
    if report["dropped"]:
        st.caption("Columns dropped during cleaning: " + "; ".join(f"{c} ({r})" for c, r in report["dropped"]))
    d = twin.df
    y = d[cfg.target]
    fig = go.Figure(go.Scatter(y=y, mode="lines", name=cfg.target))
    if twin.kind == "continuous":
        fig.add_hline(y=twin.thr, line_dash="dash", line_color="#e4572e", annotation_text="failure threshold")
    fig.update_layout(height=300, title=f"{cfg.target} over time", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(d.head(15), width="stretch")

with tabs[1]:
    edges = edges_with_sign(twin)
    hl = None
    if rec is not None:
        hl = set()
        for c in rec.changes:
            import networkx as nx
            G = nx.DiGraph([(s, dd) for (s, l, dd) in twin.graph_edges if s != dd])
            if c["variable"] in G and cfg.target in G and nx.has_path(G, c["variable"], cfg.target):
                p = nx.shortest_path(G, c["variable"], cfg.target)
                hl |= set(zip(p, p[1:]))
    fig = draw_graph(edges, cfg.target, hl, "Consensus causal graph (line width = stability, green = positive effect, red = negative, orange = recommended path)")
    if fig is None:
        st.warning("No stable edges were found.")
    else:
        st.plotly_chart(fig, width="stretch")
    et = twin.edge_table()
    st.dataframe(et[et.source != et.target].round(3), width="stretch")

with tabs[2]:
    n = len(S["full_df"])
    size = st.slider("Window size (rows)", 150, max(n // 2, 160), max(n // 4, 150), 50)
    step = st.slider("Step (rows)", 50, max(size, 60), max(size // 2, 50), 25)
    if st.button("Compute dynamic graph"):
        with st.spinner("Re-discovering causes in sliding windows..."):
            full = CausalTwin(cfg).fit(S["full_df"])
            S["dyn"] = full.dynamic_graph(size=size, step=step, B=6)
    dyn = S.get("dyn")
    if dyn is None:
        st.info("Press the button to see how the causal graph changes over time.")
    else:
        w = dyn["windows"]
        k = st.slider("Window", 0, len(w) - 1, 0)
        ed = {e: {"stability": f, "sign": 1} for e, f in w[k]["edges"].items()}
        fig = draw_graph(ed, cfg.target, None, f"Causal graph for rows {w[k]['start']} to {w[k]['end']}")
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        ch = dyn["changes"][k]
        fmt = lambda L: ", ".join(f"{s}(t-{l}) -> {d}" for s, l, d in L) or "none"
        st.write(f"**Appeared vs previous window:** {fmt(ch['appeared'])}")
        st.write(f"**Disappeared vs previous window:** {fmt(ch['disappeared'])}")
        tl = dyn["timeline"]
        if len(tl):
            hm = go.Figure(go.Heatmap(z=tl.values, x=list(tl.columns), y=list(tl.index), colorscale="Teal", zmin=0, zmax=1))
            hm.update_layout(height=max(300, 22 * len(tl)), title="Edge stability across windows",
                             margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(hm, width="stretch")

with tabs[3]:
    if rec is None:
        if twin.status == "low_risk":
            st.success("Failure risk is already very low, no intervention is needed.")
        else:
            st.warning("No intervention within the observed range reduces failure risk enough. The causes of the target "
                       "may not be actionable, or the effect is weak.")
    else:
        if rec.partial:
            st.warning("No intervention reaches the target reduction. The best available option is shown.")
        st.subheader(rec.text())
        a, b, c = st.columns(3)
        a.metric("Failure probability, before", pct(rec.base))
        b.metric("After the change", pct(rec.new), delta=f"-{pct(rec.reduction)}", delta_color="inverse")
        c.metric("Reduction (90% interval)", pct(rec.reduction), help=f"{pct(rec.lo)} to {pct(rec.hi)}")
        if rec.caveat:
            st.warning(rec.caveat)
        badge = "Robust: the whole interval is above zero." if rec.robust else "Not robust: the interval includes zero, treat with caution."
        (st.success if rec.robust else st.warning)(badge)
        st.markdown("**Causal path**")
        st.code(rec.explanation or "n/a")
        if rec.downstream is not None and len(rec.downstream):
            st.markdown("**Downstream effects (change in each variable, in standard deviations)**")
            st.dataframe(rec.downstream.round(3), width="stretch")
    if twin.negligible:
        st.info("Changing these produces negligible improvement: " + ", ".join(twin.negligible))
    st.markdown("**Correlation vs causal effect**")
    cr = twin.correlation_ranking()
    rows = []
    for v in twin.actionable:
        best = twin.best_by_var.get(v)
        rows.append({"variable": v, "correlation with target": float(cr.get(v, 0.0)),
                     "best causal effect on failure probability": float(best[2]) if best else 0.0})
    cmp_df = pd.DataFrame(rows).set_index("variable")
    st.dataframe(cmp_df.round(3), width="stretch")
    fig = go.Figure()
    fig.add_bar(x=cmp_df.index, y=cmp_df["correlation with target"].abs(), name="|correlation|")
    fig.add_bar(x=cmp_df.index, y=cmp_df["best causal effect on failure probability"], name="causal effect (drop in failure prob.)")
    fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

with tabs[4]:
    st.write("Set values for the variables you can change. The twin simulates the system forward and reports the effect.")
    do = {}
    cols = st.columns(2)
    for i, v in enumerate(twin.actionable):
        with cols[i % 2]:
            if v in twin.binary_cols:
                ch = st.selectbox(v, ["no change", "set to 0", "set to 1"], key=f"w_{v}")
                if ch != "no change":
                    do[v] = 0.0 if ch == "set to 0" else 1.0
            else:
                lo, hi = float(twin.lo_[v]), float(twin.hi_[v])
                mu = float(twin.mu[v])
                use = st.checkbox(f"Change {v} (current mean {mu:.3g})", key=f"c_{v}")
                if use:
                    do[v] = st.slider(f"{v} value", lo, hi, mu, key=f"s_{v}")
    if do:
        mode = st.radio("Measure", ["steady", "current"], horizontal=True,
                        format_func=lambda x: "Long-run failure rate" if x == "steady" else f"Risk over the next {cfg.horizon} steps")
        res = twin.what_if(do, mode)
        a, b, c = st.columns(3)
        a.metric("Before", pct(res["base"]))
        b.metric("After", pct(res["new"]), delta=f"{pct(res['new'] - res['base'])}", delta_color="inverse")
        c.metric("Change in failure probability (90% interval)", pct(-res["reduction"]),
                 help=f"{pct(-res['hi'])} to {pct(-res['lo'])}")
        tb, tn = res["traj_base"], res["traj_new"]
        fig = go.Figure()
        x = list(range(1, len(tb["mean"]) + 1))
        fig.add_scatter(x=x, y=tb["mean"], name="baseline", line=dict(color="#264653"))
        fig.add_scatter(x=x, y=tn["mean"], name="with change", line=dict(color="#2a9d8f"))
        fig.add_scatter(x=x + x[::-1], y=list(tn["q90"]) + list(tn["q10"][::-1]), fill="toself",
                        fillcolor="rgba(42,157,143,0.15)", line=dict(width=0), name="80% band (with change)")
        if twin.kind == "continuous":
            fig.add_hline(y=twin.thr, line_dash="dash", line_color="#e4572e")
        fig.update_layout(height=320, title=f"Projected {cfg.target} from the latest state", xaxis_title="steps ahead",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        if len(res["downstream"]):
            st.dataframe(res["downstream"].round(3), width="stretch")
    else:
        st.info("Tick a variable above to simulate a change.")

with tabs[5]:
    tr = S.get("truth")
    if tr is not None and rec is not None:
        do = {c["variable"]: c["value"] for c in rec.changes}
        b0, b1 = tr.failure_prob(), tr.failure_prob(do)
        st.write("The random system has a known true causal structure, so the recommendation can be checked against it.")
        a, b, c = st.columns(3)
        a.metric("True failure probability, before", pct(b0))
        b.metric("True, after the recommended change", pct(b1))
        c.metric("Predicted reduction vs true", f"{pct(rec.reduction)} vs {pct(b0 - b1)}")
        truth_edges = tr.true_edges()
        found = set(twin.graph_edges)
        tp = len(found & truth_edges)
        st.write(f"Edge precision {tp / max(len(found), 1):.2f}, recall {tp / max(len(truth_edges), 1):.2f} "
                 f"against the true graph (hidden confounder present).")
    else:
        st.info("Ground-truth validation is available for the random simulated system demo.")
    import os
    if os.path.exists("benchmark_results.csv"):
        b = pd.read_csv("benchmark_results.csv")
        s = b[b["solved"]]
        st.markdown(f"**Benchmark over {len(b)} random systems** (saved results)")
        st.write(f"- Edge precision {b.edge_precision.mean():.2f}, recall {b.edge_recall.mean():.2f}")
        st.write(f"- Recommended variable is a true cause: {s.causal_is_ancestor.mean():.0%}")
        st.write(f"- Intervention works (true drop at least 3 points): causal {(s.causal_true_reduction >= 0.03).mean():.0%}, "
                 f"correlation baseline {(s.corr_true_reduction >= 0.03).mean():.0%}")
        st.write(f"- Mean |predicted - true reduction|: {(s.causal_pred_reduction - s.causal_true_reduction).abs().mean():.3f}")

with tabs[6]:
    st.markdown("""
**How it works.** The data is cleaned and resampled; event logs become binary event features. Causal discovery finds time-lagged
cause-effect edges, repeated on random windows so each edge gets a stability score. A structural model is fitted per variable and
the system is simulated forward. An intervention fixes a variable (graph surgery) and the effect on failure is measured; the
recommender returns the smallest change that cuts failure probability enough, with an interval from an ensemble of models.

**Assumptions and limits.**
- Causes are assumed to act with a time lag; same-time-step effects are only modelled into the target.
- Hidden confounders can create false edges. Stability and intervals reduce, not remove, this risk.
- Interventions are limited to the range seen in the data; nothing is extrapolated.
- Recommendations are model-based estimates, not guarantees, and should be tested on the real system.
- Very small datasets, or targets with very few failures, give low-confidence results and are flagged.
""")