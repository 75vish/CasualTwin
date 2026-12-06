import re
import warnings
import numpy as np
import pandas as pd
from config import Config

TIME_NAMES = {"time", "timestamp", "datetime", "date", "step", "t", "cycle", "index", "ts"}
EVENT_TYPE_NAMES = ("event", "type", "code", "name", "status", "alert", "message", "kind", "category")
TRUE_WORDS = {"true", "yes", "y", "on", "fail", "failure", "fault", "1"}
FALSE_WORDS = {"false", "no", "n", "off", "ok", "normal", "0"}


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def is_binary(s: pd.Series) -> bool:
    v = pd.Series(s).dropna().unique()
    return len(v) > 0 and set(np.asarray(v, dtype=float).tolist()) <= {0.0, 1.0}


def detect_time_col(df: pd.DataFrame):
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            return c
        if _is_text(s):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() >= 0.9:
                return c
    for c in df.columns:
        if str(c).strip().lower() in TIME_NAMES and pd.api.types.is_numeric_dtype(df[c]):
            if df[c].dropna().is_monotonic_increasing:
                return c
    return None


def _coerce_numeric(df: pd.DataFrame, skip, report, target=None):
    for c in list(df.columns):
        if c in skip:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            df[c] = s.astype(float)
        elif _is_text(s):
            low = s.astype(str).str.strip().str.lower()
            if low.isin(TRUE_WORDS | FALSE_WORDS | {"nan", "none", ""}).mean() > 0.95 and low.isin(TRUE_WORDS).any():
                df[c] = low.map(lambda v: 1.0 if v in TRUE_WORDS else (0.0 if v in FALSE_WORDS else np.nan))
                continue
            st_ = s.astype(str).str.strip()
            if st_.str.fullmatch(r"-?\d+,\d+").mean() >= 0.5:
                num = pd.to_numeric(st_.str.replace(",", ".", regex=False), errors="coerce")
            else:
                num = pd.to_numeric(st_.str.replace(",", "", regex=False), errors="coerce")
            if num.notna().mean() >= 0.9:
                df[c] = num
            elif c == target:
                raise ValueError(f"The target column '{c}' contains text. Pick the value that means failure in the sidebar, "
                                 "or convert the column to numbers or a 0/1 label.")
            else:
                report["dropped"].append((c, "non-numeric text column"))
                df = df.drop(columns=[c])
    return df


def _step_of(index):
    if isinstance(index, pd.DatetimeIndex):
        d = index.to_series().diff().dropna()
        d = d[d > pd.Timedelta(0)]
        return d.median() if len(d) else None
    d = pd.Series(index).diff().dropna()
    d = d[d > 0]
    return float(d.median()) if len(d) else None


def event_type_column(ev: pd.DataFrame, tcol):
    for c in ev.columns:
        if c == tcol or not _is_text(ev[c]):
            continue
        if any(k in c.lower() for k in EVENT_TYPE_NAMES):
            return c
    cands = [c for c in ev.columns if c != tcol and _is_text(ev[c]) and ev[c].nunique() <= 50]
    return cands[0] if cands else None


def event_feature_names(ev: pd.DataFrame, min_count=3, max_types=10):
    ev = ev.copy()
    ev.columns = [str(c).strip() for c in ev.columns]
    kc = event_type_column(ev, detect_time_col(ev))
    if kc is None:
        return ["evt_event"]
    counts = ev[kc].astype(str).str.strip().value_counts()
    counts = counts[counts >= min_count].iloc[:max_types]
    return ["evt_" + (re.sub(r"[^0-9a-zA-Z_]+", "_", n).strip("_").lower() or "event") for n in counts.index]


def looks_like_event_log(df: pd.DataFrame) -> bool:
    d = df.copy()
    d.columns = [str(c).strip() for c in d.columns]
    tcol = detect_time_col(d)
    if tcol is None:
        return False
    numeric = [c for c in d.columns if c != tcol and pd.to_numeric(d[c], errors="coerce").notna().mean() >= 0.9]
    return len(numeric) == 0 and event_type_column(d, tcol) is not None


def event_log_to_frame(ev: pd.DataFrame, n_bins=600, min_count=3, max_types=10):
    ev = ev.copy()
    ev.columns = [str(c).strip() for c in ev.columns]
    tcol = detect_time_col(ev)
    kind = event_type_column(ev, tcol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = pd.to_datetime(ev[tcol], errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    ok = t.notna() & ev[kind].notna()
    t, types = t[ok], ev.loc[ok, kind].astype(str).str.strip()
    if len(t) < 30:
        raise ValueError("The event log has fewer than 30 usable events.")
    counts = types.value_counts()
    counts = counts[counts >= min_count].iloc[:max_types]
    if len(counts) < 2:
        raise ValueError("An event log alone needs at least 2 event types that occur 3 or more times.")
    tmin, tmax = t.min(), t.max()
    step = max((tmax - tmin) / n_bins, pd.Timedelta(seconds=1))
    pos = np.clip(((t - tmin) / step).astype(int).values, 0, n_bins - 1)
    out = {"time": pd.date_range(tmin, periods=n_bins, freq=step)}
    for name in counts.index:
        col = np.zeros(n_bins)
        np.add.at(col, pos[(types == name).values], 1.0)
        out["evt_" + (re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_").lower() or "event")] = col
    return pd.DataFrame(out), step


def events_to_features(events: pd.DataFrame, index, report, min_count=3, max_types=10):
    ev = events.copy()
    ev.columns = [str(c).strip() for c in ev.columns]
    tcol = detect_time_col(ev)
    if tcol is None:
        report["warnings"].append("Event file: no time column found, events were ignored.")
        return pd.DataFrame(index=range(len(index)))
    kind_col = event_type_column(ev, tcol)
    if kind_col is None:
        ev["__type__"] = "event"
        kind_col = "__type__"
    if isinstance(index, pd.DatetimeIndex):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = pd.to_datetime(ev[tcol], errors="coerce")
        if getattr(t.dt, "tz", None) is not None and index.tz is None:
            t = t.dt.tz_localize(None)
    else:
        t = pd.to_numeric(ev[tcol], errors="coerce")
    ok = t.notna() & ev[kind_col].notna()
    ev, t = ev[ok], t[ok]
    step = _step_of(index)
    if step is None or len(index) < 2:
        report["warnings"].append("Event file: could not infer the time step, events were ignored.")
        return pd.DataFrame(index=range(len(index)))
    pos = np.searchsorted(index.values, t.values, side="right") - 1
    inside = (pos >= 0) & (pos < len(index))
    if isinstance(index, pd.DatetimeIndex):
        lag = t.values[inside] - index.values[pos[inside]]
        keep = np.zeros(len(t), bool)
        keep[np.where(inside)[0][lag < np.timedelta64(int(step.value), "ns")]] = True
    else:
        lag = t.values[inside] - index.values[pos[inside]]
        keep = np.zeros(len(t), bool)
        keep[np.where(inside)[0][lag < step]] = True
    dropped = int((~keep).sum())
    if dropped:
        report["warnings"].append(f"{dropped} events fell outside the time range of the metrics and were ignored.")
    ev, pos = ev[keep], pos[keep]
    types = ev[kind_col].astype(str).str.strip()
    counts = types.value_counts()
    counts = counts[counts >= min_count]
    if len(counts) > max_types:
        report["warnings"].append(f"{len(counts)} event types found, kept the {max_types} most frequent.")
        counts = counts.iloc[:max_types]
    out = {}
    for name in counts.index:
        col = np.zeros(len(index))
        col[pos[(types == name).values]] = 1.0
        safe = re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_").lower() or "event"
        out["evt_" + safe] = col
    if not out:
        report["warnings"].append(f"No event type occurs at least {min_count} times, events were ignored.")
    return pd.DataFrame(out)


def clean(df: pd.DataFrame, cfg: Config, events: pd.DataFrame = None, max_cols=30, max_rows=20000):
    report = {"warnings": [], "dropped": [], "events": [], "time_col": None, "step": None,
              "rows_in": len(df), "resampled": False}
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if all(re.fullmatch(r"-?\d+(\.\d+)?", c) for c in df.columns):
        raise ValueError("This file has no header row (the column names are numbers). Add a header line with column names.")
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if cfg.target not in df.columns:
        raise ValueError(f"Target column '{cfg.target}' not found in the data.")
    tcol = cfg.time_col if cfg.time_col in df.columns else detect_time_col(df)
    report["time_col"] = tcol
    df = _coerce_numeric(df, skip={tcol} if tcol else set(), report=report, target=cfg.target)
    if tcol is not None:
        raw = df[tcol]
        if pd.api.types.is_numeric_dtype(raw):
            df = df.sort_values(tcol)
            dup = df[tcol].duplicated().sum()
            if dup:
                report["warnings"].append(f"{dup} duplicate time stamps were averaged.")
            df = df.groupby(tcol, sort=True).mean(numeric_only=True)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = pd.to_datetime(raw, errors="coerce")
            if getattr(t.dt, "tz", None) is not None:
                t = t.dt.tz_localize(None)
            bad = int(t.isna().sum())
            if bad:
                report["warnings"].append(f"{bad} rows with unreadable time stamps were dropped.")
            df = df.assign(**{tcol: t}).dropna(subset=[tcol]).sort_values(tcol)
            dup = int(df[tcol].duplicated().sum())
            if dup:
                report["warnings"].append(f"{dup} duplicate time stamps were averaged.")
            df = df.set_index(tcol)
    else:
        report["warnings"].append("No time column found, rows are assumed to be in time order with a constant step.")
    if tcol is not None:
        binary_cols = [c for c in df.columns if is_binary(df[c])]
        agg = {c: ("max" if c in binary_cols else "mean") for c in df.columns}
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.groupby(level=0).agg(agg)
            step = _step_of(df.index)
            if step is not None:
                irregular = (df.index.to_series().diff().dropna() != step).mean()
                if irregular > 0.02:
                    df = df.resample(step).agg(agg)
                    report["resampled"] = True
                    report["warnings"].append(f"Irregular sampling detected, resampled to a regular grid of {step}.")
            report["step"] = str(step)
        else:
            step = _step_of(df.index)
            if step:
                full = np.arange(df.index.min(), df.index.max() + step / 2, step)
                if len(full) > len(df) * 1.02:
                    df = df.reindex(full)
                    report["resampled"] = True
                    report["warnings"].append("Gaps in the numeric time axis were filled onto a regular grid.")
            report["step"] = str(step)
    if report["step"] is not None or tcol is not None:
        times = df.index.to_series().reset_index(drop=True)
    else:
        times = pd.Series(np.arange(len(df)))
    df = df.reset_index(drop=True)
    exo_user = set(cfg.exogenous_list())
    if events is not None and len(events):
        idx = pd.Index(times.values) if not pd.api.types.is_datetime64_any_dtype(times) else pd.DatetimeIndex(times.values)
        if tcol is None:
            report["warnings"].append("Events need a time column in the metrics file, events were ignored.")
        else:
            ef = events_to_features(events, idx, report)
            for c in ef.columns:
                df[c] = ef[c].values
            report["events"] = list(ef.columns)
    if len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)
        times = times.tail(max_rows).reset_index(drop=True)
        report["warnings"].append(f"Series was very long, only the most recent {max_rows} rows are used.")
    miss = df.isna().mean()
    for c in list(df.columns):
        if c != cfg.target and miss[c] > 0.4:
            report["dropped"].append((c, f"{miss[c]:.0%} missing values"))
            df = df.drop(columns=[c])
    if df[cfg.target].isna().mean() > 0.4:
        raise ValueError("The target column has more than 40% missing values.")
    for c in df.columns:
        if is_binary(df[c]) and c != cfg.target:
            df[c] = df[c].fillna(0.0)
    df = df.interpolate(limit=5, limit_direction="both")
    ok = df.notna().all(axis=1)
    if (~ok).any():
        report["warnings"].append(f"{int((~ok).sum())} rows with remaining gaps were dropped.")
    df, times = df[ok].reset_index(drop=True), times[ok].reset_index(drop=True)
    if len(df) < 120:
        raise ValueError(f"Only {len(df)} usable rows after cleaning, at least 120 are needed.")
    if len(df) < 400:
        report["warnings"].append(f"Only {len(df)} rows, results will be low-confidence.")
    if df[cfg.target].std() < 1e-12:
        raise ValueError("The target column is constant, there is nothing to explain.")
    keep_always = {cfg.target} | set(cfg.actionable or []) | exo_user
    for c in list(df.columns):
        if c not in keep_always and df[c].std() < 1e-12:
            report["dropped"].append((c, "constant column"))
            df = df.drop(columns=[c])
    for c in list(df.columns):
        if c in keep_always or is_binary(df[c]):
            continue
        lo, hi = df[c].quantile(0.001), df[c].quantile(0.999)
        df[c] = df[c].clip(lo, hi)
    cols = [c for c in df.columns if c != cfg.target]
    if len(cols) > 1:
        corr = df[cols].corr().abs().fillna(0).values
        drop = set()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if corr[i, j] > 0.995 and cols[i] not in drop and cols[j] not in drop:
                    victim = cols[j] if cols[j] not in keep_always else cols[i]
                    if victim in keep_always:
                        continue
                    drop.add(victim)
                    report["dropped"].append((victim, f"near-duplicate of {cols[i] if victim == cols[j] else cols[j]}"))
        df = df.drop(columns=list(drop))
    if df.shape[1] > max_cols:
        cols = [c for c in df.columns if c not in keep_always]
        rank = df[cols].corrwith(df[cfg.target]).abs().fillna(0).sort_values(ascending=False)
        keep = list(rank.index[: max_cols - len(keep_always & set(df.columns))])
        for c in cols:
            if c not in keep:
                report["dropped"].append((c, "low relevance (column limit)"))
        df = df[[c for c in df.columns if c in keep or c in keep_always]]
        report["warnings"].append(f"More than {max_cols} columns, kept the most target-relevant ones.")
    for c in df.columns:
        if c != cfg.target and not is_binary(df[c]) and df[c].nunique() > 0.9 * len(df) and \
                (df[c].diff().dropna() >= 0).all():
            report["warnings"].append(f"Column '{c}' only ever increases (an index or counter?). "
                                      "Such columns can create spurious links, consider ignoring it.")
    report["rows_out"] = len(df)
    report["time"] = times
    return df.astype(float), report


def load_csv(path: str, cfg: Config, events_path: str = None):
    sep = None
    df = pd.read_csv(path, sep=sep, engine="python")
    ev = pd.read_csv(events_path, sep=None, engine="python") if events_path else None
    return clean(df, cfg, ev)