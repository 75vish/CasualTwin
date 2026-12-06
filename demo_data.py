import numpy as np
import pandas as pd


def cloud_service(n=3000, seed=0, messy=True):
    rng = np.random.default_rng(seed)
    traffic = np.zeros(n)
    pool = np.zeros(n)
    cpu = np.zeros(n)
    cache = np.zeros(n)
    queue = np.zeros(n)
    lat = np.zeros(n)
    deploy = (rng.random(n) < 0.012).astype(float)
    alert = (rng.random(n) < 0.02).astype(float)
    setpoint = 0.0
    for t in range(2, n):
        if t % 180 == 0:
            setpoint = rng.normal(0, 1.2)
        traffic[t] = 0.9 * traffic[t - 1] + 0.35 * np.sin(2 * np.pi * t / 360) + 0.4 * rng.standard_normal()
        pool[t] = 0.95 * pool[t - 1] + 0.05 * setpoint + 0.15 * rng.standard_normal()
        cpu[t] = 0.5 * cpu[t - 1] + 0.5 * traffic[t - 1] - 0.3 * pool[t - 2] + 0.5 * rng.standard_normal()
        cache[t] = 0.8 * cache[t - 1] - 0.4 * traffic[t - 1] + 0.5 * rng.standard_normal()
        queue[t] = 0.4 * queue[t - 1] + 0.5 * traffic[t - 1] + 0.3 * cpu[t - 1] - 0.6 * pool[t - 1] + 0.5 * rng.standard_normal()
        lat[t] = 0.4 * lat[t - 1] + 0.5 * queue[t - 1] + 0.3 * cpu[t - 1] + 5.0 * deploy[t - 1] + 0.5 * rng.standard_normal()
    thr = np.quantile(lat, 0.92)
    ts = pd.date_range("2026-11-01", periods=n, freq="min")
    m = pd.DataFrame({
        "timestamp": ts,
        "requests_per_s": 500 + 100 * traffic,
        "pool_size": 40 + 8 * pool,
        "cpu_pct": 50 + 10 * cpu,
        "cache_hit_pct": 85 + 4 * cache,
        "queue_depth": 20 + 6 * queue,
        "latency_ms": 200 + 40 * lat,
    })
    m["failure"] = (lat > thr).astype(int)
    rows = []
    for name, arr in (("deploy", deploy), ("alert", alert)):
        for i in np.where(arr > 0)[0]:
            rows.append((ts[i] + pd.Timedelta(seconds=int(rng.integers(0, 59))), name))
    ev = pd.DataFrame(rows, columns=["timestamp", "event"]).sort_values("timestamp")
    if messy:
        drop = rng.choice(np.arange(5, n - 5), 25, replace=False)
        m = m.drop(index=drop)
        m = pd.concat([m, m.iloc[100:104]]).sample(frac=1, random_state=seed)
        idx = rng.choice(m.index, 30, replace=False)
        m.loc[idx, "cpu_pct"] = np.nan
    return m.reset_index(drop=True), ev.reset_index(drop=True)


if __name__ == "__main__":
    m, e = cloud_service()
    m.to_csv("demo_metrics.csv", index=False)
    e.to_csv("demo_events.csv", index=False)
    print(f"wrote demo_metrics.csv {m.shape} and demo_events.csv {e.shape}")