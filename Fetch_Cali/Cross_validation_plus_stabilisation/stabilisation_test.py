import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from lifelines import KaplanMeierFitter, CoxPHFitter

warnings.filterwarnings("ignore")

DATA_DIR = Path(r"C:\Users\majar\OneDrive\Pulpit\school\master\1st_semester\applied_statistics\project\Uploads_data\Uploads_data")
CSV = DATA_DIR / "closed_sports_all_data.csv"
OUT = Path(__file__).parent / "stabilisation_outputs_full"; OUT.mkdir(exist_ok=True)

DELTA = 0.05
MIN_OBS = 3

import json
MAX_MARKETS = None
HOURS = list(range(24, 0, -1))
hours = np.array(HOURS)

meta = pd.read_csv(DATA_DIR / "market_sport_event.csv", dtype=str)
wanted = set(meta["market_id"])

usecols = ["id", "volumeNum"] + [f"hour_{h:02d}_{s}" for h in HOURS for s in ("outcomes", "vwap_price")]

def hour_prob(outs_json, prices_json):
    """'Yes' price (outcome_index 0) in a given hour; if missing, 1 - price of outcome 1."""
    try:
        outs, prices = json.loads(outs_json), json.loads(prices_json)
        p = {}
        for o, pr in zip(outs, prices):
            if isinstance(o, dict) and pr is not None:
                p[o.get("outcome_index")] = float(pr)
        if 0 in p and 0 <= p[0] <= 1: return p[0]
        if 1 in p and 0 <= p[1] <= 1: return 1 - p[1]
    except Exception:
        pass
    return np.nan

ids, vols, mats, total = [], [], [], 0
for chunk in pd.read_csv(CSV, usecols=usecols, dtype={"id": "string"}, chunksize=25_000, low_memory=False):
    chunk = chunk[chunk["id"].isin(wanted)]
    if chunk.empty:
        continue
    M = np.full((len(chunk), len(HOURS)), np.nan)
    for j, h in enumerate(HOURS):
        o = chunk[f"hour_{h:02d}_outcomes"].to_numpy()
        p = chunk[f"hour_{h:02d}_vwap_price"].to_numpy()
        for i in range(len(chunk)):
            if isinstance(o[i], str) and isinstance(p[i], str):
                M[i, j] = hour_prob(o[i], p[i])
    ids.append(chunk["id"].astype(str).to_numpy()); vols.append(chunk["volumeNum"].to_numpy()); mats.append(M)
    total += len(chunk)
    if MAX_MARKETS and total >= MAX_MARKETS:
        break

X = np.vstack(mats)
raw = pd.DataFrame({"id": np.concatenate(ids), "volumeNum": np.concatenate(vols)})
n, H = X.shape

obs = ~np.isnan(X)
n_obs = obs.sum(1)
first_idx = np.argmax(obs, axis=1)
last_idx = H - 1 - np.argmax(obs[:, ::-1], axis=1)
final = X[np.arange(n), last_idx]
dev = obs & (np.abs(X - final[:, None]) > DELTA)
has_dev = dev.any(1)
last_dev = H - 1 - np.argmax(dev[:, ::-1], axis=1)
after = obs & (np.arange(H)[None, :] > last_dev[:, None])
stab_idx = np.argmax(after, axis=1)

duration = hours[first_idx] - hours[stab_idx]
event = (stab_idx != last_idx).astype(int)
first_price = X[np.arange(n), first_idx]

m = pd.DataFrame({
    "market_id": raw["id"].astype(str), "volume": raw["volumeNum"], "n_obs": n_obs,
    "first_price": first_price, "has_dev": has_dev, "duration": duration, "event": event,
})
print(f"\nrows in CSV: {len(m):,}")
print(f"with at least 1 price: {(m.n_obs >= 1).sum():,}")
m = m[m.n_obs >= MIN_OBS];                       print(f"after n_obs >= {MIN_OBS}: {len(m):,}")
m = m[m.has_dev];                                print(f"after 'price moved by > DELTA at some point': {len(m):,}")
m = m[m.first_price.between(0.1, 0.9)];          print(f"after first price 0.1-0.9: {len(m):,}")
m = m[m.duration > 0];                           print(f"after duration > 0: {len(m):,}")

n_before = len(m)
m = m.merge(meta, on="market_id")
print(f"after adding sport and event: {len(m):,} (before: {n_before:,})")
if len(m) == 0:
    print("sample IDs from CSV:", list(raw['id'].astype(str).head(3)))
    print("sample IDs from meta:", list(meta['market_id'].head(3)))
    raise SystemExit("No markets left, check which step above dropped them to zero.")

# Kaplan-Meier by sport (top 5)
from lifelines.utils import median_survival_times

top = m.sport.value_counts().head(5).index
fig, ax = plt.subplots(figsize=(8, 5))
rows = []
for s in top:
    sub = m[m.sport == s]
    kmf = KaplanMeierFitter().fit(sub.duration, sub.event, label=f"{s} (n={len(sub):,})")
    kmf.plot_survival_function(ax=ax)
    ci = median_survival_times(kmf.confidence_interval_)
    rows.append({"sport": s, "n_markets": len(sub), "n_events": sub.event_id.nunique(),
                 "median_hours": kmf.median_survival_time_,
                 "ci_lower": ci.iloc[0, 0], "ci_upper": ci.iloc[0, 1]})
ax.set(xlabel="hours since first observed price", ylabel="share of markets not yet stable",
       title=f"Kaplan-Meier: time to stabilise (within {DELTA} of final price)")
plt.tight_layout(); plt.savefig(OUT / "km_by_sport.png", dpi=130); plt.close()

medians = pd.DataFrame(rows)
print("\nMedian time to stabilise (95% CI)")
print(medians.to_string(index=False))
medians.to_csv(OUT / "km_medians.csv", index=False)

# Cox model
c = m[m.sport.isin(top)].copy()
c["log_volume"] = np.log1p(c.volume.clip(lower=0))
c["dist_from_half"] = (c.first_price - 0.5).abs()
c = c.replace([np.inf, -np.inf], np.nan)
n_before = len(c)
c = c.dropna(subset=["duration", "event", "event_id", "log_volume", "dist_from_half"])
print(f"removed {n_before - len(c):,} markets with missing data (e.g. volume); {len(c):,} remain")
c = pd.get_dummies(c, columns=["sport"], dtype=float)
c = c.drop(columns=["sport_Soccer"])
sport_cols = [x for x in c.columns if x.startswith("sport_")]
cph = CoxPHFitter()
cph.fit(c[["duration", "event", "event_id", "log_volume", "dist_from_half"] + sport_cols],
        duration_col="duration", event_col="event", cluster_col="event_id")
table = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
table["CI_excludes_1"] = (table["exp(coef) lower 95%"] > 1) | (table["exp(coef) upper 95%"] < 1)
print("\nCox model (reference sport: Soccer)")
print(table.round(3).to_string())
table.to_csv(OUT / "cox_table.csv")

m.to_csv(OUT / "stabilisation_markets.csv", index=False)
print(f"saved to {OUT}")