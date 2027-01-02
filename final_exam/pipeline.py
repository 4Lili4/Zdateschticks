#!/usr/bin/env python3
"""Unified, self-contained analysis pipeline for Polymarket sports calibration.

Usage (run from elias_antigravity/):
    python pipeline.py cache      # Build .cache/hours.pkl from local master CSV
    python pipeline.py audit      # Audit trading windows (optional --parquet-dir)
    python pipeline.py analyze    # Generate all tables (results/) & figures (paper/figures/)
    python pipeline.py cox        # Fit delayed-entry Cox PH stabilisation models & plot
    python pipeline.py notebook   # Execute analysis.ipynb and embed outputs
    python pipeline.py all        # Run cache (if missing), audit, analyze, cox, and notebook
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "Data" / "all_closed_sports"
DEFAULT_HF = ROOT.parent / "Data" / "hf_categories" / "daily_v1"
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"

# 195 exact first hyphen-delimited event slug tokens (no title/substring heuristics).
SPORT_CODES = {
    "American football": "cfb nfl",
    "Baseball": "mlb alds kbo nlds npb cpbl",
    "Basketball": (
        "nba cbb wnba cwbb bkligend bkbbl bkfr1 bkarg bkbsl bkbsn bkfibaqeu "
        "bkfibaqas bkisrsl bknbl bkaba bkseriea ncaab bklkl bkplk bkfibaqam "
        "bkfibaqaf bkkbl bkcba bknznbl"
    ),
    "Combat sports": "ufc powerslap",
    "Esports": (
        "cs2 lol dota2 val hok mlbb r6siege lec codmw sc2 rl ow blasttv iem "
        "pgl esl vct lck lpl"
    ),
    "Hockey": "nhl ahl khl shl dehl cehl snhl mwoh wwoh iihf",
    "Soccer": (
        "fifwc mls epl lal ucl col sea arg elc uel fif bra unl mex bun fl1 es2 "
        "chi kor clf ere spl bra2 por nor tur swe bl2 itsb jap sud fr2 lib enl "
        "col1 argpn rus ja2 nwsl den el1 j2100 efl rou1 el2 scop egy1 uwcl "
        "ukr1 per1 mar1 efa conl j1100 ned2 uslc chi1 swe2 fin1 cze1 bol1 gtm "
        "brco ecu1 kor2 pol aus bel1 ptc tur2 bul nor2 auc sui hr1 uzb1 col2 "
        "fpd dfb uru1 isl1 chi2 itc ven1 aut u20wwc saf1 kaz1 irl1 chl2 svk1 "
        "srb isr bra3 hun atc acle gre1 lva1 est1 uef wsl grc ltu1 idn1 usl1 "
        "bel2 wwcquefa uae1 aze1 slo qat1 nirl1 cdr caf tha1 sclc asean uefa "
        "canpl argcopa acn fifa fro1 idn2 aze2 scoc geo1 concacaf cafcl usoc tpe1"
    ),
}
CODE_TO_SPORT = {c: s for s, codes in SPORT_CODES.items() for c in codes.split()}
assert len(CODE_TO_SPORT) == 195

PREFIX_GAME = {
    "cs2": "Counter-Strike 2",
    "lol": "League of Legends", "lec": "League of Legends",
    "lck": "League of Legends", "lpl": "League of Legends",
    "dota2": "Dota 2",
    "val": "Valorant", "vct": "Valorant",
    "hok": "Honor of Kings",
    "mlbb": "Mobile Legends: Bang Bang",
    "r6siege": "Rainbow Six Siege",
    "codmw": "Call of Duty (series)",
    "sc2": "StarCraft II",
    "rl": "Rocket League",
    "ow": "Overwatch (series)",
}

HORIZONS = [12, 6, 3, 1, 0]
HORIZON_LABELS = ["12 h", "6 h", "3 h", "1 h", "Start"]


# ---------------------------------------------------------------------------
# 1. Data cache builder
# ---------------------------------------------------------------------------

def _as_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def token_outcome_index(token, token_ids: list, outcomes: list) -> int | None:
    """Match a trade record to market outcome 0 or 1 via token ID (never trade outcome_index)."""
    if not isinstance(token, dict):
        return None
    asset = token.get("asset")
    if asset is not None and len(token_ids) == 2:
        matches = [i for i, v in enumerate(token_ids) if str(v) == str(asset)]
        return matches[0] if len(matches) == 1 else None
    name = token.get("outcome")
    if name is None or len(outcomes) != 2:
        return None
    matches = [i for i, v in enumerate(outcomes) if str(v).strip().casefold() == str(name).strip().casefold()]
    return matches[0] if len(matches) == 1 else None


def _symmetric_quote(row) -> tuple[float, float, float]:
    tokens, prices, amounts, shares, names, ids = row
    tokens, prices, amounts, shares = map(_as_list, (tokens, prices, amounts, shares))
    weight = total = volume = 0.0
    sides: dict[int, float] = {}
    for tok, p, n, q in zip(tokens, prices, amounts, shares):
        if not isinstance(tok, dict) or p is None or q is None:
            continue
        side = token_outcome_index(tok, ids, names)
        price, size = float(p), float(q)
        if side not in (0, 1) or not (0.0 <= price <= 1.0) or not (size > 0.0):
            continue
        oriented = price if side == 0 else 1.0 - price
        sides.setdefault(side, oriented)
        total += size * oriented
        weight += size
        volume += float(n) if n is not None else 0.0
    prob = total / weight if weight > 0 else np.nan
    return prob, volume, sides.get(0, sides.get(1, np.nan))


def build_cache(data_dir: Path = DEFAULT_DATA) -> Path:
    """Build .cache/hours.pkl in one streaming pass over closed_sports_all_data.csv."""
    CACHE.mkdir(parents=True, exist_ok=True)
    events = {}
    with (data_dir / "events.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            head, sep, _ = (e.get("slug") or "").lower().partition("-")
            events[str(e["id"])] = (head if sep else "", e.get("startTime"))
    links = {}
    with (data_dir / "market_events.jsonl").open() as f:
        for line in f:
            m = json.loads(line)
            if m.get("event_ids"):
                links.setdefault(str(m["id"]), str(m["event_ids"][0]))

    meta = pd.DataFrame.from_dict(events, orient="index", columns=["code", "start"])
    meta["sport"] = meta["code"].map(CODE_TO_SPORT)
    meta["start"] = pd.to_datetime(meta["start"], format="ISO8601", utc=True, errors="coerce")
    link_s = pd.Series(links)

    fields = ["outcomes", "vwap_price", "trade_side_notional_usdc", "share_size"]
    cols = ["id", "outcomes", "outcomePrices", "clobTokenIds", "endDate", "closedTime", "volumeNum", "has_hourly_activity"]
    cols += [f"hour_{h:02d}_{f}" for h in range(1, 25) for f in fields]

    parts, rejected = [], []
    for i, chunk in enumerate(pd.read_csv(data_dir / "closed_sports_all_data.csv", usecols=cols, dtype=str, chunksize=60_000)):
        dual = chunk["outcomePrices"].str.replace(" ", "", regex=False).eq('["1","1"]')
        rejected.extend(chunk.loc[dual, "id"].tolist())
        chunk = chunk[chunk["has_hourly_activity"] == "true"].copy()
        if chunk.empty:
            continue
        chunk["event"] = chunk["id"].map(link_s)
        chunk = chunk.join(meta, on="event")
        chunk["closed"] = pd.to_datetime(chunk["closedTime"], format="mixed", utc=True, errors="coerce")
        chunk["end"] = pd.to_datetime(chunk["endDate"], format="ISO8601", utc=True, errors="coerce")
        chunk["volumeNum"] = pd.to_numeric(chunk["volumeNum"], errors="coerce")
        y = chunk["outcomePrices"].map(_as_list)
        v0 = pd.to_numeric(y.str[0], errors="coerce")
        v1 = pd.to_numeric(y.str[1], errors="coerce")
        valid_settlement = (v0.between(0, 0.02) & v1.between(0.98, 1)) | (v1.between(0, 0.02) & v0.between(0.98, 1))
        chunk["actual"] = v0.ge(0.98).astype(int)
        chunk["names"] = chunk["outcomes"].map(_as_list)
        chunk["ids"] = chunk["clobTokenIds"].map(_as_list)
        chunk = chunk[valid_settlement & chunk["names"].str.len().eq(2) & y.str.len().eq(2)]
        if chunk.empty:
            continue
        hourly = {}
        for h in range(1, 25):
            co = [f"hour_{h:02d}_{f}" for f in fields]
            block = chunk[co + ["names", "ids"]].dropna(subset=co[:2])
            if not block.empty:
                hourly[h] = pd.DataFrame(
                    map(_symmetric_quote, block.itertuples(index=False, name=None)),
                    index=block.index,
                    columns=["probability", "activity", "first_price"],
                )
        if hourly:
            z = pd.concat(hourly, names=["hour", "row"]).dropna(subset=["probability"]).reset_index(level=0)
            z = z.join(chunk[["id", "event", "sport", "code", "start", "end", "closed", "actual", "volumeNum"]])
            parts.append(z.rename(columns={"id": "market_id"}))
        print(f"chunk {i + 1}: {sum(map(len, parts)):,} market-hours", flush=True)

    df = pd.concat(parts, ignore_index=True)
    df["interval_end"] = df["end"] - pd.to_timedelta(df["hour"] - 1, unit="h")
    df["lead"] = (df["start"] - df["interval_end"]).dt.round("s")
    df["probability"] = df["probability"].clip(0.0, 1.0)
    df["probability_bin"] = np.minimum((df["probability"] * 10).astype(int), 9)
    assert not df.duplicated(["market_id", "hour"]).any()
    out = CACHE / "hours.pkl"
    tmp = CACHE / "hours.tmp"
    df.to_pickle(tmp)
    tmp.replace(out)
    print(f"Dual wins excluded in catalogue: {len(rejected)} {rejected}")
    print(f"Saved {len(df):,} market-hours to {out}")
    return out


def load_hours(data_dir: Path = DEFAULT_DATA) -> pd.DataFrame:
    path = CACHE / "hours.pkl"
    if not path.exists():
        build_cache(data_dir)
    df = pd.read_pickle(path)
    if "first_price" not in df.columns:
        raise ValueError("Stale cache detected; rerun `python pipeline.py cache`.")
    return df


# ---------------------------------------------------------------------------
# 2. Stabilisation & trading-window audit
# ---------------------------------------------------------------------------

def stability_histories(hours: pd.DataFrame, delta: float = 0.05) -> pd.DataFrame:
    """Retrospective ±delta stabilisation rule on observed prices only (no interpolation)."""
    d = hours.dropna(subset=["lead"]).sort_values(["market_id", "hour"], ascending=[True, False]).copy()
    d["time"] = -d["lead"].dt.total_seconds() / 3600.0
    g = d.groupby("market_id", sort=False)
    m = g.agg(
        first=("time", "first"),
        last=("time", "last"),
        initial=("probability", "first"),
        final=("probability", "last"),
        n=("time", "size"),
        sport=("sport", "first"),
        event=("event", "first"),
    )
    outside = (d["probability"] - g["probability"].transform("last")).abs() > delta + 1e-12
    last_out = d["time"].where(outside).groupby(d["market_id"]).transform("max")
    m["stop"] = d["time"].where(d["time"] > last_out).groupby(d["market_id"]).min()
    m = m[(m["n"] >= 3) & m["initial"].between(0.1, 0.9) & (m["stop"] > m["first"])].copy()
    m["confirmed"] = m["stop"] < m["last"]
    return m


def aligned_histories(hours: pd.DataFrame, right: int = 0) -> pd.DataFrame:
    """Restrict to common integer slots [-12, right], requiring closure > start + right and last == right."""
    slot = -np.floor(hours["lead"].dt.total_seconds() / 3600.0)
    keep = slot.between(-12, right) & (hours["closed"] > hours["start"] + pd.Timedelta(hours=right))
    if right:
        keep &= hours["sport"].eq("Esports") & ((hours["end"] - hours["start"]).dt.round("s") == pd.Timedelta(hours=6))
    d = hours.loc[keep].copy()
    d["lead"] = pd.to_timedelta(-slot.loc[keep], unit="h")
    m = stability_histories(d)
    return m[m["last"] == right]


def delayed_entry_km(m: pd.DataFrame, right: int = 0, draws: int = 2000, seed: int = 136) -> pd.DataFrame:
    left = -12
    t = np.arange(left, right + 1)
    enter = np.searchsorted(t, m["first"], side="right")
    leave = np.searchsorted(t, m["stop"], side="right")
    confirmed = m["confirmed"].to_numpy() & (m["stop"].to_numpy() > left) & (m["stop"].to_numpy() <= right)
    event, ids = pd.factorize(m["event"])

    def curve(w):
        cnt = lambda k, v: np.bincount(k, weights=v, minlength=len(t) + 1)[:-1]
        r = np.cumsum(cnt(enter, w) - cnt(leave, w))
        h = cnt(leave[confirmed] - 1, w[confirmed])
        if np.any(r[1:] <= 0):
            return None
        return r, h, np.r_[0.0, 1.0 - np.cumprod(1.0 - h[1:] / r[1:])]

    r, h, f = curve(np.ones(len(m)))
    r[0] = ((m["first"] <= left) & (m["stop"] > left)).sum()
    assert np.all(r > 0) and np.all(h <= r)
    out = pd.DataFrame({"time": t, "risk": r, "hits": h, "stable": f})
    if draws:
        rng = np.random.default_rng(seed)
        sims = []
        for _ in range(draws):
            w = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
            res = curve(w[event])
            if res is not None:
                sims.append(res[-1])
        out["low"], out["high"] = np.quantile(sims, [0.025, 0.975], axis=0)
        out["valid_draws"] = len(sims)
    return out


def run_cox(data_dir: Path = DEFAULT_DATA) -> pd.DataFrame:
    """Fit delayed-entry event-clustered Cox PH stabilisation models via R survival."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "print").mkdir(parents=True, exist_ok=True)

    hours = load_hours(data_dir)
    h = hours[hours["sport"].notna() & hours["lead"].notna()].copy()
    h["time"] = -np.floor(h["lead"].dt.total_seconds() / 3600.0)
    h = h[h["time"].between(-12, 0) & (h["closed"] > h["start"])]
    m = aligned_histories(h, right=0)
    start_row = h.sort_values("time").drop_duplicates("market_id").set_index("market_id")
    m = m.join(start_row[["volumeNum", "activity", "time"]])
    assert (m["time"] == m["first"]).all()
    m["distance"] = (m["initial"] - 0.5).abs() / 0.1
    m["lifetime"] = np.log10(1.0 + m["volumeNum"].clip(lower=0))
    m["entry"] = np.log10(1.0 + m["activity"].clip(lower=0))

    cox_in = CACHE / "cox_input.csv"
    m.reset_index().to_csv(cox_in, index=False)

    r_code = f"""
library(survival)
d <- read.csv('{cox_in.as_posix()}', colClasses=c(event='character'))
d$sport <- relevel(factor(d$sport), ref='Soccer')
d$hit <- as.integer(as.logical(d$confirmed))
stopifnot(all(d$first < d$stop), all(d$hit %in% 0:1))
d$begin <- d$first + 12
d$end <- d$stop + 12
dat <- subset(d, is.finite(lifetime))

fit <- function(x, v='entry') {{
  f <- as.formula(paste('Surv(begin, end, hit) ~ sport + distance +', v))
  coxph(f, data=x, cluster=event, ties='efron', x=TRUE, y=TRUE, model=TRUE)
}}
tab <- function(mod, x, label) {{
  b <- coef(mod)
  se <- sqrt(diag(vcov(mod)))
  data.frame(
    model=label, term=names(b),
    hr=exp(b), lo=exp(b - 1.96*se), hi=exp(b + 1.96*se),
    n=mod$n, events=length(unique(x$event)),
    hits=mod$nevent, row.names=NULL
  )
}}

mod_all_entry <- fit(d, 'entry')
mod_life <- fit(dat, 'lifetime')
mod_entry_sub <- fit(dat, 'entry')

ph_entry <- as.data.frame(cox.zph(mod_all_entry, transform='identity')$table)
ph_entry$term <- rownames(ph_entry); ph_entry$model <- 'all_entry'
ph_life <- as.data.frame(cox.zph(mod_life, transform='identity')$table)
ph_life$term <- rownames(ph_life); ph_life$model <- 'lifetime'
write.csv(rbind(ph_entry, ph_life), '{(RESULTS / "cox_ph_check.csv").as_posix()}', row.names=FALSE)

res <- rbind(
  tab(mod_all_entry, d, 'all_entry'),
  tab(mod_life, dat, 'lifetime'),
  tab(mod_entry_sub, dat, 'entry_sub')
)
for (i in 0:2) {{
  a <- 4*i; b <- a + 4
  w <- subset(d, begin < b & end > a)
  w$hit <- w$hit * (w$end <= b)
  w$begin <- pmax(w$begin, a)
  w$end <- pmin(w$end, b)
  res <- rbind(res, tab(fit(w, 'entry'), w, paste0('period', i, '_entry')))
}}
full_all <- subset(d, n == 13)
full_life <- subset(dat, n == 13)
res <- rbind(res, tab(fit(full_all, 'entry'), full_all, 'dense_entry'))
res <- rbind(res, tab(fit(full_life, 'lifetime'), full_life, 'dense_lifetime'))
write.csv(res, '{(RESULTS / "cox_estimates.csv").as_posix()}', row.names=FALSE)

sp <- survSplit(Surv(begin, end, hit) ~ ., data=d, cut=c(4, 8), episode='period')
sp$period <- factor(sp$period)
vary <- coxph(Surv(begin, end, hit) ~ (sport + distance + entry)*period, data=sp, cluster=event, ties='efron')
idx <- grep('^sport.*:period', names(coef(vary)))
chi <- drop(t(coef(vary)[idx]) %*% solve(vcov(vary)[idx, idx], coef(vary)[idx]))
write.csv(data.frame(model='all_entry', wald=chi, df=length(idx), p=pchisq(chi, length(idx), lower.tail=FALSE)),
          '{(RESULTS / "cox_time_test.csv").as_posix()}', row.names=FALSE)
"""
    subprocess.run(["Rscript", "--vanilla", "-e", r_code], check=True)

    est = pd.read_csv(RESULTS / "cox_estimates.csv")
    _plot_cox_figure(est)
    plot_cutoff_schematic()
    print(f"Cox PH models complete: {len(m):,} aligned markets; saved CSVs and cox.pdf")
    return est


def _plot_cox_figure(est: pd.DataFrame) -> None:
    """Two-panel print-ready grayscale forest plot of Cox PH hazard ratios."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "0.25",
        "axes.linewidth": 0.7,
    })

    all_e = est[est["model"] == "all_entry"].set_index("term")
    den_e = est[est["model"] == "dense_entry"].set_index("term")
    all_l = est[est["model"] == "lifetime"].set_index("term")
    den_l = est[est["model"] == "dense_lifetime"].set_index("term")

    sports = [
        ("sportBaseball", "Baseball"),
        ("sportHockey", "Hockey"),
        ("sportAmerican football", "American football"),
        ("sportBasketball", "Basketball"),
        ("sportEsports", "Esports"),
        ("sportCombat sports", "Combat sports"),
    ]
    covs = [
        ("lifetime", "Lifetime volume\n($10\\times$)", all_l, den_l),
        ("entry", "Entry-hour activity\n($10\\times$)", all_e, den_e),
        ("distance", "Opening $|p - 0.5|$\n(+10 pp)", all_e, den_e),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.17, right=0.985, top=0.80, bottom=0.19, wspace=0.40)

    dy = 0.16
    y1 = np.arange(len(sports))[::-1]
    for yi, (term, _) in zip(y1, sports):
        r0 = all_e.loc[term]
        r1 = den_e.loc[term]
        ax1.errorbar(r0["hr"], yi + dy, xerr=[[r0["hr"] - r0["lo"]], [r0["hi"] - r0["hr"]]],
                     fmt="o", ms=5.0, color="0.12", lw=1.25, capsize=2.5, zorder=3)
        ax1.errorbar(r1["hr"], yi - dy, xerr=[[r1["hr"] - r1["lo"]], [r1["hi"] - r1["hr"]]],
                     fmt="s", ms=4.8, mfc="white", mec="0.35", ecolor="0.35", lw=1.1, capsize=2.5, zorder=2)

    ax1.axvline(1.0, ls="--", color="0.45", lw=0.9, zorder=1)
    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0, 2.5])
    ax1.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(0.45, 2.62)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl for _, lbl in sports], fontsize=9.5)
    ax1.set_xlabel("Adjusted hazard ratio (log scale)", fontsize=9.5)
    ax1.set_title("Sport relative to soccer", fontsize=10.2, pad=7)
    ax1.grid(axis="x", alpha=0.22)
    ax1.spines[["top", "right"]].set_visible(False)

    y2 = np.arange(len(covs))[::-1]
    for yi, (term, _, df_all, df_den) in zip(y2, covs):
        r0 = df_all.loc[term]
        r1 = df_den.loc[term]
        ax2.errorbar(r0["hr"], yi + dy, xerr=[[r0["hr"] - r0["lo"]], [r0["hi"] - r0["hr"]]],
                     fmt="o", ms=5.0, color="0.12", lw=1.25, capsize=2.5, zorder=3)
        ax2.errorbar(r1["hr"], yi - dy, xerr=[[r1["hr"] - r1["lo"]], [r1["hi"] - r1["hr"]]],
                     fmt="s", ms=4.8, mfc="white", mec="0.35", ecolor="0.35", lw=1.1, capsize=2.5, zorder=2)

    ax2.axvline(1.0, ls="--", color="0.45", lw=0.9, zorder=1)
    ax2.set_xlim(0.80, 1.33)
    ax2.set_xticks([0.85, 1.0, 1.15, 1.30])
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl, _, _ in covs], fontsize=9.2)
    ax2.set_ylim(-0.55, len(covs) - 0.45)
    ax2.set_xlabel("Adjusted hazard ratio", fontsize=9.5)
    ax2.set_title("Trading activity and opening distance", fontsize=10.2, pad=7)
    ax2.grid(axis="x", alpha=0.22)
    ax2.spines[["top", "right"]].set_visible(False)

    n_all = int(all_e["n"].iloc[0])
    n_den = int(den_e["n"].iloc[0])
    handles = [
        Line2D([], [], marker="o", color="0.12", ls="none", ms=5.2, label=f"All aligned markets (N = {n_all:,})"),
        Line2D([], [], marker="s", mfc="white", mec="0.35", color="0.35", ls="none", ms=5.0, label=f"All 13 hourly slots observed (N = {n_den:,})"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.99), ncol=2, frameon=False, fontsize=9.3)

    for out_path in (FIGURES / "cox.pdf", FIGURES / "print" / "cox.pdf"):
        fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cutoff_schematic() -> None:
    """Compact one-column schematic contrasting soccer vs. esports API endDate windows."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "print").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "0.25",
        "axes.linewidth": 0.7,
    })

    fig, ax = plt.subplots(figsize=(4.9, 2.25))
    fig.subplots_adjust(left=0.19, right=0.98, top=0.88, bottom=0.22)

    # Shaded aligned pre-match comparison zone
    ax.axvspan(-12, 0, color="0.93", zorder=0)
    ax.axvline(0, ls="--", color="0.18", lw=1.0, zorder=4)

    bar_h = 0.34
    # Track 1 (top): Soccer
    y_soc = 1.05
    ax.barh(y_soc, 12.0, left=-12.0, height=bar_h, color="0.22", edgecolor="0.12", lw=0.7, zorder=2)
    ax.barh(y_soc, 4.15, left=0.0, height=bar_h, facecolor="white", edgecolor="0.45", ls="--", lw=0.8, hatch="///", zorder=2)
    ax.plot(0.0, y_soc, "o", ms=5.0, mfc="white", mec="0.1", mew=1.2, zorder=5)
    ax.text(-6.0, y_soc, "Pre-match captured", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=3)
    ax.text(2.15, y_soc + 0.24, "In-play omitted", ha="center", va="bottom", color="0.32", fontsize=7.6)
    ax.text(0.22, y_soc - 0.24, "endDate (0 h)", ha="left", va="top", color="0.25", fontsize=7.4)
    ax.text(4.35, y_soc, "closed\n(+4.2 h)", ha="left", va="center", color="0.35", fontsize=7.2, linespacing=1.0)

    # Track 2 (bottom): Esports
    y_esp = -0.05
    ax.barh(y_esp, 12.0, left=-12.0, height=bar_h, color="0.22", edgecolor="0.12", lw=0.7, zorder=2)
    ax.barh(y_esp, 6.0, left=0.0, height=bar_h, color="0.68", edgecolor="0.22", lw=0.7, zorder=2)
    ax.plot([4.0, 6.0], [y_esp, y_esp], "s", ms=4.5, mfc="white", mec="0.1", mew=1.1, zorder=5)
    ax.text(-6.0, y_esp, "Pre-match captured", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=3)
    ax.text(3.0, y_esp + 0.24, "In-play captured", ha="center", va="bottom", color="0.15", fontsize=7.6, fontweight="bold")
    ax.text(4.75, y_esp - 0.25, "endDate (+4 / +6 h)", ha="center", va="top", color="0.25", fontsize=7.4)

    # Top labels for zones
    ax.annotate("", xy=(0, 1.62), xytext=(-12, 1.62),
                arrowprops=dict(arrowstyle="<->", color="0.2", lw=0.85))
    ax.text(-6.0, 1.69, "Aligned pre-match window [\u221212, 0]", ha="center", va="bottom", fontsize=8.0, color="0.15")
    ax.text(0.18, 1.58, "Start (0 h)", ha="left", va="bottom", fontsize=7.8, color="0.15")

    ax.set_yticks([y_esp, y_soc])
    ax.set_yticklabels(["Esports\n(98.1% post)", "Soccer\n(97.1% at 0)"], fontsize=8.4)
    ax.set_xlim(-12.5, 7.2)
    ax.set_ylim(-0.62, 1.94)
    ax.set_xticks([-12, -8, -4, 0, 4, 6])
    ax.set_xticklabels(["\u221212", "\u22128", "\u22124", "0", "+4", "+6"], fontsize=8.2)
    ax.set_xlabel("Hours relative to recorded match start", fontsize=8.8)
    ax.spines[["top", "right"]].set_visible(False)

    for out_path in (FIGURES / "cutoff_schematic.pdf", FIGURES / "print" / "cutoff_schematic.pdf"):
        fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_timing_clean() -> None:
    """Clean 7-sport pre-match KM stabilisation plot with legend in panel 8 (no confusing +4h panel)."""
    stab = pd.read_csv(RESULTS / "stability.csv")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "0.25",
        "axes.linewidth": 0.7,
    })
    sports = ["Soccer", "Esports", "Basketball", "Baseball", "Hockey", "American football", "Combat sports"]
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 4.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.14, wspace=0.16, hspace=0.38)
    for ax, sp in zip(axes.flat[:7], sports):
        sub = stab[stab["sport"] == sp].sort_values("time")
        n_m = int(sub["markets"].iloc[0])
        ax.step(sub["time"], sub["stable"] * 100, where="post", color="0.12", lw=1.35, zorder=3)
        ax.fill_between(sub["time"], sub["low"] * 100, sub["high"] * 100, step="post", color="0.72", alpha=0.55, zorder=2)
        ax.axvline(0, ls="--", color="0.35", lw=0.9, zorder=1)
        ax.set_title(f"{sp} ({n_m:,})", fontsize=9.5, pad=4)
        ax.set_xlim(-12.4, 0.4)
        ax.set_ylim(-3, 105)
        ax.set_xticks([-12, -8, -4, 0])
        ax.set_xticklabels(["\u221212", "\u22128", "\u22124", "0"], fontsize=8.5)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.tick_params(axis="y", labelsize=8.3)
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

    key = axes.flat[7]
    key.axis("off")
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], color="0.12", lw=1.5, label="Kaplan\u2013Meier share stabilised"),
        Patch(facecolor="0.72", alpha=0.55, label="95% event-bootstrap band"),
        Line2D([], [], color="0.35", ls="--", lw=1.0, label="Recorded match start (0 h)"),
    ]
    key.legend(handles=handles, loc="center left", frameon=False, fontsize=8.6, handlelength=1.8, labelspacing=1.0)
    fig.supxlabel("Hours before recorded match start", fontsize=9.8, y=0.025)
    fig.supylabel("Estimated share stabilised", fontsize=9.8, x=0.012)
    for out_path in (FIGURES / "timing_prematch.pdf", FIGURES / "print" / "timing_prematch.pdf"):
        fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_real_world_factors() -> pd.DataFrame:
    """Evaluate real-world sport factors (team size, medium, league tier, schedule) at h=1h."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "print").mkdir(parents=True, exist_ok=True)

    act = pd.read_pickle(CACHE / "activity.pkl")
    a1 = act[act["h"] == 1].copy()

    def _eval(df: pd.DataFrame) -> dict:
        p = df["p"].to_numpy()
        y = df["actual"].to_numpy(float)
        x = logit(np.clip(p, 0.001, 0.999))
        brier = float(np.mean((p - y) ** 2))
        imp = float(np.mean(p * (1.0 - p)))
        bins = np.minimum((10 * p).astype(int), 9)
        g = sum(float((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean()))
                for b in range(10) if (bins == b).any())
        X = np.column_stack([np.ones(len(x)), x])
        fit = minimize(
            lambda th: np.mean(np.logaddexp(0, X @ th) - y * (X @ th)),
            [0.0, 1.0],
            jac=lambda th: (X.T @ (expit(X @ th) - y)) / len(y),
            method="BFGS",
        )
        assert fit.success
        th = fit.x
        mu = expit(X @ th)
        H = (X.T * (mu * (1.0 - mu))) @ X
        Hinv = np.linalg.inv(H)
        scores = X * (y - mu)[:, None]
        ev_codes, _ = pd.factorize(df["event"])
        G_ev = np.column_stack([np.bincount(ev_codes, weights=scores[:, j]) for j in range(2)])
        cov = Hinv @ (G_ev.T @ G_ev) @ Hinv
        se = np.sqrt(np.diag(cov))
        return {
            "markets": int(len(df)), "events": int(df["event"].nunique()),
            "brier": brier, "implied": imp, "gap_pp": g * 100.0,
            "slope": float(th[1]),
            "slope_lo": float(th[1] - 1.96 * se[1]),
            "slope_hi": float(th[1] + 1.96 * se[1]),
        }

    def _team_group(r):
        if r["sport"] == "Combat sports" or r["code"] == "sc2":
            return "Individual (1v1)"
        if r["sport"] in ("Basketball", "Esports"):
            return "Small team (3v3\u20135v5)"
        if r["sport"] == "Hockey":
            return "Medium team (6v6)"
        if r["sport"] == "Baseball":
            return "Large team (9v9)"
        return "Very large team (11v11)"

    a1["team_group"] = a1.apply(_team_group, axis=1)
    top_soc = {"epl", "lal", "sea", "bun", "fl1", "ucl"}
    div2_soc = {"elc", "es2", "bl2", "itsb", "fr2", "bra2", "ja2", "kor2", "nor2", "swe2", "tur2", "bel2", "ned2", "argpn"}

    specs = [
        ("Team size", "Individual (1v1)", a1["team_group"] == "Individual (1v1)"),
        ("Team size", "Small team (3v3\u20135v5)", a1["team_group"] == "Small team (3v3\u20135v5)"),
        ("Team size", "Medium team (6v6)", a1["team_group"] == "Medium team (6v6)"),
        ("Team size", "Large team (9v9)", a1["team_group"] == "Large team (9v9)"),
        ("Team size", "Very large team (11v11)", a1["team_group"] == "Very large team (11v11)"),
        ("Medium", "Physical sports", a1["sport"] != "Esports"),
        ("Medium", "Digital (Esports)", a1["sport"] == "Esports"),
        ("League tier", "Soccer: Top-5 + UCL", a1["code"].isin(top_soc)),
        ("League tier", "Soccer: 2nd-tier", a1["code"].isin(div2_soc)),
        ("League tier", "Basketball: NBA (Pro)", a1["code"] == "nba"),
        ("League tier", "Basketball: NCAA", a1["code"] == "cbb"),
        ("League tier", "Football: NFL (Pro)", a1["code"] == "nfl"),
        ("League tier", "Football: CFB (College)", a1["code"] == "cfb"),
        ("Schedule", "Weekend (Sat\u2013Sun)", a1["start"].dt.dayofweek >= 5),
        ("Schedule", "Weekday (Mon\u2013Fri)", a1["start"].dt.dayofweek < 5),
    ]
    rows = [{"dimension": d, "group": g, **_eval(a1[m])} for d, g, m in specs]
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "real_world_factors.csv", index=False)

    # Crisp 2-panel horizontal plot: Left = Team size & Medium & Schedule, Right = League tier / Pro vs College
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "0.25",
        "axes.linewidth": 0.7,
    })
    left_df = out[out["dimension"].isin(["Team size", "Medium", "Schedule"])].reset_index(drop=True)
    right_df = out[out["dimension"] == "League tier"].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(left=0.22, right=0.985, top=0.88, bottom=0.16, wspace=0.52)

    # Left panel with clean section gaps
    y1, labels1, div1 = [], [], []
    cur = 0.0
    for dim in ["Team size", "Medium", "Schedule"]:
        sub = left_df[left_df["dimension"] == dim]
        if y1:
            div1.append(cur - 0.15)
            cur += 0.55
        for _, r in sub.iterrows():
            y1.append(cur)
            labels1.append(f"{r['group']} ({r['events']:,})")
            cur += 1.0
    y1 = [max(y1) - v for v in y1]
    div1 = [max(y1) - v for v in div1]

    for yi, (_, r) in zip(y1, left_df.iterrows()):
        is_sig = (r["slope_hi"] < 1.0) or (r["slope_lo"] > 1.0)
        ax1.errorbar(r["slope"], yi, xerr=[[r["slope"] - r["slope_lo"]], [r["slope_hi"] - r["slope"]]],
                     fmt="s" if is_sig else "o", ms=5.0 if is_sig else 4.6,
                     color="0.10" if is_sig else "0.35", lw=1.3 if is_sig else 1.15, capsize=2.5, zorder=3)
    for dline in div1:
        ax1.axhline(dline, color="0.82", lw=0.8, ls=":")
    ax1.axvline(1.0, ls="--", color="0.45", lw=0.95, zorder=1)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels1, fontsize=8.5)
    ax1.set_xlim(0.75, 1.25)
    ax1.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax1.set_xlabel("Logistic calibration slope (95% event CI)", fontsize=9.0)
    ax1.set_title("Team size, medium, and schedule", fontsize=9.8, pad=6)
    ax1.grid(axis="x", alpha=0.22)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right panel: League tier (Pro vs College / Top vs 2nd-tier)
    y2 = [5.4, 4.4, 3.0, 2.0, 0.6, -0.4]
    labels2 = [f"{r['group']} ({r['events']:,})" for _, r in right_df.iterrows()]
    for yi, (_, r) in zip(y2, right_df.iterrows()):
        is_sig = (r["slope_hi"] < 1.0) or (r["slope_lo"] > 1.0)
        ax2.errorbar(r["slope"], yi, xerr=[[r["slope"] - r["slope_lo"]], [r["slope_hi"] - r["slope"]]],
                     fmt="s" if is_sig else "o", ms=5.0,
                     color="0.10" if is_sig else "0.35", lw=1.3 if is_sig else 1.15, capsize=2.5, zorder=3)
    for dline in [3.7, 1.3]:
        ax2.axhline(dline, color="0.82", lw=0.8, ls=":")
    ax2.axvline(1.0, ls="--", color="0.45", lw=0.95, zorder=1)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels2, fontsize=8.5)
    ax2.set_xlim(0.55, 1.28)
    ax2.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax2.set_ylim(-1.05, 6.05)
    ax2.set_xlabel("Logistic calibration slope (95% event CI)", fontsize=9.0)
    ax2.set_title("League tier and pro vs. college", fontsize=9.8, pad=6)
    ax2.grid(axis="x", alpha=0.22)
    ax2.spines[["top", "right"]].set_visible(False)

    for out_path in (FIGURES / "real_world.pdf", FIGURES / "print" / "real_world.pdf"):
        fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved real_world_factors.csv ({len(out)} rows) and real_world.pdf")
    return out


def run_audit(
    data_dir: Path = DEFAULT_DATA,
    parquet_dir: Path | None = None,
    arrow_python: str = sys.executable,
) -> pd.DataFrame:
    """Audit where the 24-hour API window ends relative to recorded start and closure."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    hours = load_hours(data_dir)
    m = stability_histories(hours[hours["sport"].notna()]).join(
        hours.drop_duplicates("market_id").set_index("market_id")[["start", "end", "closed"]]
    )
    m["offset"] = (m["end"] - m["start"]).dt.round("s").dt.total_seconds() / 3600.0
    assert (m["last"] <= m["offset"] + 1e-8).all()
    tab = m.assign(
        before=m["last"] < 0,
        at=m["last"] == 0,
        window_by_start=m["offset"] <= 0,
        window_at_start=m["offset"] == 0,
        plus4=m["offset"] == 4,
        plus6=m["offset"] == 6,
        closed_later=m["closed"] > m["start"],
        closure_hours=(m["closed"] - m["start"]).dt.total_seconds() / 3600.0,
    ).groupby("sport").agg(
        histories=("event", "size"),
        last_before=("before", "sum"),
        last_at=("at", "sum"),
        window_by_start=("window_by_start", "sum"),
        window_at_start=("window_at_start", "sum"),
        window_plus4=("plus4", "sum"),
        window_plus6=("plus6", "sum"),
        closed_later=("closed_later", "sum"),
        median_close_hours=("closure_hours", "median"),
    )
    tab["last_by_start"] = tab["last_before"] + tab["last_at"]
    tab["last_by_start_pct"] = 100.0 * tab["last_by_start"] / tab["histories"]
    tab["window_by_start_pct"] = 100.0 * tab["window_by_start"] / tab["histories"]
    tab.to_csv(RESULTS / "trading_window_audit.csv")
    print(tab[["histories", "last_by_start_pct", "window_by_start_pct", "median_close_hours"]].round(2).to_string())

    if parquet_dir is not None:
        paths = sorted(parquet_dir.glob("sports*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No sports*.parquet files in {parquet_dir}")
        soccer = m[m["sport"].eq("Soccer") & m["offset"].eq(0)].copy()
        ids = set(soccer.index)
        conditions = {}
        with (data_dir / "markets.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if str(r["id"]) in ids:
                    conditions[str(r["id"])] = r["conditionId"].lower()
        soccer["condition_id"] = soccer.index.map(conditions)
        assert soccer["condition_id"].is_unique and soccer["condition_id"].notna().all()
        temp = CACHE / "weekly_window_check.csv"
        subprocess.run(
            [
                arrow_python,
                "-c",
                "import pyarrow.parquet as pq, sys\n"
                "with open(sys.argv[1], 'w') as f:\n"
                "  for p in sys.argv[2:]:\n"
                "    pq.read_table(p, columns=['condition_id','block_timestamp','close_at'])"
                ".to_pandas().to_csv(f, index=False, header=(p == sys.argv[2]))\n",
                str(temp),
                *map(str, paths),
            ],
            check=True,
        )
        tape = pd.read_csv(temp)
        tape["condition_id"] = tape["condition_id"].str.lower()
        tape["time"] = pd.to_datetime(tape["block_timestamp"], unit="s", utc=True)
        tape["listed"] = pd.to_datetime(tape["close_at"], utc=True, format="mixed")
        matched = tape.merge(soccer.reset_index(), on="condition_id", validate="m:1")
        matched = matched[matched["listed"] == matched["end"]]
        minutes = (matched["time"] - matched["start"]).dt.total_seconds() / 60.0
        post = matched[minutes.between(0, 90, inclusive="neither")]
        details = matched.groupby(["market_id", "event", "start", "end", "closed"]).size().rename("rows").reset_index()
        details = details.join(post.groupby("market_id")["time"].agg(["size", "min", "max"]), on="market_id")
        details.to_csv(RESULTS / "trading_window_examples.csv", index=False)
        after15 = matched[minutes.between(15, 90, inclusive="neither")]["market_id"].nunique()
        print(f"Trade-tape audit: matched={len(details)}, post(0..90m)={post['market_id'].nunique()}, after 15m={after15}")
    return tab


# ---------------------------------------------------------------------------
# 3. Statistical helpers (bootstrap, logistic MLE, nested calendar ridge)
# ---------------------------------------------------------------------------

def paired_interval(event, value, seed: int = 82, draws: int = 2000) -> np.ndarray:
    grouped = pd.DataFrame({"e": np.asarray(event), "d": np.asarray(value)}).groupby("e")["d"]
    total, size = grouped.sum().to_numpy(), grouped.size().to_numpy()
    rng = np.random.default_rng(seed)
    chunks = []
    for i in range(0, draws, 25):
        idx = rng.integers(len(size), size=(min(25, draws - i), len(size)))
        chunks.append(total[idx].sum(1) / size[idx].sum(1))
    return np.quantile(np.concatenate(chunks), [0.025, 0.975])


def fit_logistic(X: np.ndarray, y: np.ndarray, penalty: np.ndarray | None = None):
    pen = np.zeros(X.shape[1]) if penalty is None else penalty
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        prob = expit(X @ beta)
        H = X.T @ (X * (prob * (1.0 - prob))[:, None]) + np.diag(pen)
        step = np.linalg.solve(H, X.T @ (y - prob) - pen * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            return beta, H, expit(X @ beta)
    raise ArithmeticError("Newton logistic fit failed to converge")


def activity_interaction(d: pd.DataFrame) -> list[float]:
    ind = pd.get_dummies(d[["sport", "h"]].astype(str), drop_first=True, dtype=float)
    a = np.column_stack([np.ones(len(d)), ind, d["v"]])
    X = np.column_stack([a, a * d["x"].to_numpy()[:, None]])
    y = d["actual"].to_numpy(float)
    coef, H, q = fit_logistic(X, y)
    influence = (y - q) * (X @ np.linalg.inv(H)[:, -1])
    u = pd.Series(influence).groupby(d["event"].to_numpy()).sum().to_numpy()
    bounds = coef[-1] + len(u) * paired_interval(np.arange(len(u)), u)
    return [float(coef[-1]), float(bounds[0]), float(bounds[1])]


def nested_calendar_validation(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested monthly validation (Feb-Mar seed Apr-Sep) with orthonormal Helmert sport ridge."""
    H = pd.get_dummies(d["h"], dtype=float).to_numpy()
    sport = pd.Categorical(d["sport"])
    S = helmert(len(sport.categories)).T[sport.codes]
    x = d["x"].to_numpy()[:, None]
    pool = np.column_stack([H, H * x])
    X = np.column_stack([pool, S, S * x])
    V = np.column_stack([X, d["v"], d["v"] * x[:, 0]])
    y = d["actual"].to_numpy(float)
    grid = [1, 10, 100, 1000, 10_000, 100_000, 1_000_000]

    history_sport, history_act, tests, tuning = [], [], [], []
    for t in pd.date_range("2026-02-01", "2026-09-01", freq="MS", tz="UTC"):
        cutoff = t - pd.Timedelta(hours=13)
        tr = (d["start"] < t) & (d["closed"] < cutoff)
        te = d["start"].between(t, t + pd.offsets.MonthBegin(), inclusive="left")
        assert set(d["event"][tr]).isdisjoint(d["event"][te])
        a = d.loc[te, ["event", "sport", "h", "actual", "p", "loss", "closed"]].copy()
        a["month"] = t.month

        def score(A, lam_sport=0.0, lam_act=0.0):
            pen = np.zeros(A.shape[1])
            pen[pool.shape[1]:X.shape[1]] = lam_sport
            if A.shape[1] > X.shape[1]:
                pen[X.shape[1]:] = lam_act
            coef, _, _ = fit_logistic(A[tr], y[tr], pen)
            return (expit(A[te] @ coef) - y[te]) ** 2

        for k in grid:
            a[f"s_{k}"] = score(X, k)
            a[f"v_{k}"] = score(V, 1_000_000, k)

        if t.month >= 4:
            prev_s = pd.concat(history_sport)
            valid_s = prev_s[prev_s["closed"] < cutoff]
            assert set(valid_s["event"]).isdisjoint(a["event"])
            s_cols = [f"s_{k}" for k in grid]
            s_losses = valid_s[s_cols].mean()
            best_s = int(s_losses.idxmin().split("_")[1])

            prev_v = pd.concat(history_act)
            valid_v = prev_v[prev_v["closed"] < cutoff]
            v_cols = [f"v_{k}" for k in grid]
            v_losses = valid_v[v_cols].mean()
            best_v = int(v_losses.idxmin().split("_")[1])

            row = {"month": t.month, "selected": best_s, "selected_act": best_v, "n": len(valid_s)}
            row.update({str(k): s_losses[f"s_{k}"] for k in grid})
            tuning.append(row)

            a["horizon"] = score(pool)
            a["base"] = score(X)
            a["ridge"] = a[f"s_{best_s}"]
            a["activity"] = score(V, best_s, 0.0)
            a["activity_ridge"] = score(V, best_s, best_v)
            tests.append(a.drop(columns=s_cols + v_cols))

        history_sport.append(a[["closed", "event"] + [f"s_{k}" for k in grid]])
        history_act.append(a[["closed", "event"] + [f"v_{k}" for k in grid]])

    folds = pd.DataFrame(tuning)
    folds.to_csv(RESULTS / "ridge_folds.csv", index=False)
    return pd.concat(tests), folds


# ---------------------------------------------------------------------------
# 4. Full analysis and figure generation
# ---------------------------------------------------------------------------

def _summarize_bins(d: pd.DataFrame) -> pd.DataFrame:
    u = d.groupby(["sport", "market_id", "probability_bin"]).agg(p=("probability", "mean"), y=("actual", "first")).reset_index()
    return u.groupby(["sport", "probability_bin"]).agg(forecast=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


def _calibration_fit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = logit(np.clip(p, 0.001, 0.999))
    fit = minimize(lambda th: np.mean(np.logaddexp(0, th[0] + th[1] * x) - y * (th[0] + th[1] * x)), [0.0, 1.0], method="BFGS")
    assert fit.success
    return fit.x


def _paired_esports_boot(df: pd.DataFrame, draws: int = 4000, seed: int = 51) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scores = (df[HORIZONS].sub(df["actual"], axis=0)) ** 2
    groups = scores.groupby(df["event"])
    totals, sizes = groups.sum().to_numpy(), groups.size().to_numpy()
    res = []
    for _ in range(0, draws, 100):
        idx = rng.integers(len(sizes), size=(100, len(sizes)))
        res.append(totals[idx].sum(axis=1) / sizes[idx].sum(axis=1)[:, None])
    return np.vstack(res)[:draws]


def run_analysis(data_dir: Path = DEFAULT_DATA, hf_dir: Path = DEFAULT_HF) -> dict:
    """Execute all analyses, save CSV tables in results/, and render vector PDFs in paper/figures/."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "font.size": 10})

    # --- Figure 1: External binary categories (TimeSeventeen HF archive) ---
    files = sorted(hf_dir.glob("*.csv"))
    assert len(files) == 1248, f"Expected 1,248 daily_v1 CSVs in {hf_dir}, found {len(files)}"
    raw_hf = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw_hf = raw_hf.astype({"actual": float, "p_event": float, "block_timestamp": "int64"})
    consistent = raw_hf.groupby("condition_id")[["actual", "group", "close_at"]].transform("nunique").eq(1).all(axis=1)
    binary = raw_hf.loc[consistent].sort_values("block_timestamp").drop_duplicates("condition_id", keep="last").copy()
    age = (pd.to_datetime(binary["close_at"], utc=True, format="mixed") - pd.to_datetime(binary["block_timestamp"], unit="s", utc=True)).dt.total_seconds() / 3600.0
    assert age.between(24, 48).all() and binary["condition_id"].is_unique
    binary["bin"] = np.minimum((10 * binary["p_event"]).astype(int), 9)
    hf_bins = binary.groupby(["group", "bin"]).agg(
        n=("actual", "size"), wins=("actual", "sum"), forecast=("p_event", "mean"), observed=("actual", "mean")
    )
    z = norm.ppf(0.975)
    n, r = hf_bins["n"], hf_bins["observed"]
    center = (n * r + z**2 / 2) / (n + z**2)
    radius = z * np.sqrt(n * r * (1 - r) + z**2 / 4) / (n + z**2)
    hf_bins["low"] = (center - radius).clip(lower=0)
    hf_bins["high"] = (center + radius).clip(upper=1)
    hf_bins.to_csv(RESULTS / "binary_category_bins.csv")
    totals = binary["group"].value_counts()

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.125, top=0.885, wspace=0.16, hspace=0.45)
    for ax, (name, total) in zip(axes.flat, totals.items()):
        b = hf_bins.loc[name].reindex(range(10))
        ax.plot([0, 1], [0, 1], color=".48", ls="--", lw=1.1)
        err = np.maximum(0, np.array([b["observed"] - b["low"], b["high"] - b["observed"]]))
        ax.errorbar(b["forecast"], b["observed"], yerr=err, fmt="o-", color="0.15", ecolor="0.45",
                    lw=1.45, elinewidth=1.4, capthick=1.2, capsize=3.5, ms=4.5, mec="white", mew=0.8)
        ax.set(aspect="equal", xlim=(-0.045, 1.045), ylim=(-0.045, 1.045), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.set_title(f"{name}\n{total:,} markets", fontsize=12)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
    key = axes.flat[-1]
    key.axis("off")
    key.legend(
        [Line2D([], [], marker="o", color="0.15"), Line2D([], [], color="0.45", marker="|", ms=12, ls="none", mew=2), Line2D([], [], ls="--", color=".48")],
        ["Observed frequency", "95% Wilson interval", "Perfect calibration"],
        loc="center left", frameon=False, fontsize=11, labelspacing=1.25,
    )
    fig.supxlabel("Mean forecast probability", fontsize=12, y=0.025)
    fig.supylabel("Observed frequency", fontsize=12, x=0.01)
    fig.savefig(FIGURES / "categories.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figures 2 & 3: Pooled & 7-sport overview (hours 2-24) ---
    raw = load_hours(data_dir)
    unique = raw[raw["hour"] >= 2].drop_duplicates("market_id")
    id_audit = unique.groupby("code", dropna=False).size().rename("markets").reset_index()
    id_audit["sport"] = id_audit["code"].map(CODE_TO_SPORT)
    id_audit.sort_values("markets", ascending=False).to_csv(RESULTS / "identifier_audit.csv", index=False)

    all_hours = raw[raw["sport"].notna()].copy()
    d2 = all_hours[all_hours["hour"] >= 2]
    top = d2.groupby("sport")["market_id"].nunique().sort_values(ascending=False)
    sport_bins = _summarize_bins(d2)
    sport_bins["markets"] = sport_bins.index.get_level_values(0).map(top)
    sport_bins.to_csv(RESULTS / "sport_bins.csv")

    weighted = sport_bins[["forecast", "observed"]].mul(sport_bins["n"], axis=0)
    counts = sport_bins.groupby(level="probability_bin")["n"].sum()
    pooled = weighted.groupby(level="probability_bin").sum().div(counts, axis=0)
    pooled["n"] = counts
    pooled_gap = float(np.average(np.abs(pooled["observed"] - pooled["forecast"]), weights=pooled["n"]))
    within_gap = float(np.average(np.abs(sport_bins["observed"] - sport_bins["forecast"]), weights=sport_bins["n"]))

    fig, ax = plt.subplots(figsize=(4.3, 3.65), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", lw=1, color=".5", zorder=0)
    ax.plot(pooled["forecast"], pooled["observed"], "o-", color="0.18", mec="white", mew=0.7)
    ax.set(xlim=(-0.045, 1.045), ylim=(-0.045, 1.045), aspect="equal", xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1],
           xlabel="Mean forecast probability", ylabel="Observed frequency", title=f"Sports pooled ({int(top.sum()):,} markets)")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "pooled.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(9.3, 5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.13, wspace=0.14, hspace=0.48)
    for ax, (sport, m_cnt) in zip(axes.flat, top.items()):
        x = sport_bins.loc[sport]
        ax.plot([0, 1], [0, 1], "--", color=".53", lw=1)
        ax.plot(x["forecast"], x["observed"], "o-", lw=1.5, ms=4, color="0.18", mec="white", mew=0.45)
        ax.set(title=f"{sport}\n({m_cnt:,})", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlim=(-0.035, 1.035), ylim=(-0.035, 1.035), aspect="equal")
        ax.title.set_fontsize(11)
        ax.grid(alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0.02, 0.85, "Reading the curves", fontsize=11, weight="bold", transform=ax.transAxes)
    ax.text(0.02, 0.70, "Above the diagonal:\nmore wins than forecast.\n\nBelow the diagonal:\nfewer wins than forecast.",
            transform=ax.transAxes, va="top", linespacing=1.45)
    fig.supxlabel("Mean forecast probability", fontsize=12)
    fig.supylabel("Observed win frequency", fontsize=12)
    fig.savefig(FIGURES / "sports.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Aligned delayed-entry stabilisation (7 sports at 0h + Esports +4h) ---
    m0 = aligned_histories(all_hours, right=0)
    m4 = aligned_histories(all_hours, right=4)
    ref_extreme_0 = float(((m0["final"] <= 0.05) | (m0["final"] >= 0.95)).mean())
    ref_extreme_4 = float(((m4["final"] <= 0.05) | (m4["final"] >= 0.95)).mean())
    groups = [(s, m0[m0["sport"] == s], 0) for s in m0["sport"].value_counts().index] + [("Esports (+4 h)", m4, 4)]

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharey=True)
    curves = []
    for i, (ax, (sport, g, right)) in enumerate(zip(axes.flat, groups)):
        c = delayed_entry_km(g, right, seed=136 + i)
        curves.append(c.assign(sport=sport, markets=len(g), events=g["event"].nunique()))
        ax.fill_between(c["time"], c["low"], c["high"], step="post", color=".72")
        ax.step(c["time"], c["stable"], where="post", color="black", lw=1.5)
        ax.axvline(0, color=".32", ls="--", lw=1)
        ticks = [-12, -8, -4, 0] + ([4] if right else [])
        ax.set(title=f"{sport}  ({len(g):,})", ylim=(-0.02, 1.02), xlim=(-12, right + 0.4), xticks=ticks)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".9")
    fig.supxlabel("Hourly cutoff relative to recorded start", y=0.02)
    fig.supylabel("Estimated share stabilised", x=0.01)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.93, bottom=0.15, hspace=0.38, wspace=0.16)
    fig.savefig(FIGURES / "timing.pdf", bbox_inches="tight")
    plt.close(fig)
    stab_table = pd.concat(curves, ignore_index=True)
    stab_table.to_csv(RESULTS / "stability.csv", index=False)

    # --- Figure 5: Timing sensitivity (Original vs Matched all hours vs Matched by start) ---
    pre = d2[d2["lead"] >= pd.Timedelta(0)]
    same = d2[d2["market_id"].isin(pre["market_id"])]
    timing_df = pd.concat([_summarize_bins(same), _summarize_bins(pre)], keys=["All hours", "By start"], names=["window"]).reset_index()
    timing_df["markets"] = timing_df["sport"].map(pre.groupby("sport")["market_id"].nunique())
    timing_df.to_csv(RESULTS / "sport_timing.csv", index=False)

    shown = sport_bins.reset_index().assign(window="Original sample")
    comb = pd.concat([shown, timing_df], ignore_index=True)
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.5), sharex=True, sharey=True)
    for ax, sport in zip(axes.flat, top.index):
        ax.plot([0, 1], [0, 1], color=".78", lw=0.8)
        for (window, g), color, ls in zip(comb[comb["sport"] == sport].groupby("window", sort=False), [".58", ".35", "0.08"], [":", "--", "-"]):
            s = g.set_index("probability_bin").reindex(range(10))
            ax.plot(s["forecast"], s["observed"], color=color, ls=ls, marker="o", ms=3, mfc="white", label=window)
        ax.set(title=f"{sport}\n{int(g['markets'].iloc[0]):,} matched markets", aspect="equal", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(axes.flat[0].lines[1:], ["Original sample", "Matched, all hours", "Matched, by start"], loc="center left", frameon=False)
    fig.supxlabel("Mean forecast probability")
    fig.supylabel("Observed frequency")
    fig.tight_layout()
    fig.savefig(FIGURES / "timing_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Table I & Activity dataset (h in {1, 6, 12}, active & open at cutoff) ---
    h_slot = np.floor(d2["lead"].dt.total_seconds() / 3600.0)
    act = d2[h_slot.isin([1, 6, 12]) & (d2["activity"] > 0) & (d2["closed"] > d2["start"] - pd.to_timedelta(h_slot, unit="h"))].copy()
    act["h"] = h_slot.loc[act.index].astype(int)
    assert not act.duplicated(["market_id", "h"]).any()
    act = act.rename(columns={"market_id": "id", "probability": "p"})
    act["x"] = logit(act["p"].clip(0.001, 0.999))
    act["v"] = np.log10(1.0 + act["activity"])
    act["loss"] = (act["p"] - act["actual"]) ** 2
    act.to_pickle(CACHE / "activity.pkl")

    at_one = act[act["h"] == 1].copy()
    at_one["implied"] = at_one["p"] * (1.0 - at_one["p"])
    at_one["error"] = at_one["actual"] - at_one["p"]
    by_sport = at_one.groupby("sport").agg(
        markets=("id", "size"), events=("event", "nunique"), brier=("loss", "mean"), implied=("implied", "mean")
    )
    by_sport["gap_pp"] = 100.0 * at_one.groupby(["sport", "probability_bin"])["error"].sum().abs().groupby(level=0).sum() / by_sport["markets"]
    by_sport = by_sport.sort_values("markets", ascending=False)
    by_sport.to_csv(RESULTS / "sport_one_hour.csv")

    # --- Figures 6, 7, 8: Paired esports trajectory ---
    eh = d2[d2["sport"] == "Esports"].copy()
    eh["game"] = eh["code"].map(PREFIX_GAME).fillna("Unclassified / ambiguous")
    lead_h = eh["lead"].dt.total_seconds() / 3600.0
    sample = eh.loc[np.floor(lead_h).isin(HORIZONS)].copy()
    sample["h"] = np.floor(lead_h.loc[sample.index]).astype(int)
    sample = sample[(sample["activity"] > 0) & (sample["closed"] > sample["start"] - pd.to_timedelta(sample["h"], unit="h"))]
    keys = ["market_id", "event", "game", "actual"]
    wide = sample.pivot(index=keys, columns="h", values="probability")[HORIZONS]
    panel = wide.dropna().reset_index()
    alt = sample.pivot(index=keys, columns="h", values="first_price").loc[wide.dropna().index]
    first_tok_delta = float(((alt[1] - alt.index.get_level_values("actual")) ** 2 - (alt[12] - alt.index.get_level_values("actual")) ** 2).mean())

    y_e = panel["actual"].to_numpy(float)
    p_e = panel[HORIZONS].to_numpy(float)
    loss_e = (p_e - y_e[:, None]) ** 2
    esports_tab = pd.DataFrame([_calibration_fit(v, y_e) for v in p_e.T], index=HORIZON_LABELS, columns=["Intercept", "Slope"])
    esports_tab.insert(0, "Available", [int(wide[h].count()) for h in HORIZONS])
    esports_tab["Brier"] = loss_e.mean(axis=0)
    esports_tab["Mean_dist_half"] = np.abs(p_e - 0.5).mean(axis=0)
    esports_tab.to_csv(RESULTS / "esports_horizons.csv")

    boot = _paired_esports_boot(panel)

    def contrast(df, draws, early=12, late=1):
        a_i, b_i = HORIZONS.index(early), HORIZONS.index(late)
        diff_v = (df[late] - df["actual"]) ** 2 - (df[early] - df["actual"]) ** 2
        return [len(df), df["event"].nunique(), float(diff_v.mean()),
                *map(float, np.quantile(draws[:, b_i] - draws[:, a_i], [0.025, 0.975])),
                float(diff_v.groupby(df["event"]).mean().mean())]

    comp_dict = {"All": contrast(panel, boot)}
    for gname in panel["game"].value_counts().head(4).index:
        sub = panel[panel["game"] == gname]
        comp_dict[gname] = contrast(sub, _paired_esports_boot(sub))
    comp = pd.DataFrame.from_dict(comp_dict, orient="index", columns=["Markets", "Events", "Change", "Low", "High", "Equal_event"])
    pair2 = wide.dropna(subset=[12, 1]).reset_index()
    two_ep = contrast(pair2, _paired_esports_boot(pair2))
    to_start = contrast(panel, boot, late=0)

    # Collection cap sensitivity + paired calibration slope bootstrap
    flags = {}
    panel_ids = set(panel["market_id"])
    with (data_dir / "trade_collection_log.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] in panel_ids:
                flags[rec["id"]] = rec.get("possibly_truncated")
    uncapped_df = panel[panel["market_id"].isin([k for k, v in flags.items() if v is False])]
    uncapped = contrast(uncapped_df, _paired_esports_boot(uncapped_df))

    ev_ids = pd.factorize(panel["event"])[0]
    rng = np.random.default_rng(51)
    slope_fits = []
    for _ in range(40):
        w = np.zeros((100, ev_ids.max() + 1))
        ix = rng.integers(w.shape[1], size=w.shape)
        np.add.at(w, (np.arange(100)[:, None], ix), 1)
        w = w[:, ev_ids]
        params = []
        for v in [p_e[:, 0], p_e[:, 3]]:
            x_v = logit(np.clip(v, 0.001, 0.999))
            a_c, b_c = np.zeros((100, 1)), np.ones((100, 1))
            for _ in range(6):
                q = expit(a_c + b_c * x_v)
                f_w = w * q * (1.0 - q)
                m_s, l_s, k_s = f_w.sum(1, keepdims=True), (f_w * x_v).sum(1, keepdims=True), (f_w * x_v * x_v).sum(1, keepdims=True)
                res_w = w * (y_e - q)
                u_s, z_s = res_w.sum(1, keepdims=True), (res_w * x_v).sum(1, keepdims=True)
                denom = m_s * k_s - l_s * l_s
                a_c += (k_s * u_s - l_s * z_s) / denom
                b_c += (m_s * z_s - l_s * u_s) / denom
            params.extend([a_c, b_c])
        slope_fits.append(np.hstack(params))
    ar = np.vstack(slope_fits)
    slope_ci = np.quantile(np.c_[ar, ar[:, 3] - ar[:, 1]], [0.025, 0.975], axis=0)

    ink, mid = "0.05", "0.38"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    scores = loss_e.mean(axis=0)
    ax.errorbar(HORIZON_LABELS, scores, yerr=[scores - lo, hi - scores], color=mid, marker="o", capsize=4)
    ax.set(xlabel="Time before recorded start", ylabel="Mean Brier score", title="Forecast error  ·  lower is better")
    ax.grid(axis="y", alpha=0.22)
    diff_b = boot[:, 3] - boot[:, 0]
    bx.hist(diff_b, bins=40, color=mid, alpha=0.8)
    bx.axvline(0, color=ink, ls="--")
    for bnd in np.quantile(diff_b, [0.025, 0.975]):
        bx.axvline(bnd, color=ink)
    bx.set(xlabel="Brier score at 1 h minus score at 12 h", ylabel="Bootstrap draws", title="Paired change  ·  4,000 event resamples")
    for a_ in (ax, bx):
        a_.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "plot.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.35), layout="constrained")
    ax.plot([0, 1], [0, 1], ls="--", color="0.55", label="Perfect calibration")
    for h_val, col, mk in [(12, ink, "s"), (1, mid, "o")]:
        b_idx = np.minimum((10 * panel[h_val]).astype(int), 9)
        crv = panel.groupby(b_idx).agg(predicted=(h_val, "mean"), observed=("actual", "mean"), markets=("actual", "size")).reindex(range(10))
        ax.plot(crv["predicted"], crv["observed"], ls="--" if h_val == 12 else "-", marker=mk, color=col, label=f"{h_val} h", mfc="white")
        bx.bar(np.arange(10) + (-0.19 if h_val == 12 else 0.19), crv["markets"], width=0.37,
               hatch="///" if h_val == 12 else None, edgecolor="black", lw=0.6, label=f"{h_val} h", color=".91" if h_val == 12 else ".18")
    ax.set(xlabel="Mean forecast", ylabel="Observed frequency", aspect="equal", xlim=(0, 1), ylim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    bx.set(xticks=range(10), xticklabels=range(0, 100, 10), xlabel="Lower edge of probability bin (%)", ylabel="Markets")
    for a_ in (ax, bx):
        a_.legend(frameon=False)
        a_.grid(axis="y", alpha=0.2)
        a_.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "reliability.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 2.4), layout="constrained")
    for j, (_, row) in enumerate(comp.iterrows()):
        col = ink if not j else mid
        ax.plot([row["Low"], row["High"]], [j, j], lw=2, color=col)
        ax.scatter(row["Change"], j, s=34, c=col, zorder=3)
    ax.axvline(0, color=ink, ls="--")
    ax.set(yticks=range(len(comp)), yticklabels=[f"{g} ({int(cnt):,})" for g, cnt in comp["Markets"].items()],
           xlabel="Brier change (1 h minus 12 h)")
    ax.set_xticks([-0.008, -0.004, 0.0])
    ax.invert_yaxis()
    ax.margins(y=0.16)
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "forest.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 9 & Table IV: Activity deciles, interaction, and nested calendar ridge ---
    def _deciles(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
        t = df_in.dropna(subset=[col]).copy()
        t["decile"] = pd.qcut(t[col], 10, labels=False) + 1
        t["bin"] = np.minimum((t["p"] * 10).astype(int), 9)
        b = t.groupby(["decile", "bin"]).agg(n=("id", "size"), price=("p", "mean"), rate=("actual", "mean"))
        g = t.groupby("decile").agg(markets=("id", "size"), median=(col, "median"), brier=("loss", "mean"))
        g["gap_pp"] = 100.0 * ((b["price"] - b["rate"]).abs() * b["n"]).groupby(level=0).sum() / g["markets"]
        return g

    by_act = _deciles(at_one, "activity")
    by_life = _deciles(at_one, "volumeNum")
    pd.concat({"hour": by_act, "lifetime": by_life}).to_csv(RESULTS / "activity_deciles.csv")

    delta_all = activity_interaction(act)
    delta_nosoc = activity_interaction(act[act["sport"] != "Soccer"])

    test_df, folds = nested_calendar_validation(act)
    val_months = test_df.groupby("month")[["loss", "horizon", "base", "ridge", "activity", "activity_ridge"]].mean()
    val_months.to_csv(RESULTS / "validation_months.csv")

    contrasts = {}
    for m_col, ref_col in [
        ("horizon", "loss"), ("base", "horizon"), ("ridge", "base"), ("ridge", "horizon"),
        ("activity", "ridge"), ("activity_ridge", "ridge"), ("activity", "loss"),
    ]:
        diff_v = test_df[m_col] - test_df[ref_col]
        contrasts[f"{m_col}-{ref_col}"] = [float(diff_v.mean()), *map(float, paired_interval(test_df["event"], diff_v))]
    non_soc = test_df[test_df["sport"] != "Soccer"]
    ns_diff = non_soc["activity"] - non_soc["ridge"]
    contrasts["activity-ridge(no_soccer)"] = [float(ns_diff.mean()), *map(float, paired_interval(non_soc["event"], ns_diff))]

    with plt.rc_context({"font.family": "serif", "font.size": 12, "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.55), layout="constrained")
        left.plot(by_life["gap_pp"], "s--", color="0.35", mfc="white", label="Lifetime volume")
        left.plot(by_act["gap_pp"], "o-", color="black", label="Completed hour")
        left.set(xticks=range(1, 11), xlabel="Decile (low to high)", ylabel="Calibration gap (pp)",
                 ylim=(0, max(by_act["gap_pp"].max(), by_life["gap_pp"].max()) * 1.35))
        left.legend(ncol=2, fontsize=10, frameon=False, loc="upper center")

        idx = np.arange(6)
        right.axhline(0, color="k", lw=0.8)
        right.bar(idx - 0.27, 1e5 * (val_months["base"] - val_months["horizon"]), color=".8", edgecolor=".2", width=0.26, label="Add sport")
        right.scatter(idx, 1e5 * (val_months["ridge"] - val_months["horizon"]), marker="D", s=24, facecolors="white", edgecolors="k", zorder=4, label="Sport with ridge")
        right.bar(idx + 0.27, 1e5 * (val_months["activity"] - val_months["ridge"]), color=".18", width=0.26, label="Activity vs ridge")
        right.set_xticks(idx, ["Apr", "May", "Jun", "Jul", "Aug", "Sep"])
        right.legend(frameon=False, fontsize=10)
        right.set(xlabel="Held-out month in 2026", ylabel=r"Brier change ($\times 10^{-5}$)")
        for a_ in (left, right):
            a_.set_axisbelow(True)
            a_.grid(axis="y", color=".87")
            a_.spines[["top", "right"]].set_visible(False)
        fig.savefig(FIGURES / "activity.pdf", bbox_inches="tight")
        plt.close(fig)

    summary = {
        "hf_markets": len(binary),
        "eligible_markets": len(unique),
        "mapped_markets": int(unique["sport"].notna().sum()),
        "market_bin_pairs": int(counts.sum()),
        "pooled_gap_pp": round(pooled_gap * 100, 3),
        "within_gap_pp": round(within_gap * 100, 3),
        "ref_extreme_0h": round(ref_extreme_0 * 100, 2),
        "ref_extreme_4h": round(ref_extreme_4 * 100, 2),
        "esports_panel": comp.loc["All"].to_dict(),
        "esports_to_start": to_start,
        "esports_two_endpoints": two_ep,
        "esports_uncapped": uncapped,
        "esports_first_token_delta": first_tok_delta,
        "esports_cap_counts": dict(Counter(flags.values())),
        "esports_slope_ci_low": slope_ci[0].round(4).tolist(),
        "esports_slope_ci_high": slope_ci[1].round(4).tolist(),
        "activity_interaction": delta_all,
        "activity_interaction_no_soccer": delta_nosoc,
        "validation_means": test_df[["loss", "horizon", "base", "ridge", "activity", "activity_ridge"]].mean().round(8).to_dict(),
        "validation_contrasts_millionths": {k: [round(v * 1e6, 2) for v in vals] for k, vals in contrasts.items()},
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# 5. Notebook executor
# ---------------------------------------------------------------------------

def run_notebook(nb_path: Path = ROOT / "analysis.ipynb") -> None:
    import nbformat as nb
    book = nb.read(nb_path, 4)
    env = {"__name__": "__main__"}
    exec_num = 0
    for i, cell in enumerate(book.cells):
        if cell.cell_type != "code":
            continue
        exec_num += 1
        cell.execution_count = exec_num
        cell.outputs = []
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            exec(compile(cell.source, f"cell-{i}", "exec"), env)
        if buf.getvalue():
            print(f"[cell {i}]\n{buf.getvalue()}", flush=True)
            cell.outputs.append(nb.v4.new_output("stream", name="stdout", text=buf.getvalue()))
        for num in plt.get_fignums():
            stream = io.BytesIO()
            plt.figure(num).savefig(stream, format="png", dpi=130, bbox_inches="tight")
            cell.outputs.append(nb.v4.new_output("display_data", data={"image/png": base64.b64encode(stream.getvalue()).decode()}))
        plt.close("all")
    nb.validate(book)
    nb.write(book, nb_path)
    print(f"Executed and saved {nb_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["cache", "audit", "analyze", "cox", "notebook", "all"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--hf-dir", type=Path, default=DEFAULT_HF)
    parser.add_argument("--parquet-dir", type=Path, default=None)
    parser.add_argument("--arrow-python", default=sys.executable)
    args = parser.parse_args()

    if args.command == "cache":
        build_cache(args.data_dir)
    elif args.command == "audit":
        run_audit(args.data_dir, args.parquet_dir, args.arrow_python)
    elif args.command == "analyze":
        run_analysis(args.data_dir, args.hf_dir)
    elif args.command == "cox":
        run_cox(args.data_dir)
    elif args.command == "notebook":
        run_notebook()
    elif args.command == "all":
        if not (CACHE / "hours.pkl").exists():
            build_cache(args.data_dir)
        run_audit(args.data_dir, args.parquet_dir, args.arrow_python)
        run_analysis(args.data_dir, args.hf_dir)
        run_cox(args.data_dir)
        plot_timing_clean()
        run_real_world_factors()
        if (ROOT / "analysis.ipynb").exists():
            run_notebook()


if __name__ == "__main__":
    main()
