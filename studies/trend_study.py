"""
Tattva — the second registration's trend study (studies/PREREGISTRATION.md,
"Second registration — 2026-12-24").

    python studies/trend_study.py --panel p.pkl             # development sample
    python studies/trend_study.py --panel p.pkl --final T1  # ONE holdout read, for a cleared candidate

Development truncates every price at HOLDOUT_FROM, so no claim's forward window
reads the holdout. Results go to studies/results/<date>_trend[_final].json/.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studies"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

from convergence.intelligence import claim_outcomes                   # noqa: E402
from core.config import EXECUTION_LAG, asset_class                    # noqa: E402
from pipeline.prep import PrepError, prepare                          # noqa: E402
from pooled_record import _json, graded_targets, load_panel, pool     # noqa: E402

HOLDOUT_FROM = pd.Timestamp("2025-11-12")
BAR_T = 2.0 + 0.25 * 2
N_BLOCKS = 6
CANDIDATES = {
    "T1": ("twelve-month trend, skipping the last month", 21,
           lambda lp: np.sign(lp.shift(21) - lp.shift(252))),
    "T2": ("three-month trend", 21, lambda lp: np.sign(lp - lp.shift(63))),
}
INFO_HORIZONS = (5, 10, 21, 63)


def prices(df: pd.DataFrame) -> dict[str, pd.Series]:
    out = {}
    for t in graded_targets():
        try:
            p = prepare(df, t).price
        except PrepError as e:
            print(f"{t}: skipped — {e.title}")
            continue
        p = pd.Series(np.asarray(p, dtype=float), index=pd.DatetimeIndex(p.index)).dropna()
        out[t] = p[p > 0]
    return out


def outcomes_for(rule, horizon: int, px: dict, final: bool) -> dict[str, pd.DataFrame]:
    out = {}
    for t, p in px.items():
        series = p if final else p[p.index < HOLDOUT_FROM]
        lp = np.log(series)
        d = rule(lp)
        pub = d.notna() & (d != 0)
        o = claim_outcomes(d.fillna(0.0), pub, series, horizon)
        if final:   # the rule and benchmark read everything (causal); only the holdout is graded
            o = o[o.index >= HOLDOUT_FROM]
        o["sd"] = float((lp.shift(-(EXECUTION_LAG + horizon)) - lp.shift(-EXECUTION_LAG)).std())
        out[t] = o
    return out


def date_clustered_t(outcomes: dict, horizon: int) -> dict:
    """Average each session's standardised excess across targets, keep every h-th session, t of the mean."""
    allc = pd.concat([o.assign(z=o["ex"] / o["sd"])["z"] for o in outcomes.values() if len(o)])
    daily = allc.groupby(level=0).mean().sort_index()
    best = None
    for off in range(horizon):            # every offset, reported as the median t (and the range)
        x = daily.iloc[off::horizon].to_numpy()
        if len(x) > 2:
            t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
            best = (best or []) + [t]
    return {"t_median": float(np.median(best)), "t_min": float(min(best)), "t_max": float(max(best)),
            "n_dates": int(len(daily) // horizon)}


def blocks(outcomes: dict) -> list[dict]:
    allc = pd.concat([o for o in outcomes.values() if len(o)]).sort_index()
    out = []
    for part in np.array_split(np.arange(len(allc)), N_BLOCKS):
        b = allc.iloc[part]
        out.append({"start": b.index[0], "end": b.index[-1], "n": int(len(b)),
                    "excess_sd": float((b["ex"] / b["sd"]).mean())})
    return out


def by_class(outcomes: dict, horizon: int) -> dict:
    groups: dict = {}
    for t, o in outcomes.items():
        groups.setdefault(asset_class(t), {})[t] = o
    keep = ("n_claims", "hit", "base", "excess_bps", "t")
    out = {}
    for c, o in groups.items():
        r = pool(o, horizon)
        out[c] = {"all": {k: v for k, v in r.items() if k in keep},
                  "long": {k: v for k, v in r["long"].items() if k in keep},
                  "short": {k: v for k, v in r["short"].items() if k in keep}}
    return out


def evaluate(cid: str, px: dict, final: bool) -> dict:
    name, h, rule = CANDIDATES[cid]
    oc = outcomes_for(rule, h, px, final)
    rec = pool(oc, h)
    rec.pop("targets", None)
    rec["date_clustered"] = date_clustered_t(oc, h)
    rec["blocks"] = blocks(oc)
    rec["positive_blocks"] = int(sum(b["excess_sd"] > 0 for b in rec["blocks"]))
    rec["classes"] = by_class(oc, h)
    hit_ok = rec["hit"] > rec["base"]
    if final:
        rec["passes"] = bool(rec["excess_sd"] > 0 and hit_ok)
    else:
        rec["passes"] = bool(rec["t"] >= BAR_T and hit_ok and rec["positive_blocks"] >= 4
                             and rec["date_clustered"]["t_median"] >= BAR_T)
    rec["name"], rec["horizon"] = name, h
    return rec


def info(px: dict) -> dict:
    """For information only: other horizons, and inverse-variance sizing of a long hold."""
    out = {"horizons": {}, "sizing": {}}
    for cid, (_n, _h, rule) in CANDIDATES.items():
        for h in INFO_HORIZONS:
            oc = outcomes_for(rule, h, px, final=False)
            r = pool(oc, h)
            out["horizons"][f"{cid}@{h}"] = {"t": r["t"], "hit": r["hit"], "base": r["base"],
                                            "excess_bps": r["excess_bps"],
                                            "t_dates": date_clustered_t(oc, h)["t_median"]}
    per: dict = {}
    for t, p in px.items():
        r = np.log(p[p.index < HOLDOUT_FROM]).diff().dropna()
        var = r.rolling(21).var().shift(1)
        w = (var.expanding(252).median() / var).clip(upper=2.0)
        ok = w.notna()
        plain, scaled = r[ok], (w * r)[ok]
        if len(plain) < 252:
            continue
        sh = lambda x: float(x.mean() / x.std() * np.sqrt(252))   # noqa: E731
        per.setdefault(asset_class(t), []).append((t, sh(plain), sh(scaled), float(w[ok].mean())))
    for c, rows in per.items():
        out["sizing"][c] = {"targets": len(rows), "sharpe_long": float(np.mean([r[1] for r in rows])),
                            "sharpe_scaled": float(np.mean([r[2] for r in rows])),
                            "better_on": int(sum(r[2] > r[1] for r in rows)),
                            "mean_weight": float(np.mean([r[3] for r in rows]))}
    return out


def table(results: dict, final: bool) -> str:
    rows = ["| ID | Reading | h | Claims | Hit | Base | Excess (bps) | t (pool) | t (dates) | Blocks + | "
            + ("Holdout pass" if final else f"Clears bar (t ≥ {BAR_T})") + " |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cid, r in results.items():
        rows.append(f"| {cid} | {r['name']} | {r['horizon']} | {r['n_claims']:,} | {r['hit']:.1f}% | "
                    f"{r['base']:.1f}% | {r['excess_bps']:+.0f} | {r['t']:+.2f} | "
                    f"{r['date_clustered']['t_median']:+.2f} | {r['positive_blocks']}/{N_BLOCKS} | "
                    f"{'yes' if r['passes'] else 'no'} |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--final", choices=sorted(CANDIDATES))
    ap.add_argument("--out", default=os.path.join(ROOT, "studies", "results"))
    a = ap.parse_args()
    df = load_panel(a.panel)
    px = prices(df)
    through = pd.Timestamp(df["DATE"].max())
    if a.final:
        res = {a.final: evaluate(a.final, px, final=True)}
        extra = {}
    else:
        res = {cid: evaluate(cid, px, final=False) for cid in CANDIDATES}
        extra = info(px)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    base = os.path.join(a.out, f"{stamp}_trend" + (f"_final_{a.final}" if a.final else ""))
    with open(base + ".json", "w") as f:
        json.dump({"through": through, "holdout_from": HOLDOUT_FROM, "targets": sorted(px),
                   "results": res, "info": extra}, f, indent=1, default=_json)
    md = [f"# Trend study — {'holdout' if a.final else 'development sample'}, {stamp}", "",
          f"Panel through {through:%Y-%m-%d}; {len(px)} targets; holdout from {HOLDOUT_FROM:%Y-%m-%d} "
          + ("(graded here)." if a.final else "(not read)."), "", table(res, bool(a.final))]
    if extra:
        md += ["", "## For information only", "", "| Rule @ h | t (pool) | t (dates) | Hit | Base | Excess (bps) |",
               "|---|---|---|---|---|---|"]
        md += [f"| {k} | {v['t']:+.2f} | {v['t_dates']:+.2f} | {v['hit']:.1f}% | {v['base']:.1f}% | "
               f"{v['excess_bps']:+.0f} |" for k, v in extra["horizons"].items()]
        md += ["", "| Class | Targets | Sharpe, long | Sharpe, inverse-variance sized | Better on | Mean weight |",
               "|---|---|---|---|---|---|"]
        md += [f"| {c} | {v['targets']} | {v['sharpe_long']:.2f} | {v['sharpe_scaled']:.2f} | "
               f"{v['better_on']}/{v['targets']} | {v['mean_weight']:.2f} |" for c, v in extra["sizing"].items()]
        md += ["", "## By class (development; information only)", ""]
        for cid, r in res.items():
            md += [f"**{cid}**", "", "| Class | Side | Claims | Hit | Base | Excess (bps) | t |", "|---|---|---|---|---|---|---|"]
            for c, sides in r["classes"].items():
                for s, v in sides.items():
                    if v.get("n_claims"):
                        md.append(f"| {c} | {s} | {v['n_claims']:,} | {v['hit']:.1f}% | {v['base']:.1f}% | "
                                  f"{v['excess_bps']:+.0f} | {v['t']:+.2f} |")
            md.append("")
    with open(base + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
