import sys, pickle, numpy as np, pandas as pd
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); PANEL = sys.argv[1]  # a pickled panel (studies/pooled_record.load_panel)
from trend_study import prices, outcomes_for, CANDIDATES
from candidates import c0_shipped
from convergence.intelligence import claim_outcomes
from core.config import asset_class, EXECUTION_LAG
from pooled_record import fit_fvo
df = pickle.load(open(PANEL, "rb"))
px = prices(df)
def c0_outcomes():
    cache = PANEL + ".c0_fvo.pkl"
    try: fv = pickle.load(open(cache, "rb"))
    except FileNotFoundError:
        today = pd.Timestamp(df["DATE"].max()); fv = {}
        for t in px:
            f, p, h = fit_fvo(df, t, today); fv[t] = (f, p); print("fit", t, flush=True)
        pickle.dump(fv, open(cache, "wb"))
    out = {}
    for t, (f, p) in fv.items():
        d = np.sign(-f.where(f.abs() >= 0.5, 0.0))
        o = claim_outcomes(d, f.notna(), p, 10)
        lp = np.log(p); o["sd"] = float((lp.shift(-(EXECUTION_LAG + 10)) - lp.shift(-EXECUTION_LAG)).std())
        out[t] = o
    return out
def implied(oc, h, side=None):
    res = {}
    groups = {}
    for t, o in oc.items(): groups.setdefault(asset_class(t), {})[t] = o
    groups["ALL"] = oc
    for c, g in groups.items():
        parts = [o[(o.direction > 0) if side == "long" else (o.direction < 0) if side == "short" else (o.direction != 0)] for o in g.values()]
        parts = [p.assign(z=p.ex / p.sd) for p in parts if len(p)]
        allz = pd.concat(parts)
        n_ind = sum(len(p) // h for p in parts)
        se_pool = allz.z.std(ddof=1) / np.sqrt(n_ind / 2.0)
        daily = allz.z.groupby(level=0).mean().sort_index()
        ses = []
        for off in range(h):
            x = daily.iloc[off::h]; ses.append(x.std(ddof=1) / np.sqrt(len(x)))
        se_date = float(np.median(ses))
        res[c] = dict(targets=len(parts), se_pool=se_pool, se_date=se_date, ratio=se_date / se_pool,
                      implied_discount=2 * (se_date / se_pool) ** 2,
                      t_pool=allz.z.mean() / se_pool, t_date=daily.mean() / se_date)
    return pd.DataFrame(res).T
pd.set_option("display.width", 200)
for cid in ("T1", "T2"):
    n, h, rule = CANDIDATES[cid]
    print(cid); print(implied(outcomes_for(rule, h, px, final=False), h).round(3).to_string())
oc = c0_outcomes()
for side in (None, "long", "short"):
    print("C0 shipped call, h=10, side", side or "all"); print(implied(oc, 10, side).round(3).to_string())
