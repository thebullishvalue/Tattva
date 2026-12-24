import sys, pickle, numpy as np, pandas as pd
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "studies")); PANEL = sys.argv[1]  # a pickled panel (studies/pooled_record.load_panel)
from trend_study import prices, HOLDOUT_FROM
from core.config import asset_class
df = pickle.load(open(PANEL, "rb"))
px = prices(df)
rng = np.random.default_rng(7)
rows, rets = [], {}
for t, p in px.items():
    p = p[p.index < HOLDOUT_FROM]
    r = np.log(p).diff().dropna()
    r = r[r != 0] if asset_class(t) != "crypto" else r            # stale prints (holidays) are not returns
    rv_b = r.rolling(21).std()                                     # trailing, known at t
    rv_f = r[::-1].rolling(21).std()[::-1].shift(-1)                # the next 21 returns
    ew = np.sqrt((r**2).ewm(alpha=0.06).mean())
    lr = np.sqrt((r**2).expanding(252).mean())
    d = pd.DataFrame({"f": np.log(rv_f), "b": np.log(rv_b), "e": np.log(ew), "u": np.log(lr)}).dropna()
    d = d[np.isfinite(d).all(axis=1)]
    sub = d.iloc[::21]
    r2 = lambda x: 1 - ((sub.f - sub[x])**2).sum() / ((sub.f - sub.f.mean())**2).sum()
    # forward 21-session return vs trailing vol: does risk pay more when it is high?
    fwd = r[::-1].rolling(21).sum()[::-1].shift(-1)
    j = pd.DataFrame({"fwd": fwd, "v": rv_b}).dropna().iloc[::21]
    q = j.v.rank(pct=True)
    hi, lo = j.fwd[q > 2/3], j.fwd[q < 1/3]
    sh_hi = hi.mean() / hi.std() * np.sqrt(12); sh_lo = lo.mean() / lo.std() * np.sqrt(12)
    var = r.rolling(21).var().shift(1)
    w = (var.expanding(252).median() / var).clip(upper=2.0)
    k = w.notna()
    plain, scaled = r[k], (w * r)[k]
    def sh(x): return x.mean() / x.std() * np.sqrt(252)
    def mdd(x): c = x.cumsum(); return float((c - c.cummax()).min())
    # stationary-ish block bootstrap of the Sharpe difference (63-session blocks)
    n, B, L = len(plain), 400, 63
    a, b = plain.to_numpy(), scaled.to_numpy()
    diffs = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, min(s + L, n)) for s in rng.integers(0, n - L, n // L + 1)])[:n]
        diffs.append(sh(pd.Series(b[idx])) - sh(pd.Series(a[idx])))
    half = len(plain) // 2
    rows.append(dict(t=t, cls=asset_class(t), r2_trail=r2("b"), r2_ewma=r2("e"), r2_uncond=r2("u"),
                     sh_plain=sh(plain), sh_sized=sh(scaled), gain=sh(scaled) - sh(plain),
                     gain_se=np.std(diffs), gain_h1=sh(scaled[:half]) - sh(plain[:half]),
                     gain_h2=sh(scaled[half:]) - sh(plain[half:]),
                     mdd_plain=mdd(plain), mdd_sized=mdd(scaled),
                     sh_hi_vol=sh_hi, sh_lo_vol=sh_lo))
R = pd.DataFrame(rows).set_index("t")
pd.set_option("display.width", 250)
print(R.round(2).to_string())
print("\nby class (means):"); print(R.groupby("cls")[["r2_trail","r2_ewma","r2_uncond","sh_plain","sh_sized","gain","gain_h1","gain_h2","mdd_plain","mdd_sized","sh_hi_vol","sh_lo_vol"]].mean().round(2).to_string())
print("\npooled gain mean %.3f; targets with gain>0: %d/%d; gain>2se: %d; gain<-2se: %d; both halves>0: %d" % (
    R.gain.mean(), (R.gain>0).sum(), len(R), (R.gain>2*R.gain_se).sum(), (R.gain<-2*R.gain_se).sum(), ((R.gain_h1>0)&(R.gain_h2>0)).sum()))
print("median R2: trailing %.2f, EWMA %.2f, unconditional %.2f" % (R.r2_trail.median(), R.r2_ewma.median(), R.r2_uncond.median()))
print("high-vol tercile Sharpe < low-vol tercile on %d/%d targets" % ((R.sh_hi_vol < R.sh_lo_vol).sum(), len(R)))
pass
