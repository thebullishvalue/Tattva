"""
Tattva — Analog (Similar-Period) matcher: the Precedent base rate.
तत्त्व (Tattva) — "Principle / Essence"

ANALYTICS — covariance-aware historical analog matching (Mahalanobis under OAS
shrinkage, a Gaussian kernel on distance, a Theiler exclusion window), ported
from Arthagati's ``find_similar_periods`` and adapted to Tattva's state:

  • The state vector is what the SYSTEM measures each day (``engine.ts_data``):
    the valuation oscillator, Mūla's window breadth, stress, valuation
    confidence and the error-correction read, plus the target's own momentum
    and realised volatility.
  • Forward-return horizons are the fixed precedent term structure
    (``core.config.PRECEDENT_HORIZONS`` = 1/3/5/10/20/60d).

It answers an empirical, non-parametric question: "when the system's state
looked statistically like today, what did the target do next?" It is a base
rate CONDITIONED ON THE SYSTEM'S OWN STATE — it matches on Mūla's outputs, so
it is not independent of the model, and should not be described as such. What
it adds is a different method: no functional form, no fitted coefficients,
only what history did from comparable states. The live read and the
walk-forward that grades it run through one matcher (:func:`_match`), so the
skill shown on the Precedent page is the skill of the estimator the hero reads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from core.config import EXECUTION_LAG


# (Arthagati's blend of Mahalanobis, trajectory-cosine and recency scoring was
# re-tuned for Tattva on 2026-06-20 — 13 targets, non-overlapping OOS IC — and
# PURE Mahalanobis state-matching won: trajectory added nothing and recency
# degraded the recent regime. The other two terms are gone, not zero-weighted.)


# ════════════════════════════════════════════════════════════════════════════
# Core matcher — ported verbatim from Arthagati (arthagati.py)
# ════════════════════════════════════════════════════════════════════════════

def _ledoit_wolf_shrinkage(S: np.ndarray, n: int) -> np.ndarray:
    """Oracle Approximating Shrinkage estimator (Chen, Wiesel, Eldar & Hero
    2010, IEEE Trans. Signal Processing 58(10), eq. 23, with the O(1/p)
    ``2/p`` correction term omitted — negligible for large p, but that omission
    is what makes this match the reference OAS implementation used to verify
    it (``sklearn.covariance.OAS``: "The factor 2/p is omitted since it does
    not impact the value of the estimator for large p"). Verified to agree
    with ``sklearn.covariance.OAS`` to ~1e-16 on random SPD inputs, including
    the small p (3-4 feature) regime this module actually runs in.
    Σ* = ρ·F + (1−ρ)·S  where F = (tr(S)/p)·I  (scaled identity target).
    Returns the shrunk covariance matrix — always well-conditioned.

    (Name kept for import-site compatibility; this is OAS, not Ledoit & Wolf
    2004 — a related but distinct, non-OAS shrinkage intensity. The formula
    below was previously mis-transcribed: it had tr(S^2) - tr(S)^2/p in the
    NUMERATOR and (1-2/p)*(tr(S^2)) + tr(S)^2 arrangement swapped relative to
    the denominator, which under-shrinks exactly where shrinkage matters most
    — near-isotropic S, where the true rho should approach 1.)
    """
    p = S.shape[0]
    if p == 0 or n < 2:
        return S
    trace_S = np.trace(S)
    mu = trace_S / p                       # target = μ·I
    alpha = np.mean(S * S)                 # tr(S^2)/p^2 via the Frobenius-norm identity
    mu_sq = mu ** 2
    rho_num = alpha + mu_sq
    rho_den = (n + 1.0) * (alpha - mu_sq / p)
    rho = min(max(rho_num / rho_den, 0.0), 1.0) if rho_den != 0 else 1.0
    return (1.0 - rho) * S + rho * mu * np.eye(p)


def mahalanobis_distance_batch(features: np.ndarray, center: np.ndarray,
                               cov_matrix: np.ndarray) -> np.ndarray:
    """Mahalanobis distance: d_M = √((x−μ)ᵀ Σ⁻¹ (x−μ)).

    The CORRELATION matrix is shrunk (OAS), each feature first divided by its
    own standard deviation, so the distance does not depend on the units a
    feature is quoted in. Shrinking the raw covariance pulled every variance
    toward the average one, and the features' variances span ten orders of
    magnitude (breadth on ±100, realised volatility near 0.005): the pull was
    nothing to breadth and multiplied volatility's variance by 800 to 86,000,
    so the match ran on breadth and the oscillator and could not see momentum,
    volatility or reversion speed (audit, 28 Dec 2026).
    """
    sd = np.sqrt(np.clip(np.diag(cov_matrix), 0.0, None))
    sd = np.where(sd > 1e-12, sd, 1.0)
    diff = (features - center) / sd
    n_samples = features.shape[0]
    shrunk_cov = _ledoit_wolf_shrinkage(cov_matrix / np.outer(sd, sd), n_samples)
    try:
        cov_inv = np.linalg.inv(shrunk_cov)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(shrunk_cov)
    left = diff @ cov_inv
    d_sq = np.maximum(np.sum(left * diff, axis=1), 0)
    return np.sqrt(d_sq)


# (``cosine_similarity`` lived here — it served only the trajectory-cosine
# scoring term, which shipped at weight 0.0 and is gone with it.)


def select_analogs_theiler(
    scores: np.ndarray, top_n: int, gap: int,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy top-N selection under a Theiler exclusion window.

    Theiler (1986, Phys. Rev. A 34), adopted for analog/nearest-neighbor
    forecasting by Farmer & Sidorowich (1987, Phys. Rev. Lett. 59): candidates
    within `gap` rows of an already-accepted analog are excluded, so the
    returned indices are drawn from genuinely distinct episodes rather than a
    run of adjacent days whose rolling-window state (and h-day forward
    outcome) is nearly identical. Plain top-N-by-score (``argpartition`` /
    ``nlargest``) does not have this property and can return "top_n analogs"
    that are really 1-3 independent observations repeated.

    ``positions``: the TEMPORAL row position of each candidate (same length as
    ``scores``). Required when the candidate pool has been filtered (e.g. the
    engine warm-up rows removed) — array offsets then no longer measure time,
    and the exclusion window must be applied on the original row positions.
    Defaults to 0..n-1 (unfiltered pool: offset == time).

    Returns up to `top_n` integer offsets INTO ``scores``, best-first.
    """
    if positions is None:
        positions = np.arange(len(scores))
    order = np.argsort(scores)[::-1]
    times = np.asarray(positions, dtype=np.int64)[order]
    free = np.ones(len(order), dtype=bool)      # not within ``gap`` of an accepted analog
    accepted: list[int] = []
    i = 0
    while len(accepted) < top_n and i < len(order):
        i += int(np.argmax(free[i:]))           # the best candidate still free
        if not free[i]:
            break
        accepted.append(int(order[i]))
        free &= np.abs(times - times[i]) >= gap
        i += 1
    return np.array(accepted, dtype=np.int64)


# ════════════════════════════════════════════════════════════════════════════
# Tattva adaptation — feature vector from engine.ts_data
# ════════════════════════════════════════════════════════════════════════════

# (``_rolling_hurst`` lived here. It fed a "Hurst" matching feature that was
# effectively constant on a price series — see _build_feature_frame — and had no
# other caller. The DFA estimator went with it in 2.8.0: it read 0.99 on every
# target and fed nothing else.)


def _build_feature_frame(ts: pd.DataFrame, mom_window: int) -> tuple[pd.DataFrame, list[str]]:
    """Assemble the per-day analog state matrix from Tattva's engine.ts_data.

    "Similar" means similar in the state the SYSTEM measures, so the feature set
    tracks what the engines publish (availability-guarded throughout):
      • Momentum     — trailing ``mom_window``-day log-return of the target Price
      • Realized Vol — rolling σ of daily log-returns over ``mom_window``
      • NetBreadth   — Mūla's WINDOW breadth: the share of its lookback
                       windows reading the gap cheap minus the share reading it
                       rich (``OversoldBreadth − OverboughtBreadth``). Not
                       Swayam's view breadth — that is not in ``ts_data``
      • FVO          — the valuation oscillator: how rich or cheap the target is
                       versus the level the global cross-section implies, in units
                       of the engine's own predictive SD
      • Stress       — where global realised volatility sits in its own history
                       [0,1]. The same mispricing in a crisis and in a calm tape
                       are not the same state, and nothing else here carries that
      • Confidence   — the engine's own gate on whether the valuation is worth
                       acting on (price-side reversion evidence x cross-sectional
                       agreement, geometric mean). Distinguishes a -2 sigma gap
                       the cross-section agrees about from one it is split on

    FVO is the addition that matters. The matcher previously read only price
    dynamics and breadth, so it would happily call two dates analogous while the
    asset was two standard deviations rich on one and two cheap on the other —
    which is the single most decision-relevant difference the system computes.
    It is a standardised quantity by construction (a z-score against the
    engine's own uncertainty), so it needs no rescaling to sit alongside the
    others under a Mahalanobis metric.

    Deliberately NOT matched on, each for a measured reason (Gold, 1354 valued
    rows) — because a Mahalanobis metric pays for every column in covariance
    estimation noise, so a feature has to earn its dimension:

      • GapPercentile — r = +0.94 with FVO. The same information twice, which
        does not add a dimension so much as double-weight an existing one.
      • MRProb        — already inside Confidence (with cross-sectional
        agreement); matching it separately would spend a dimension on half of
        a feature that is already there.
      • ExplainedVar / KFactors — cv 0.10 and 13 distinct values. Properties of
        the factor model's internal state, not of the market's.
      • Rolling DFA Hurst — dropped outright. The DFA estimator
        saturated near its 0.99 clip for anything close to a random walk, so
        across a price series it was very nearly a constant too.
      • AvgZ — dropped from MATCHING by the tuning study (10d recent IC
        -0.010 → +0.034 without it), but still carried for display.

    Returns ``(frame, feature_cols)`` where ``frame`` carries the feature columns
    plus ``Price`` and ``Date`` (forward returns and recency are derived from these).
    """
    if ts is None or ts.empty or "Price" not in ts.columns:
        return pd.DataFrame(), []

    df = ts.reset_index(drop=True).copy()
    price = pd.to_numeric(df["Price"], errors="coerce").to_numpy(dtype=np.float64)
    # What the engine PUBLISHED on each row. ``Valid`` is False through the
    # burn-in AND on a forming (provisional) session, but the provisional one
    # is published — it is the row the hero's claim is made from — so the
    # feature masks below keep it, while the candidate POOL (``ValidRow``)
    # keeps only settled rows. Masking the provisional row too used to blank
    # today's FVO, stress and confidence, which the matcher then filled with
    # 0.0: on any intraday run, Precedent matched a "fairly valued, calmest
    # ever" state that did not exist.
    if "Valid" in df.columns:
        published = df["Valid"].astype(bool).to_numpy()
        if "Provisional" in df.columns:
            published = published | df["Provisional"].fillna(False).astype(bool).to_numpy()
    else:
        published = np.ones(len(df), dtype=bool)
    log_ret = pd.Series(np.log(np.where(price > 0, price, np.nan))).diff()

    feat = pd.DataFrame(index=df.index)
    feat["Momentum"] = log_ret.rolling(mom_window, min_periods=mom_window).sum()
    feat["RealizedVol"] = log_ret.rolling(mom_window, min_periods=mom_window).std()

    if {"OversoldBreadth", "OverboughtBreadth"}.issubset(df.columns):
        feat["NetBreadth"] = (pd.to_numeric(df["OversoldBreadth"], errors="coerce")
                              - pd.to_numeric(df["OverboughtBreadth"], errors="coerce"))
        # The engine's own burn-in (no published valuation yet) reads
        # OversoldBreadth ==
        # OverboughtBreadth == 0, so NetBreadth would otherwise be a fabricated
        # 0.0 "neutral" reading rather than genuinely missing. Force it to NaN
        # there so the analog historical pool excludes the warm-up (median-fill
        # in find_similar_periods then treats it as missing, matching every
        # other NaN-guarded consumer of this engine output).
        feat.loc[~published, "NetBreadth"] = np.nan
    # The FVO oscillator — the valuation state. Masked to published rows for
    # the same reason NetBreadth is: the engine's burn-in carries no valuation,
    # and a fabricated 0.0 there would read as "fairly valued" rather than as
    # "not yet valued".
    if "FVO" in df.columns:
        _fvo = pd.to_numeric(df["FVO"], errors="coerce").where(published)
        feat["FVO"] = _fvo.to_numpy(dtype=np.float64)

    # Regime context + valuation trustworthiness. Both are already [0,1] and
    # both are masked to published rows, for the same reason FVO is: the
    # burn-in carries no valuation, and a fabricated 0.0 would read as
    # "calm, and certain about it".
    for _src, _dst in (("Stress", "Stress"), ("Confidence", "Confidence")):
        if _src in df.columns:
            _c = pd.to_numeric(df[_src], errors="coerce").where(published)
            feat[_dst] = _c.to_numpy(dtype=np.float64)

    # ── V2 engine state (MŪLA), availability-guarded ───────────────────
    # Appended only when the columns exist (i.e. the run used the MŪLA
    # valuation core), so a legacy ts_data produces the exact legacy set.
    #   ExpertW   — MŪLA's pooled weight on every valuation-containing
    #               design (WValuation + WFull — the same "valuation-led"
    #               total the hero's reversion gate reads): distinguishes "2σ
    #               rich AND the ECM agrees it pays to fade" from "2σ rich
    #               while momentum owns this tape"
    #   GapSpeed  — the ECM's price-side reversion speed κ̂: fast-κ gaps are
    #               states whose analogs resolve quickly; slow-κ ones are not
    #               the same state even at identical FVO
    if "WValuation" in df.columns:
        _ew = pd.to_numeric(df["WValuation"], errors="coerce")
        if "WFull" in df.columns:
            _ew = _ew + pd.to_numeric(df["WFull"], errors="coerce").fillna(0.0)
        feat["ExpertW"] = _ew.where(published).to_numpy(dtype=np.float64)
    if "MulaKappa" in df.columns:
        feat["GapSpeed"] = (pd.to_numeric(df["MulaKappa"], errors="coerce")
                            .where(published).to_numpy(dtype=np.float64))

    feature_cols = [c for c in ("Momentum", "RealizedVol", "NetBreadth", "FVO",
                                "Stress", "Confidence", "ExpertW", "GapSpeed")
                    if c in feat.columns]
    feat["Price"] = price
    feat["Date"] = df["Date"].to_numpy() if "Date" in df.columns else df.index.to_numpy()
    # Carried DISPLAY-ONLY columns (not in feature_cols, never matched on):
    #   • AvgZ — the engine's extension z-score at the analog's date. It was
    #     dropped from the MATCHING feature set in the 2.2 re-tune, but the
    #     Precedent tab's analog cards still display "Extension (Z)" and key
    #     their tier badge/color off it; without carrying it, every card
    #     silently read the dict default 0.0 → permanently "Neutral" badges
    #     (round-2 audit finding M1).
    #   • ValidRow — the engine's Valid flag (False through the burn-in).
    #     Lets find_similar_periods exclude rows whose NetBreadth
    #     would be median-filled fabrication from the candidate pool (M2).
    if "AvgZ" in df.columns:
        feat["AvgZ"] = pd.to_numeric(df["AvgZ"], errors="coerce").to_numpy(dtype=np.float64)
    if "Valid" in df.columns:
        feat["ValidRow"] = df["Valid"].astype(bool).to_numpy()
    feat["Published"] = published
    return feat, feature_cols


#: Effective sample size below which the base rate is not reported as a rate.
#: Kish ESS, not a raw count — ten analogs of which one carries most of the
#: weight is not ten observations, and reporting "70% positive, n=10" for it
#: would be the single most misleading thing this module could say.
#:
#: ONE number for every reader. The hero's precedent gate used to require 8
#: effective analogs while this module called 4 "usable", so the Precedent page
#: could print a full-colour base rate the hero had just called "too few to
#: read". 8 — below it, a "% positive" is a handful of coin flips. The hero
#: imports this constant and reads ``usable`` rather than re-deciding.
MIN_EFFECTIVE_N = 8.0

#: Kernel bandwidth as a fraction of the pool's own median distance. Weights
#: fall to ~0.6 at the median distance and ~0.1 at twice it, so "similar"
#: is defined relative to how similar things ever get for this instrument
#: rather than by an absolute Mahalanobis number that means different things
#: on different targets.
#:
#: Half the median rather than the whole of it: at h = median, the analogs that
#: survive Theiler selection all sit far inside one bandwidth and receive
#: near-identical weights, which defeats the point — the kernel has to
#: discriminate ACROSS the accepted set, not merely between it and the bulk of
#: history it already beat.
KERNEL_BANDWIDTH = 0.5

#: Tail probability at which a state is declared to have no precedent.
#:
#: The test is on the CHI-SQUARE scale, not a ratio to the pool. Under a
#: Mahalanobis metric a point drawn from the same distribution has d^2 ~ chi2
#: with df = number of features, so "is the nearest analog implausibly far?"
#: has a calibrated answer that does not move with today's own position.
#:
#: That last property is the whole reason for it. The obvious test — nearest
#: distance versus the median distance from today to history — cannot work:
#: when today is extreme, EVERY distance inflates, the median inflates with
#: them, and the ratio stays small however unprecedented the state is. It was
#: implemented that way first and silently passed a synthetic state sitting 19
#: Mahalanobis units from anything in the record.
UNPRECEDENTED_P = 0.999

#: Points by which the analogs' share that rose must differ from the drift
#: share for a window to count in the calibration split.
CALIB_BAND = 10.0


def _match(
    pool_F: np.ndarray,
    current: np.ndarray,
    pool_pos: np.ndarray,
    *,
    gap: int,
    top_n: int,
    bandwidth: float = KERNEL_BANDWIDTH,
) -> dict | None:
    """The one analog estimator: distance, kernel weights, Theiler selection.

    ``pool_F`` is the candidate states (rows) × features, ``current`` the state
    to match, ``pool_pos`` each candidate's TEMPORAL row position (the Theiler
    window is applied in time, not in array offsets). Missing values are filled
    with the POOL's own column medians — the candidate's and the current
    state's alike; filling the current state with 0.0 instead (as the live
    matcher did) put a reading that never existed at the centre of the match.

    Returns ``{"accepted", "weights", "distance", "median_distance",
    "nearest", "unprecedented"}`` (``accepted`` = offsets into the pool,
    best-first) or ``None`` when no finite distance exists. Used by both
    :func:`find_similar_periods` (the live base rate) and
    :func:`analog_prediction_series` (its walk-forward), so the skill the
    Precedent page reports is the skill of the estimator the hero reads.
    """
    Fp = np.array(pool_F, dtype=np.float64, copy=True)
    cur = np.array(current, dtype=np.float64, copy=True)
    for j in range(Fp.shape[1]):
        col = Fp[:, j]
        ok = np.isfinite(col)
        med = float(np.median(col[ok])) if ok.any() else 0.0
        col[~ok] = med
        if not np.isfinite(cur[j]):
            cur[j] = med
    cov = np.cov(Fp, rowvar=False)
    if cov.ndim < 2:
        cov = np.array([[max(float(cov), 1e-6)]])
    dist = mahalanobis_distance_batch(Fp, cur, cov)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    finite = dist[np.isfinite(dist)]
    if not len(finite):
        return None
    med_d = float(np.median(finite))
    h = max(float(bandwidth) * med_d, 1e-9)
    weights = np.exp(-0.5 * (dist / h) ** 2)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    # Is even the closest historical state implausibly far? Calibrated against
    # chi2(df = n features): the verdict is about today's position in the
    # historical DISTRIBUTION, not relative to its own distance spread.
    nearest = float(np.min(dist))
    crit = float(chi2.ppf(UNPRECEDENTED_P, df=max(1, Fp.shape[1])))
    accepted = select_analogs_theiler(weights, int(top_n), int(gap), positions=pool_pos)
    return {"accepted": accepted, "weights": weights, "distance": dist,
            "median_distance": med_d, "nearest": nearest,
            "unprecedented": bool(nearest ** 2 > crit)}


def _current_position(feat: pd.DataFrame) -> int:
    """Row of the state to match: the newest one the engine PUBLISHED.

    That is the row the hero's claim is made from. When the newest session is
    withheld (an incomplete fetch on a closed session), its valuation features
    are NaN, and matching it would be matching a state the system declined to
    publish — so the base rate is read for the same session the claim is.
    """
    if "Published" in feat.columns and "FVO" in feat.columns:
        ok = feat["Published"].to_numpy(dtype=bool) & np.isfinite(feat["FVO"].to_numpy(dtype=np.float64))
        if ok.any():
            return int(np.flatnonzero(ok)[-1])
    return len(feat) - 1


def _forward_pct(price: np.ndarray, pos: np.ndarray, h: int, lag: int) -> np.ndarray:
    """``h``-session return (%) entered at the close after each position; NaN when open."""
    pos = np.asarray(pos, dtype=np.int64)
    out = np.full(len(pos), np.nan)
    ok = pos + lag + h < len(price)
    ent, tgt = pos[ok] + lag, pos[ok] + lag + h
    with np.errstate(invalid="ignore", divide="ignore"):
        out[ok] = np.where(price[ent] > 0, (price[tgt] / price[ent] - 1.0) * 100.0, np.nan)
    return out


def pool_drift(price: np.ndarray, pool_pos: np.ndarray, hold_horizons, lag: int = EXECUTION_LAG) -> dict:
    """The target's own drift over the SAME settled pool the analogs come from.

    ``{h: {"positive_pct", "median", "n"}}`` — the share of every settled
    ``h``-session window that rose, and its median return. This is the number
    a base rate has to be read against. Audited Dec 2026 on 28 targets: the
    share of analogs that rose carries no information beyond it — when the
    analogs said 25% rose, 57.7% did; when they said 88%, 53.5% did; the
    outcome sat at the target's own drift (~56%) whatever the analogs said.
    """
    out = {}
    for h in hold_horizons:
        v = _forward_pct(price, pool_pos, int(h), lag)
        v = v[np.isfinite(v)]
        out[int(h)] = ({"positive_pct": float((v > 0).mean() * 100.0), "median": float(np.median(v)),
                        "n": int(len(v))} if len(v) else {"positive_pct": float("nan"),
                                                           "median": float("nan"), "n": 0})
    return out


def find_similar_periods(
    ts: pd.DataFrame,
    target_col: str,
    hold_horizons: tuple[int, ...] = (1, 3, 5, 10, 20, 60),
    *,
    mom_window: int = 20,
    top_n: int = 40,
    bandwidth: float = KERNEL_BANDWIDTH,
) -> list[dict]:
    """Find historical states resembling today's, weighted by how close they are.

    Every returned analog carries a ``weight`` in (0, 1] from a Gaussian kernel
    on its Mahalanobis distance. This replaces a hard top-N cut, and the
    difference is not cosmetic: under a top-N the tenth-nearest analog counted
    exactly as much as the nearest, so a state with two genuine precedents and
    eight loose ones reported a ten-observation base rate that was mostly noise
    from the eight. The kernel lets the data say how many precedents there
    really are, and :func:`summarize_forward` reports that as an effective
    sample size.

    ``top_n`` bounds how many distinct episodes are returned, and it defaults
    high (40) on purpose: the base rate should be computed over as many genuine
    precedents as the kernel finds material, and the DISPLAY should then show
    the closest handful of those. Truncating at ten before summarising would
    make the effective sample size meaningless — the ten nearest analogs are
    near-equally weighted by construction, so n_eff would read ~10 no matter
    how thin the real evidence was. The caller slices for the cards.

    Candidates are drawn from settled, genuinely-valued history only (burn-in
    and provisional rows excluded), exclude the tail whose forward window has
    not closed, and are selected under a Theiler window so each is a distinct
    episode rather than ten adjacent days of one. The state matched is the
    newest PUBLISHED session (see :func:`_current_position`); every analog
    carries its date as ``_asof``.
    """
    feat, feature_cols = _build_feature_frame(ts, mom_window)
    if feat.empty or len(feature_cols) < 2:
        return []

    n = len(feat)
    lag = int(EXECUTION_LAG)
    purge = (int(max(hold_horizons)) if hold_horizons else 20) + lag
    # Exclude the tail: those rows have no realized forward path yet. The
    # frame keeps its RangeIndex labels, so `historical.index` remains the
    # TEMPORAL row position — the forward-return lookups and the Theiler gap
    # below both rely on that.
    historical = feat.iloc[:n - purge].copy()
    if "ValidRow" in historical.columns:
        historical = historical[historical["ValidRow"]]
    if len(historical) < 30:
        return []

    cur_pos = _current_position(feat)
    gap = max(int(mom_window), purge)
    m = _match(historical[feature_cols].to_numpy(dtype=np.float64),
               feat.iloc[cur_pos][feature_cols].to_numpy(dtype=np.float64),
               historical.index.to_numpy(), gap=gap, top_n=top_n, bandwidth=bandwidth)
    if m is None:
        return []
    historical["similarity"] = m["weights"]
    historical["distance"] = m["distance"]

    price_all = feat["Price"].to_numpy(dtype=np.float64)
    asof = feat["Date"].iloc[cur_pos]
    base = pool_drift(price_all, historical.index.to_numpy(), hold_horizons, lag)
    results: list[dict] = []

    def _num(r, key, default=0.0):
        v = r.get(key)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return default
        return v if np.isfinite(v) else default

    for j in m["accepted"]:
        row = historical.iloc[int(j)]
        pos = int(historical.index[int(j)])
        fwd: dict[int, float | None] = {}
        for hh in hold_horizons:
            hh = int(hh)
            ent, tgt = pos + lag, pos + lag + hh     # entered at the next close
            if tgt < len(price_all) and price_all[ent] > 0 and np.isfinite(price_all[tgt]):
                fwd[hh] = float((price_all[tgt] / price_all[ent] - 1.0) * 100.0)
            else:
                fwd[hh] = None
        d = row["Date"]
        price_at = float(row["Price"]) if row["Price"] and row["Price"] > 0 else None
        results.append({
            "date": (pd.Timestamp(d).strftime("%Y-%m-%d")
                     if not isinstance(d, (int, np.integer)) else str(d)),
            "similarity": float(row["similarity"]),
            "distance": float(row["distance"]),
            "price": price_at or 0.0,
            "momentum": _num(row, "Momentum", 0.0) * 100,
            "realized_vol": _num(row, "RealizedVol", 0.0) * 100,
            "avgz": _num(row, "AvgZ", 0.0),
            "net_breadth": _num(row, "NetBreadth", 0.0),
            "fvo": _num(row, "FVO", 0.0),
            "stress": _num(row, "Stress", 0.5),
            "confidence": _num(row, "Confidence", 0.0),
            "fwd": {int(hh): fwd[int(hh)] for hh in hold_horizons},
            # Pool-level context, identical on every returned analog — carried
            # here so summarize_forward needs no second pass over the pool.
            "_pool_median_distance": m["median_distance"],
            "_unprecedented": m["unprecedented"],
            "_nearest_distance": m["nearest"],
            "_base": base,
            "_asof": (pd.Timestamp(asof).strftime("%Y-%m-%d")
                      if not isinstance(asof, (int, np.integer)) else str(asof)),
        })
    return results


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile — the median/IQR of a kernel-weighted analog set."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float("nan")
    cutoff = q * cw[-1]
    return float(v[np.searchsorted(cw, cutoff)])


def summarize_forward(periods: list[dict], hold_horizons: tuple[int, ...]) -> dict[int, dict]:
    """Kernel-weighted forward-return base rate, with its own uncertainty.

    Per horizon: ``{median, positive_pct, n, n_eff, p25, p75, usable, note,
    base_positive_pct, base_median, excess_positive, excess_median}``.

      • ``base_*`` are the target's own drift over the same settled pool
        (:func:`pool_drift`); ``excess_*`` the base rate minus it. A "68% rose"
        on an instrument whose every window rose 65% of the time is drift,
        not precedent.

      • ``median`` / ``positive_pct`` are WEIGHTED by analog closeness, so a
        near-exact precedent counts for more than a loose one.
      • ``n_eff`` is the Kish effective sample size of those weights. It is the
        number to read, not ``n``: they are equal only when every analog is
        equally close, and they diverge exactly when the base rate is being
        carried by one or two episodes.
      • ``p25`` / ``p75`` bound the outcomes. A base rate whose analogs
        disagree violently is not the same evidence as one whose analogs
        agree, and a bare median cannot tell them apart.
      • ``usable`` is False when the effective sample is too thin or the
        current state has no genuine precedent, with ``note`` saying which.
        "There is no precedent for this" is a real finding; manufacturing a
        percentage from the ten least-dissimilar days in the record is not.
    """
    out: dict[int, dict] = {}
    if not periods:
        return out
    unprecedented = bool(periods[0].get("_unprecedented", False))
    base_all = periods[0].get("_base") or {}

    for h in hold_horizons:
        h = int(h)
        pairs = [(p["fwd"].get(h), float(p.get("similarity", 0.0))) for p in periods]
        pairs = [(v, w) for v, w in pairs if v is not None and np.isfinite(v) and w > 0]
        if not pairs:
            continue
        vals = np.array([v for v, _ in pairs], dtype=np.float64)
        wts = np.array([w for _, w in pairs], dtype=np.float64)
        wsum = float(wts.sum())
        n_eff = float(wsum ** 2 / max(float((wts ** 2).sum()), 1e-12))

        pos_pct = float((wts[vals > 0].sum() / wsum) * 100.0) if wsum > 0 else 0.0
        usable = (n_eff >= MIN_EFFECTIVE_N) and not unprecedented
        note = ""
        if unprecedented:
            note = "No close precedent — the current state is unlike anything in the record."
        elif n_eff < MIN_EFFECTIVE_N:
            note = (f"Effective sample {n_eff:.1f} (of {len(vals)} analogs) — "
                    "too concentrated on one episode to read as a base rate.")

        b = base_all.get(h) or {}
        b_pos, b_med = b.get("positive_pct", float("nan")), b.get("median", float("nan"))
        med = _weighted_quantile(vals, wts, 0.50)
        out[h] = {
            "median": med,
            "p25": _weighted_quantile(vals, wts, 0.25),
            "p75": _weighted_quantile(vals, wts, 0.75),
            "positive_pct": pos_pct,
            # The target's own drift over the same pool, and the base rate
            # relative to it — the only form in which a base rate says anything
            # about THIS state rather than about the instrument's trend.
            "base_positive_pct": float(b_pos),
            "base_median": float(b_med),
            "excess_positive": float(pos_pct - b_pos) if np.isfinite(b_pos) else float("nan"),
            "excess_median": float(med - b_med) if np.isfinite(b_med) else float("nan"),
            "n": len(vals),
            "n_eff": n_eff,
            "usable": usable,
            "note": note,
        }
    return out


def analog_prediction_series(
    ts: pd.DataFrame,
    target_col: str,
    hold_horizon: int,
    *,
    mom_window: int = 20,
    top_n: int = 40,
    step: int | None = None,
    gap: int | None = None,
    purge: int | None = None,
    bandwidth: float = KERNEL_BANDWIDTH,
) -> pd.DataFrame:
    """What the matcher would have said at each past as-of date, using only
    what was known then — the walk-forward of the LIVE estimator.

    At each as-of position ``t`` (strided every ``step`` rows, default =
    ``hold_horizon`` so consecutive evaluations are NON-overlapping):
      • the candidate pool is settled rows with ``p + H <= t`` — every
        analog's forward window has closed by ``t``, so no prediction peeks at
        an unrealized outcome;
      • matching is :func:`_match` — the same kernel weights, Theiler window
        and pool-median imputation as :func:`find_similar_periods`, which this
        used to differ from on four counts (a linear ``1 - d/dmax``
        similarity, top 10 instead of 40, an unweighted median, a per-horizon
        Theiler gap). The skill printed beside a base rate has to be the skill
        of that base rate's estimator;
      • ``gap`` defaults to ``max(mom_window, H)`` and ``purge``, how many of the
        newest rows are left out of the pool, to ``H + lag``; the live matcher
        uses ``max(precedent horizons) + lag`` for both, and
        :func:`analog_skill_by_horizon` passes it. (Until 3.21.0 the graded
        matcher could pick states eleven sessions old, which the live one never
        can: at 10 sessions its pool ran 50 sessions nearer to the day matched.)

    Columns: ``Date``; ``Predicted`` — the kernel-weighted median +H return
    (%); ``PositivePct`` — the kernel-weighted share of analogs that rose (the
    number the hero's precedent gate reads); ``DriftPct`` / ``DriftMedian`` —
    the share of ALL settled +H windows in the same pool that rose, and their
    median (the target's own drift, known at the as-of date); ``Realized`` —
    the actual +H return (%; NaN while its window is open). The final row is always the
    latest published as-of date, appended off-stride if needed, so the series
    ends at the prediction the Precedent page shows.
    """
    feat, feature_cols = _build_feature_frame(ts, mom_window)
    if feat.empty or len(feature_cols) < 2:
        return pd.DataFrame(columns=["Date", "Predicted", "PositivePct", "DriftPct", "DriftMedian",
                                     "Realized"])

    H = int(hold_horizon)
    lag = int(EXECUTION_LAG)
    step = int(step) if step else H
    gap = int(gap) if gap else max(int(mom_window), H, 1)
    purge = max(int(purge or 0), H + lag)
    n = len(feat)
    F_all = feat[feature_cols].to_numpy(dtype=np.float64)
    price = feat["Price"].to_numpy(dtype=np.float64)
    dates = feat["Date"].to_numpy()
    valid_row = (feat["ValidRow"].to_numpy(dtype=bool)
                 if "ValidRow" in feat.columns else np.ones(n, dtype=bool))
    published = (feat["Published"].to_numpy(dtype=bool)
                 if "Published" in feat.columns else valid_row)

    start = max(mom_window + 30, H + 30)
    as_of_grid = list(range(start, n, step))
    last = _current_position(feat)
    if last >= start and (not as_of_grid or as_of_grid[-1] != last):
        as_of_grid = [t for t in as_of_grid if t < last] + [last]

    fwd_all = _forward_pct(price, np.arange(n), H, lag)
    rows: list[dict] = []
    for t in as_of_grid:
        if not published[t]:
            continue                       # nothing was published for this state
        pool_end = t + 1 - purge           # outcomes completed by t (p + lag + H <= t)
        if pool_end < 30:
            continue
        pool_pos = np.flatnonzero(valid_row[:pool_end])
        if len(pool_pos) < 30:
            continue
        m = _match(F_all[pool_pos], F_all[t], pool_pos, gap=gap, top_n=top_n,
                   bandwidth=bandwidth)
        if m is None:
            continue
        sel = m["accepted"]
        pos = pool_pos[sel]
        w = m["weights"][sel]
        ok = (price[pos] > 0) & (w > 0)
        if not ok.any():
            continue
        ok &= price[np.minimum(pos + lag, n - 1)] > 0
        if not ok.any():
            continue
        fwd = (price[pos[ok] + lag + H] / price[pos[ok] + lag] - 1.0) * 100.0
        wk = w[ok]
        realized = ((price[t + lag + H] / price[t + lag] - 1) * 100.0
                    if (t + lag + H < n and price[t + lag] > 0) else np.nan)
        drift = fwd_all[pool_pos]
        drift = drift[np.isfinite(drift)]
        rows.append({
            "Date": pd.Timestamp(dates[t]) if not isinstance(dates[t], (int, np.integer)) else dates[t],
            "Predicted": _weighted_quantile(fwd, wk, 0.50),
            "PositivePct": float(wk[fwd > 0].sum() / wk.sum() * 100.0),
            "DriftPct": float((drift > 0).mean() * 100.0) if len(drift) else np.nan,
            "DriftMedian": float(np.median(drift)) if len(drift) else np.nan,
            "Realized": float(realized) if np.isfinite(realized) else np.nan,
        })

    return pd.DataFrame(rows, columns=["Date", "Predicted", "PositivePct", "DriftPct", "DriftMedian",
                                       "Realized"])


def analog_skill_by_horizon(
    ts: pd.DataFrame,
    target_col: str,
    hold_horizons: tuple[int, ...],
    *,
    mom_window: int = 20,
    top_n: int = 40,
    min_windows: int = 10,
    only: tuple[int, ...] | None = None,
) -> dict[int, dict]:
    """Walk-forward analog SKILL at every hold horizon — the term structure the
    Precedent page plots, so the read isn't pinned to a single horizon.

    For each ``H`` runs :func:`analog_prediction_series` with the LIVE
    matcher's Theiler gap and pool (``max(hold_horizons) + lag``) and scores
    its completed, non-overlapping windows:

      ``ic``     — Spearman rank IC of the predicted median vs realized +H,
      ``ic_pos`` — the same for ``PositivePct − 50`` (the precedent gate's
                   directional read),
      ``hit``    — directional hit rate of the analogs' majority (share that
                   rose ≥ 50% → up), in [0, 100], on windows where price moved,
      ``base``   — the hit rate of assuming the target's own past drift
                   (the direction most of the pool's +H windows took, known at
                   the time), scored like ``hit`` on windows where price moved,
      ``edge`` / ``edge_se`` / ``edge_t`` — ``hit − base``, paired window by
                   window, with its standard error and t,
      ``majority`` — the majority direction of the same windows (hindsight;
                   context only),
      ``calib``  — on windows where the analogs' share that rose sat at least
                   ``CALIB_BAND`` points above / below the drift share: how
                   many, what they said, the drift, and what share rose,
      ``n``      — completed windows; ``pval`` — two-sided p of ``ic``;
      ``df``     — the predicted/realized frame.

    ``only`` restricts which horizons are walked (the Theiler gap still comes
    from the full ``hold_horizons``, so the estimator is the live one).

    Statistics are ``nan`` until ``min_windows`` windows have completed, so a
    horizon with too little realized history reads as "no estimate".
    Horizons that yield an empty walk-forward are omitted.
    """
    from scipy.stats import spearmanr as _spearmanr

    out: dict[int, dict] = {}
    purge = (int(max(hold_horizons)) if hold_horizons else 20) + int(EXECUTION_LAG)
    gap = max(int(mom_window), purge)
    for h in (only if only is not None else hold_horizons):
        H = int(h)
        df = analog_prediction_series(
            ts, target_col, H, mom_window=mom_window, top_n=top_n, gap=gap, purge=purge,
        )
        if df.empty:
            continue
        pred = df["Predicted"].to_numpy(dtype=np.float64)
        ppos = df["PositivePct"].to_numpy(dtype=np.float64) - 50.0
        dpos = df["DriftPct"].to_numpy(dtype=np.float64)
        real = df["Realized"].to_numpy(dtype=np.float64)
        # Scored on windows where price moved: a flat window has no direction
        # to call, and on stale-print series (Cotton, FX at 1d) they are
        # common enough to decide a hit rate on their own.
        done = np.isfinite(real) & (real != 0) & np.isfinite(pred) & np.isfinite(dpos)
        n_done = int(done.sum())
        rec = {k: float("nan") for k in ("ic", "ic_pos", "hit", "pval", "base", "edge", "edge_se",
                                          "edge_t", "majority")}
        calib: dict = {}
        if n_done >= int(min_windows):
            _ic, _pv = _spearmanr(pred[done], real[done])
            rec["ic"] = float(_ic) if np.isfinite(_ic) else float("nan")
            rec["pval"] = float(_pv) if np.isfinite(_pv) else float("nan")
            _icp, _ = _spearmanr(ppos[done], real[done])
            rec["ic_pos"] = float(_icp) if np.isfinite(_icp) else float("nan")
            # Both sides call direction the same way: the majority of their
            # windows (share that rose ≥ 50% → up). For the matcher that is
            # ``PositivePct``, the number the Read and the page show; its
            # median is often exactly 0 on stale-print series and would never
            # score.
            m_dir = np.where(ppos[done] >= 0.0, 1.0, -1.0)
            right = (m_dir == np.sign(real[done])).astype(float)
            rec["hit"] = float(right.mean() * 100.0)

            # THE HIT RATE'S OWN NULL is the target's drift, known at the time.
            #
            # ``base`` is the hit rate of a forecaster that ignores the state
            # and calls the direction the target's past windows mostly took —
            # what anyone could have said without the matcher. ``edge`` is the
            # matcher's hit rate minus it, PAIRED window by window, with its
            # standard error; the matcher is shown as skilled only at
            # ``edge_t`` ≥ 2. (The comparator used to be the majority
            # direction of the same windows — a hindsight number no forecaster
            # could have used, and an edge > 0 by any margin counted as
            # skill.) Audited Dec 2026, 28 targets at 10 sessions: matcher
            # 52.4%, drift 54.5%; no target beats drift by 2 SE and six lose
            # to it. Over all 168 target × horizon cells, 3 beat it (chance
            # level) and 39 lose to it, mostly equity indices.
            # Drift's call: the direction the pool's past windows mostly took
            # (never "flat" — a zero median would never score and flatter the
            # matcher on exactly those stale series).
            drift_dir = np.where(dpos[done] >= 50.0, 1.0, -1.0)
            drift_right = (drift_dir == np.sign(real[done])).astype(float)
            d = right - drift_right
            rec["base"] = float(drift_right.mean() * 100.0)
            rec["edge"] = float(d.mean() * 100.0)
            sd = float(d.std(ddof=1)) if n_done > 1 else float("nan")
            rec["edge_se"] = float(sd / np.sqrt(n_done) * 100.0) if np.isfinite(sd) else float("nan")
            rec["edge_t"] = (float(rec["edge"] / rec["edge_se"])
                             if np.isfinite(rec["edge_se"]) and rec["edge_se"] > 0 else float("nan"))
            up = float(np.mean(real[done] > 0))
            rec["majority"] = float(max(up, 1.0 - up) * 100.0)

            # Calibration on this target: when the analogs leaned clearly away
            # from drift, did outcomes follow them? ``said`` is the share of
            # analogs that rose, ``drift`` the target's own share, ``rose``
            # what happened.
            exc = (df["PositivePct"].to_numpy(dtype=np.float64) - dpos)[done]
            for key, sel in (("above", exc >= CALIB_BAND), ("below", exc <= -CALIB_BAND)):
                if sel.sum():
                    calib[key] = {"n": int(sel.sum()),
                                  "said": float(np.mean(df["PositivePct"].to_numpy(dtype=np.float64)[done][sel])),
                                  "drift": float(np.mean(dpos[done][sel])),
                                  "rose": float(np.mean(real[done][sel] > 0) * 100.0)}
        out[H] = rec | {"n": n_done, "calib": calib, "df": df}
    return out
