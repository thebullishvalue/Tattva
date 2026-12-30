"""
Tattva — Main Streamlit entrypoint.
तत्त्व (Tattva) — "Principle / Essence"

TATTVA — one valuation, and a call only where its record supports one. Mūla
values the instrument against the whole macro cross-section; Swayam reads its
own internals; the call is licensed by its own pooled, as-issued record —
across commodities, FX, crypto, equity indices and listed stocks.

Usage:
    streamlit run app.py
"""

from __future__ import annotations

import os

# ── BLAS thread pinning (MUST run before numpy import) ────────────────────────
# The recursive engines solve thousands of small linear systems in sequence
# (one per session per discount-grid member). On Streamlit Community Cloud the
# container is throttled to ~1 shared vCPU but the host reports many logical
# CPUs, so OpenBLAS/MKL spawn one thread per reported core and thrash on every
# tiny solve. One thread per process is strictly faster for many-small-matrix
# workloads like this.
# os.environ.setdefault → respects any explicit override from the environment.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

# ── Numba cache OUTSIDE the app tree (MUST run before numba is imported) ──────
# @njit(cache=True) kernels write .nbc/.nbi artifacts. If those land in the app
# directory (default: <module>/__pycache__), Streamlit's file watcher treats each
# write as a source change and reruns the script — restarting the whole pipeline
# mid-compile. Point Numba's cache at the home cache dir (writable, NOT watched).
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "tattva", "numba"),
)

import json
import logging
import sys
import time
import warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ── Warning suppression ──────────────────────────────────────────────────────
# FutureWarning is pandas/numpy deprecation noise. RuntimeWarning is NOT
# suppressed globally: a genuine numeric problem must stay visible.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*YF.download.*")
warnings.filterwarnings("ignore", message=".*auto_adjust.*")
warnings.filterwarnings("ignore", category=UserWarning, module="yfinance")
pd.options.mode.chained_assignment = None

# ── Path setup ───────────────────────────────────────────────────────────────
# Force PROJECT_ROOT to the FRONT of sys.path (ahead of site-packages) so the
# project's own packages (analytics, core, data, …) always win over any
# same-named package that happens to be installed in the environment. The
# project dirs carry __init__.py so they resolve as regular packages.
PROJECT_ROOT = Path(__file__).resolve().parent
_pr = str(PROJECT_ROOT)
if _pr in sys.path:
    sys.path.remove(_pr)
sys.path.insert(0, _pr)

# ── UI ───────────────────────────────────────────────────────────────────────
import boot

for attempt in boot.attempts():
    with attempt:
        from ui.theme import inject_css, one_stays, keep_view, kept_appearance, VERSION, PRODUCT_NAME, COMPANY, progress_bar
        from ui.tabs.tab_convergence import render_convergence_tab
        from ui.components import (
            render_header,
            ordinal_percentile,
            render_hero_card,
            render_control_hint,
            render_ticker,
            render_section_header,
            render_kpi_strip,
            render_outcome_grid,
            render_system_grid,
            render_nav_brand,
            render_warning_box,
            render_top_bar,
            render_notice_rail,
            window_cutoff,
        )
        from ui import usage
        from ui.desk import home_link, render_as_issued, target_link, universe_link
        from ui.tabs.tab_mula import render_mula_tab
        from ui.tabs.tab_swayam import render_swayam_tab
        from ui.tabs.tab_diagnostics import render_diagnostics_tab
        from ui.tabs.tab_data import render_data_tab
        from ui.tabs.tab_precedent import render_precedent_tab
        from ui.tabs.tab_universe import render_universe_tab

        # ── Data ─────────────────────────────────────────────────────────────────────
        from data.fetcher import fetch_ohlcv, fetch_commodity_dataset, fetch_stock_target_series
        from data.universe import resolve_stock_symbol
        from data import store as data_store

        # ── Pipeline ─────────────────────────────────────────────────────────────────
        from engines.mula import FairValueEngine
        from core.config import EPOCH
        from pipeline.prep import PrepError, config_for, fetch_window, log_report, prepare
        from pipeline.freshness import freshness
        from pipeline.run import run_prepared
        from pipeline import address, ledger, results
        from pipeline.verdict import breadth_at, compute_verdict, mula_asof, swayam_asof

        # ── Logger & Config ──────────────────────────────────────────────────────────
        from core.logger_config import console, capture_library_output, route_logging
        from core.config import (ALL_TARGETS, TARGET_CATEGORIES, is_stock_target,
                                 TIMEFRAME_TRADING_DAYS, FREEFORM_STOCK_CATEGORIES,
                                 register_stock_target)


# ─── Per-config result cache ─────────────────────────────────────────────────
# A run's result is the session keys below, snapshotted per cache_key so a
# target visited earlier restores without recomputing (bounded LRU). Every
# per-target value a page reads is one of these keys or derived from one.
_BUNDLE_KEYS = (
    "engine", "fvo_ts", "swayam_daily", "swayam_view_dfs", "swayam_view_weights",
    "swayam_n_eff", "swayam_native_last",
    "convergence_df", "divergence_events", "hero_series",
    "edges", "precedent_summary", "analogs", "precedent_skill",
    "run_key",          # which finished run this is (pipeline.results)
)
# Keep the last N configs. Each entry is a full pipeline result; 6 covers a
# session that browses a handful of targets without recomputing.
_RESULTS_CACHE_MAX = 6

#: Every session key a run produces or caches — the one list Start over and
#: Refresh clear.
_SESSION_RESULT_KEYS = _BUNDLE_KEYS + (
    "engine_cache", "results_cache", "_analog_skill_cache",
)

def _clear_results() -> None:
    """Drop every run product from the session (the data frame is kept)."""
    for _k in _SESSION_RESULT_KEYS:
        st.session_state.pop(_k, None)
    for _k in [k for k in list(st.session_state) if str(k).startswith("conv_norm_causal::")]:
        st.session_state.pop(_k, None)


def _ensure_stock_target_column(df: pd.DataFrame, active_target: str) -> pd.DataFrame:
    """Join a free-form stock target's Close to a LOCAL copy of the model matrix.

    Catalogue targets arrive with the fetch. A typed stock is deliberately kept
    out of the shared frame — written back, it would become a predictor of
    every later target in the session — so it is joined here per run, aligned
    to the DATE spine and forward-filled. The series fetch is cached.
    """
    if active_target in df.columns or not is_stock_target(active_target):
        return df
    ticker = ALL_TARGETS.get(active_target)
    if not ticker:
        return df
    s = fetch_stock_target_series(ticker, *fetch_window())
    if s is None:
        return df                      # the guard right after this call fires cleanly
    spine = pd.to_datetime(df["DATE"], errors="coerce").dt.normalize()
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    df = df.copy()
    df[active_target] = s.reindex(spine).ffill().to_numpy()
    return df


# ─── UI Rendering helpers ────────────────────────────────────────────────────

def _render_header(frame=None) -> None:
    """Cold-start masthead (and, if a panel is passed, the tape under it).

    Only the landing page uses this. Once a session is loaded the masthead's
    job — say what this is — is done, and the command bar takes over: it
    carries the same mark plus the thing the masthead cannot, namely which
    instrument you are looking at and what it is worth. Two persistent
    headers stacked on every page was one more than the screen could justify.
    """
    render_header(
        title=f"{PRODUCT_NAME}",
        tagline="Cross-Asset Fair Value · Self-Referential Breadth · A Graded Record",
    )
    if frame is not None:
        render_ticker(frame)


#: The landing page's three segments, as data: Engines, Inputs & Scope, Run Outputs, in the
#: order Arthagati reads them. Plain words first; a method's name only where it helps.
_ENGINES = (
    ("Mūla", "The valuation · against the world",
     "Works out where the target should trade given everything else that trades — rates, "
     "currencies, commodities, equities and credit, about two hundred instruments in all — and "
     "measures how far today's price sits from that level. It then checks what a trade depends "
     "on: whether the price, not the estimate, has tended to close the gap.",
     (("Compared with", "≈ 200 market instruments"),
      ("Reads", "Cheap · fair · rich"),
      ("Checks", "Does price close the gap?"))),
    ("Swayam", "The second reading · its own price",
     "Reads the target's own price through up to fifteen different views — short and long, "
     "price alone and price beside the markets that drive it — and gives more weight to those "
     "that have done better. It says whether the target looks stretched down or up on its own "
     "terms, without looking at the valuation.",
     (("Views", "Up to 15, weighted by record"),
      ("Spans", "Days to months"),
      ("Reads", "Oversold against overbought"))),
    ("Convergence", "The agreement · side by side",
     "Lines the two readings up, session by session: how often they lean the same way, one "
     "combined reading on a common scale, and the days they part company. Agreement is shown, "
     "never assumed.",
     (("Compares", "Mūla and Swayam"),
      ("Combined", "One scale, centred on zero"),
      ("Flags", "The days they disagree"))),
)

_OUTPUTS = (
    ("A valuation", "Cheap, fair or rich against the rest of the market, with the six readings "
                    "behind it shown one by one, never blended into a single score."),
    ("The call's track record", "Every past cheap or rich reading, graded the way it would have "
                                "been traded. Tattva prints BUY or SELL only where the record of "
                                "its asset class supports one."),
    ("A historical base rate", "What happened next in the most similar past situations, beside "
                               "what the target's own trend would have given."),
    ("The full record", "Every series behind the reading, joined by date, ready to explore or "
                        "export."),
)


def _render_landing_page() -> None:
    """Cold start: the claim, then Engines, Inputs & Scope and Run Outputs (Arthagati's three)."""
    from core.config import TARGET_CATEGORIES, CATALOGUE_TARGETS

    _quick = " · ".join(f'<a href="{target_link(t, theme_choice())}" target="_self">{t}</a>'
                        for t in ("Gold", "Bitcoin", "Nifty 50"))
    # One link, not the board: Universe holds it, and opens without a run.
    _all = (f'<br><a href="{universe_link(theme_choice())}" target="_self">'
            f'All {len(CATALOGUE_TARGETS)} targets at the last close</a>'
            if data_store.store() is not None else "")
    st.markdown(
        f"""<div class="lede">
  <div class="lede-claim">One engine values the instrument against the world, a second
    reads its own price from a bank of views, and Tattva says where it stands — cheap, fair
    or rich — and issues a call only where the record of such calls supports one.</div>
  <div class="lede-cta"><strong>Run Analysis</strong> in the rail, or open {_quick}{_all}</div>
</div>""",
        unsafe_allow_html=True,
    )

    render_section_header(
        "Engines",
        "Three readings of one instrument: one values it against the rest of the market, one "
        "reads its own price, and one sets the two side by side.",
        icon="cpu",
    )
    render_system_grid(_ENGINES)

    render_section_header(
        "Inputs & Scope",
        "What Tattva can be pointed at, and how much history stands behind each reading.",
        icon="database",
    )
    render_kpi_strip(
        [
            {"label": "Asset Classes", "value": str(len(TARGET_CATEGORIES)),
             "subtext": "Commodities, currencies, crypto, Indian and US indices, and any listed "
                        "stock by its symbol"},
            {"label": "Ready-Made Targets", "value": str(len(CATALOGUE_TARGETS)),
             "subtext": "Each runs on free market data with settings suited to its asset "
                        "class; nothing to configure"},
            {"label": "Daily History", "value": f"Since {EPOCH[:4]}",
             "subtext": "Every value uses only what was known on its own date, so a later "
                        "session does not rewrite an earlier one"},
        ],
        max_cols=3,
        key="landing-coverage",
    )

    render_section_header(
        "Run Outputs",
        "Four things land on screen when a run finishes, each with the evidence behind it.",
        icon="target",
    )
    render_outcome_grid(_OUTPUTS)


_swayam_asof = swayam_asof
_mula_asof = mula_asof


def configure_data_home() -> None:
    """Keep the panel and the ledger in a private repository when the app's secrets name one:
    ``[storage] github_repo``, ``github_token``, optional ``path`` and ``branch`` (as Vyāpti keeps
    NSE's archive). Without them, or the ``TATTVA_STORE_*`` environment, nothing is kept and every
    fetch is the live build, as before."""
    try:
        sec = dict(st.secrets.get("storage", {}))
    except Exception:  # noqa: BLE001 - no secrets file is the ordinary local case
        sec = {}
    data_store.configure(repo=sec.get("github_repo"), token=sec.get("github_token"),
                         path=sec.get("path"), branch=sec.get("branch"))


configure_data_home()


def _record_read(verdict: dict, signal: dict, target: str, prep) -> None:
    """Keep the Read the Overview shows in the ledger (pipeline.ledger). Never breaks a page."""
    if data_store.store() is None or prep is None:
        return
    try:
        asof = _mula_asof(signal, prep)
        if asof is None:
            return
        price = (signal or {}).get("actual")
        breadth = breadth_at(st.session_state.get("swayam_daily"), asof)
        attrs = getattr(st.session_state.get("data"), "attrs", None) or {}
        row = ledger.read_row(verdict=verdict, target=target, ticker=prep.report.get("ticker"),
                              asof=asof, price=price, panel=attrs.get("panel_fingerprint"),
                              swayam_breadth=breadth,
                              precedent=st.session_state.get("precedent_summary"))
        ledger.record(row, attrs.get("source"))
    except Exception as e:  # noqa: BLE001 - the ledger is a record, not a dependency
        usage.event("save", "failed", "Read", once=True, why=f"{type(e).__name__}: {e}")


def _compute_hero_verdict(signal: dict, target: str, horizon: int, prep=None) -> dict:
    """Gather the run's readings and build the verdict (``pipeline.verdict``).

    Computed once per rerun, so every page's command bar reads the object
    Overview renders; the closing run builds its Read with the same function.
    """
    return compute_verdict(
        signal=signal, target=target, horizon=horizon, prep=prep,
        swayam_daily=st.session_state.get("swayam_daily"),
        swayam_native_last=st.session_state.get("swayam_native_last"),
        edges=st.session_state.get("edges"),
        precedent_summary=st.session_state.get("precedent_summary"),
        precedent_skill=st.session_state.get("precedent_skill"),
    )


#: The durable record of the appearance choice — a plain session key, never a
#: widget key. Streamlit discards the state of a widget that a run does not
#: reach, and the appearance control sits at the foot of the rail, below
#: several early returns and reruns.
_THEME_CHOICE = "theme_choice"


#: The two appearances. The first is the default: `theme_choice()` falls back
#: to APPEARANCES[0] for any unset or unrecognised value.
APPEARANCES = ("Slate", "Paper")


def theme_choice() -> str:
    """The appearance the user last chose, always one of ``APPEARANCES``."""
    choice = st.session_state.get(_THEME_CHOICE)
    return choice if choice in APPEARANCES else kept_appearance(APPEARANCES)


def _choose_appearance() -> None:
    """Runs before the page does, so the press draws it once. Stored after the control was read, it was drawn twice."""
    st.session_state[_THEME_CHOICE] = st.session_state["theme_mode"]


def _render_appearance_control() -> None:
    """The theme switch — the last control in the rail. Called from exactly
    one of the two rail passes per rerun, so its key is instantiated once."""
    _box = st.container(key="appearance")
    with _box:
        _render_appearance_body()


def _render_appearance_body() -> None:
    """The switch itself. Split out so the keyed container above can be
    pinned to the foot of the rail by CSS."""
    st.markdown('<div class="sidebar-title">Appearance</div>', unsafe_allow_html=True)
    _mode = st.segmented_control(
        "Appearance", list(APPEARANCES), key="theme_mode",
        on_change=one_stays("theme_mode", theme_choice(), _choose_appearance), label_visibility="collapsed",
        help="Paper is light and Slate is dark. The choice stays with this browser.",
    )
    # Mirror the widget into the DURABLE key, and rerun so the stylesheet at
    # the top of main() is re-injected with the new value. Without the rerun
    # the change would land half-way down the page and the run would render
    # as a mix of both themes.
    if _mode is not None and _mode != theme_choice():
        st.session_state[_THEME_CHOICE] = _mode
        st.rerun()


def _render_footer() -> None:
    utc_now = datetime.now(timezone.utc)
    ist_now = utc_now + timedelta(hours=5, minutes=30)
    st.markdown(
        f'<div class="app-footer">'
        f'<div class="content">'
        f'\u00a9 {ist_now.year} <strong>{PRODUCT_NAME}</strong>&nbsp;&nbsp;\u00b7&nbsp; {COMPANY}&nbsp;&nbsp;\u00b7&nbsp; v{VERSION}&nbsp;&nbsp;\u00b7&nbsp; {ist_now.strftime("%Y-%m-%d %H:%M:%S IST")}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

#: Every page: (group, title, icon, url path). One table for both navigations: the app
#: registers its pages on every run, hidden before a run, so the same addresses always resolve.
PAGES = (
    ("", "Overview", ":material/dashboard:", "overview"),
    ("", "Universe", ":material/language:", "universe"),
    ("Engines", "Convergence", ":material/merge_type:", "convergence"),
    ("Engines", "Mūla", ":material/monitoring:", "mula"),
    ("Engines", "Swayam", ":material/hub:", "swayam"),
    ("Engines", "Precedent", ":material/history:", "precedent"),
    ("System", "System", ":material/monitor_heart:", "system"),
    ("System", "Data", ":material/table_chart:", "data"),
)


def _open_target(target: str) -> None:
    """Make ``target`` the session's instrument: the rail's pickers follow, and it runs."""
    st.session_state["active_target"] = target
    for _k in ("engine", "engine_cache", "target_category", "target_select"):
        st.session_state.pop(_k, None)


def _watch_back(target: str) -> None:
    """The two things only the browser can do: follow Back, and close a phone's rail.

    Back to another target's address opens it. Streamlit 1.52 changes the address
    on Back but sends the server the parameters of the page being left, so the bar
    said one instrument and the page showed another. Reopening costs a reload, and
    the run is held (``pipeline.results``)."""
    with st.container(key="address-watch"):
        components.html(
            "<script>const w=window.parent,here=" + json.dumps(target).replace("<", "\\u003c") + ";"
            "w.removeEventListener('popstate',w.__tattvaBack);"
            "w.__tattvaBack=()=>{const t=new URLSearchParams(w.location.search).get('target');"
            "if(t&&t!==here)w.location.reload()};"
            "w.addEventListener('popstate',w.__tattvaBack);"
            # On a phone the rail lies over the page: a new target closes it, or the
            # Read just asked for stays hidden behind the control that asked.
            "if(w.__tattvaShown!==here){w.__tattvaShown=here;"
            "if(w.innerWidth<768){const b=w.document.querySelector("
            "'[data-testid=stSidebar][aria-expanded=true] [data-testid=stSidebarCollapseButton] button');"
            "if(b)b.click()}}</script>", height=0)


def _read_address() -> None:
    """Take the target from the URL, when the reader changed it.

    The app writes the same parameters (:func:`_write_address`), so a value
    equal to the one it wrote last is its own echo. Any other is a link, a
    reload, a bookmark or the Back button, and opens that target.
    """
    raw = st.query_params.get("target")
    if not raw or raw == st.session_state.get("_address"):
        return
    st.session_state["_address"] = raw
    got = address.parse(raw)
    if got is None:
        usage.event("source", "skipped", "link", why="no such target")       # never the text asked for
        st.session_state["_landing_notice"] = (
            "No such target", f"The link asks for \u201c{raw[:40]}\u201d, which is not a target "
                              "Tattva knows. Pick one below or in the rail.")
        return
    kind, name = got
    if kind == "catalogue":
        _open_target(name)
    else:
        ticker, exch = resolve_stock_symbol(name, kind)
        if ticker is None:
            usage.event("source", "skipped", "link", why="symbol not found or not reachable")
            st.session_state["_landing_notice"] = ("Symbol not found", str(exch))
            return
        base = ticker.rsplit(".", 1)[0] if kind == "india" else name
        full = f"{base} ({exch})"
        register_stock_target(full, ticker, kind)
        st.session_state.setdefault("dynamic_stock_targets", {})[full] = {"ticker": ticker, "market": kind}
        _open_target(full)
        st.session_state[f"stock_symbol_{kind}"] = name
    st.session_state["_open_now"] = True


def _write_address(target: str, page: str = "") -> None:
    """Put the target (and a non-default appearance) in the URL, so the page can be
    linked, bookmarked and reloaded. Written only when it changed. ``page`` is the
    url path of the page being drawn ("" for Overview)."""
    meta = st.session_state.get("dynamic_stock_targets", {}).get(target) or {}
    here = address.of(target, meta.get("ticker"), meta.get("market"))
    st.session_state["_address"] = here
    want = {"target": here}
    if theme_choice() != APPEARANCES[0]:
        want["theme"] = theme_choice().lower()
    have = {k: st.query_params.get(k) for k in ("target", "theme") if k in st.query_params}
    # Streamlit drops the parameters when a page is opened, which leaves a bare
    # address in the browser's history. Back lands on it with nothing else changed:
    # writing again there would push a new entry each time and Back could never pass.
    said = (page, tuple(want.items()))
    before, st.session_state["_address_said"] = st.session_state.get("_address_said"), said
    if have != want and before != said:
        st.query_params.from_dict(want)


def _picked_target() -> None:
    """The rail's Target picker changed: once a session is live, picking is opening."""
    pick = st.session_state.get("target_select")
    if st.session_state.get("run_analysis") and pick:
        st.session_state["active_target"] = pick
        for _k in ("engine", "engine_cache"):
            st.session_state.pop(_k, None)


def _opened(title: str, since: float, failed: str = "", **facts) -> None:
    """A page is on the screen: log it when it is new to this session, and any changed setting."""
    usage.page(title, since, failed=failed, **facts)
    usage.view(window=st.session_state.get("tf_selected"), theme=theme_choice())


def _source_word(frame) -> str:
    """How the panel was served, in the log's words."""
    src = str((frame.attrs or {}).get("source", "live"))
    return {"cache": "cached", "stale-snapshot": "stale"}.get(src, src)


def _panel_event(frame, error, since: float, **facts) -> None:
    """The universe fetch, in one line: how it was served, how wide, and to which day."""
    if frame is None:
        usage.event("source", "failed", "panel", since=since, why=error or "nothing returned", **facts)
        return
    last = pd.to_datetime(frame["DATE"], errors="coerce").max() if "DATE" in frame.columns else None
    usage.event("source", _source_word(frame), "panel", since=since, series=frame.shape[1] - 1,
                to=f"{last:%d %b %Y}" if last is not None and pd.notna(last) else None,
                carried=len((frame.attrs or {}).get("stale_backfills") or {}) or None, **facts)


def _hidden_pages(render, universe=None, title: str = "Start", failed: str = "") -> None:
    """Register every page, hidden, each drawing ``render`` (the landing page, or a failure).

    Universe is the exception: its board needs no run, so it draws ``universe``, or
    ``render`` and then the board, and a failure never takes the board away.

    Before a run there is nothing for the pages to show, and the app used to return before
    registering them at all. A session that starts on a page's address, or restarts under an
    open one (Streamlit Cloud reboots the app on every push to main, and wakes a sleeping one
    the same way), then held links to pages it had never registered: the landing page showed,
    and every link in the rail did nothing until the next run. Registered and hidden, every
    address resolves, the stale links go, and the page the reader was on comes back after Run.
    """
    since = time.perf_counter()

    def page() -> None:
        render()
        _render_footer()
        _opened(title, since, failed)

    def board() -> None:
        if universe is not None:
            universe()
        else:
            render()
            render_universe_tab(theme_choice())
        _render_footer()
        _opened("Universe", since)

    st.navigation([st.Page(board if path == "universe" else page, title=title, icon=icon, url_path=path, default=(i == 0))
                   for i, (_, title, icon, path) in enumerate(PAGES)], position="hidden").run()


def _analysis_failed(target: str) -> None:
    """The page a failed analysis leaves: what failed, and a way on. The rail stays live."""
    def page() -> None:
        render_warning_box(
            title=f"{target} could not be analysed",
            content=("The analysis stopped on an error, so there is no Read for it. The market data is kept: "
                     "try again, open another target from the rail, or fetch the prices again with "
                     "Refresh data there. What went wrong is in the app's log."))
        if st.button("Try again", key="retry_run"):
            st.session_state.pop("_failed_run", None)
            st.rerun()
    _hidden_pages(page, title="Analysis", failed="the analysis failed")


def main():
    since = time.perf_counter()
    _live = st.session_state.get("active_target") if st.session_state.get("run_analysis") else None
    st.set_page_config(
        page_title=f"{_live} | TATTVA" if _live else "TATTVA | Cross-Asset Valuation",
        page_icon="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIi8+PHBhdGggZD0iTTggMTRsMy01IDIgMyAzLTQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz48L3N2Zz4=",
        layout="wide", initial_sidebar_state="auto",   # open beside the page, closed over it on a phone
    )
    # The appearance a link asks for, taken before the page is coloured: read later, a
    # link that ran nothing (the start page, Universe) drew in the default instead.
    if "theme" in st.query_params and _THEME_CHOICE not in st.session_state:
        st.session_state[_THEME_CHOICE] = ("Paper" if str(st.query_params["theme"]).lower() == "paper"
                                           else "Slate")
    # Resolve the theme before anything is styled, from the durable choice, so
    # CSS, charts and tables agree on one value for the whole run.
    st.session_state["theme"] = "light" if theme_choice() == "Paper" else "dark"
    inject_css(theme=st.session_state["theme"])
    keep_view("tattva_window", "tf_selected", (*TIMEFRAME_TRADING_DAYS, "ALL"), "6M")
    # The terminal's masthead, once per process; library output joins the run trace.
    capture_library_output()
    route_logging(console, names=("data", "engines", "convergence", "pipeline"))
    console.banner(PRODUCT_NAME, VERSION, "Cross-Asset Fair Value · Self-Referential Breadth · A Graded Record")
    usage.begin()

    # Replay stock-target registration: it mutates module-level config, which
    # survives reruns within a process but is rebuilt on restart. Idempotent.
    for _dname, _dmeta in st.session_state.get("dynamic_stock_targets", {}).items():
        register_stock_target(_dname, _dmeta["ticker"], _dmeta["market"])
    # A session that opens on a page's address and runs at once would restart
    # before any page was registered, and the browser would drop to Overview.
    if "_pages_known" not in st.session_state:
        st.session_state["_pages_known"] = True
        st.navigation([st.Page(lambda: None, title=title, icon=icon, url_path=path, default=(i == 0))
                       for i, (_, title, icon, path) in enumerate(PAGES)], position="hidden")
    _read_address()

    # One main-area progress slot drives the fetch and every engine phase.
    progress_container = st.empty()

    # ─── The control rail ──────────────────────────────────────────────────
    # Global controls live here; controls that reframe a chart live in that
    # chart's panel. Order: Instrument → Record → Session → Appearance.
    with st.sidebar:
        # The mark is emitted here and lifted above Streamlit's page nav by CSS.
        render_nav_brand()
        st.markdown('<div class="sidebar-title">Instrument</div>', unsafe_allow_html=True)

        # Two-level selection: Asset Class → Target.
        all_names = list(ALL_TARGETS.keys())
        prev_commodity = st.session_state.get("active_target", all_names[0])
        if prev_commodity not in all_names:
            prev_commodity = all_names[0]

        _categories = list(TARGET_CATEGORIES.keys())
        # Freeform categories (India/US Stocks) stay EMPTY in TARGET_CATEGORIES
        # (a dynamic name renders a text input, not a list entry — see
        # core.config.register_stock_target), so plain membership can never
        # find a previously-resolved stock target there. Check
        # dynamic_stock_targets first so re-selecting a stock category across
        # reruns doesn't silently snap back to the first category.
        _dyn_meta = st.session_state.get("dynamic_stock_targets", {}).get(prev_commodity)
        if _dyn_meta is not None:
            prev_cat = next(
                (cat for cat, mkt in FREEFORM_STOCK_CATEGORIES.items() if mkt == _dyn_meta["market"]),
                _categories[0],
            )
        else:
            prev_cat = next(
                (c for c, names in TARGET_CATEGORIES.items() if prev_commodity in names),
                _categories[0],
            )
        # Seed widget state BEFORE instantiation so the (options-changing) target
        # selectbox never holds a value outside its current category — the classic
        # Streamlit "key + dynamic options" pitfall. We drive both via session_state
        # keys, not `index=`.
        st.session_state.setdefault("target_category", prev_cat)
        if st.session_state["target_category"] not in _categories:
            st.session_state["target_category"] = prev_cat

        sel_cat = st.selectbox("Asset Class", _categories, key="target_category",
                               help="Narrows the list below. The two stock classes take any listed symbol instead.")

        if sel_cat in FREEFORM_STOCK_CATEGORIES:
            # India Stocks / US Stocks: no constituent basket to browse — enter
            # a symbol directly. The asset class supplies the suffix policy
            # (data.universe.resolve_stock_symbol): India tries SYMBOL.NS
            # first, then SYMBOL.BO; US uses the bare symbol.
            _market = FREEFORM_STOCK_CATEGORIES[sel_cat]
            _raw_symbol = st.text_input(
                "Symbol", key=f"stock_symbol_{_market}",
                placeholder="RELIANCE" if _market == "india" else "AAPL",
                help=("The symbol as the exchange lists it. NSE is tried first, then BSE; add .NS or .BO to "
                      "choose one." if _market == "india" else
                      "The symbol as the US exchange lists it, such as AAPL or BRK.B."),
            )
            selected_commodity = None
            if _raw_symbol and _raw_symbol.strip():
                with st.spinner("Looking up the symbol…"):
                    _ticker, _exch_or_err = resolve_stock_symbol(_raw_symbol, _market)
                if _ticker is None:
                    usage.event("source", "skipped", "symbol", once=True, why="not found or not reachable")
                    st.error(_exch_or_err)
                else:
                    _base = _ticker.rsplit(".", 1)[0] if _market == "india" else _raw_symbol.strip().upper()
                    selected_commodity = f"{_base} ({_exch_or_err})"
                    register_stock_target(selected_commodity, _ticker, _market)
                    _dyn = st.session_state.setdefault("dynamic_stock_targets", {})
                    _dyn[selected_commodity] = {"ticker": _ticker, "market": _market}
                    render_control_hint(f"{_raw_symbol.strip().upper()} → {_ticker} · {_exch_or_err}")
            else:
                render_control_hint("NSE first, then BSE" if _market == "india" else "Listed in the US")
        else:
            cat_targets = TARGET_CATEGORIES.get(sel_cat, all_names)

            # Keep the target selection valid for the chosen category.
            if st.session_state.get("target_select") not in cat_targets:
                st.session_state["target_select"] = (
                    prev_commodity if prev_commodity in cat_targets else cat_targets[0]
                )
            selected_commodity = st.selectbox("Target", cat_targets, key="target_select",
                                              on_change=_picked_target,
                                              help="What Tattva values. Changing it after a run keeps the market data "
                                                   "and only runs the engines again.")
        df = None
        # A link, a reload or Back asked for this target: run it without a click.
        _open_now = bool(st.session_state.pop("_open_now", False))
        has_data = "data" in st.session_state and "run_analysis" in st.session_state

        if selected_commodity is None:
            # Freeform stock category with no symbol resolved yet (empty input
            # or a resolution error already shown above) — nothing to run/switch
            # to, so don't render either button.
            render_control_hint("Enter a symbol above to continue.")
            if has_data:
                df = st.session_state["data"]
        elif not has_data:
            # Initial load: one target-agnostic fetch of the whole universe.
            _run_click = st.button("Run Analysis", type="primary", width="stretch")
            if _run_click or _open_now:
                progress_bar(progress_container, 3, "Fetching Market Data",
                             "Daily prices of about 200 instruments · usually under a minute")
                _t0 = time.perf_counter()
                df, error = fetch_commodity_dataset(*fetch_window())
                _panel_event(df, error, _t0, by="run" if _run_click else "link")
                if error or df is None:
                    # The landing page still draws, with the reason on it: this
                    # returned here before, and left the page blank.
                    progress_container.empty()
                    st.session_state["_landing_notice"] = (
                        "Market data could not be fetched",
                        "Yahoo Finance returned nothing usable, so no target was analysed. It usually means "
                        "it is limiting requests for a few minutes. Wait a little, then press Run Analysis.")
                    st.rerun()
                progress_bar(progress_container, 15, "Market Data Loaded",
                             f"{df.shape[1] - 1} instruments over {df.shape[0]:,} sessions")
                _clear_results()
                st.session_state["data"] = df
                st.session_state["active_target"] = selected_commodity
                st.session_state["run_analysis"] = True
                # Run pressed beside the board asks for the target's Read, not the board again.
                st.session_state["_to_overview"] = bool(
                    _run_click and st.session_state.get("_on_board"))
                st.rerun()
        else:
            df = st.session_state["data"]
            # Post-load target switch — re-runs the engines on the already
            # fetched universe. No macro re-fetch: both engines read the one
            # panel in session; only the new target's own OHLCV is fetched.
            if selected_commodity != st.session_state.get("active_target"):
                if st.button(f"Switch → {selected_commodity}", type="primary",
                             width="stretch"):
                    st.session_state["active_target"] = selected_commodity
                    st.session_state.pop("engine", None)
                    st.session_state.pop("engine_cache", None)
                    st.rerun()

    # ─── Landing page if no data loaded ──────────────────────────────────
    if df is None:
        with st.sidebar:
            _render_appearance_control()
        # A session that had a run and lost its data (the host reclaims memory)
        # is not a cold start: say so, and clear the flag that drew the rail as live.
        expired = bool(st.session_state.get("run_analysis") and "data" not in st.session_state)
        if expired:
            # Drop the stale flag so the rail stops advertising a live session.
            for _k in ("run_analysis", "engine_cache", "results_cache"):
                st.session_state.pop(_k, None)

        _said = st.session_state.pop("_landing_notice", None)

        def _said_first() -> None:
            _render_header()
            if _said:
                render_warning_box(title=_said[0], content=_said[1])
            if expired:
                render_warning_box(
                    title="This run is no longer in memory",
                    content=("The server freed the memory its data was held in, so its pages cannot be "
                             "drawn. Press Run Analysis to fetch it again."),
                )

        def _cold_start() -> None:
            st.session_state["_on_board"] = False
            _said_first()
            _render_landing_page()

        def _cold_universe() -> None:
            st.session_state["_on_board"] = True
            _said_first()
            render_universe_tab(theme_choice())
            st.markdown(f'<div class="lede-cta"><a href="{home_link(theme_choice())}" target="_self">'
                        "Back to the start page</a></div>", unsafe_allow_html=True)

        _hidden_pages(_cold_start, universe=_cold_universe)
        return

    active_target = st.session_state.get("active_target", "")
    # A stock target's price column is joined to a local copy of the frame.
    df = _ensure_stock_target_column(df, active_target)

    with st.sidebar:
        if st.session_state.get("run_analysis"):
            st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
            # One per row, each stretched to the rail width — the same shape as
            # the selectboxes above them.
            _do_refresh = st.button(
                "Refresh data", type="secondary", width="stretch",
                help="Fetches every price again now, instead of reusing those from the last hour, and "
                     "runs the analysis again. Use it when prices are old or missing.")
            _do_restart = st.button(
                "Start over", type="secondary", width="stretch",
                help="Clears this session's results and returns to the start page. Prices from the "
                     "last hour are reused by the next run.")
            if _do_restart:
                usage.event("session", "reset", by="Start over")
                _clear_results()
                for _k in ("data", "run_analysis"):
                    st.session_state.pop(_k, None)
                st.rerun()

            # One forced live pull of the whole universe; the target's own OHLCV
            # is forced once on the recompute that follows. A failed or
            # stale-snapshot pull is said out loud on the next render rather than
            # leaving the user believing they refreshed.
            if _do_refresh:
                progress_bar(progress_container, 3, "Fetching Market Data Again",
                             "Daily prices of about 200 instruments · usually under a minute")
                _t0 = time.perf_counter()
                _rdf, _rerr = fetch_commodity_dataset(*fetch_window(), force=True)
                _panel_event(_rdf, _rerr, _t0, by="refresh")
                _src = ((_rdf.attrs or {}).get("source") if _rdf is not None else None)
                if _rdf is not None and _src != "stale-snapshot":
                    progress_bar(progress_container, 15, "Market Data Loaded",
                                 f"{_rdf.shape[1] - 1} instruments over {_rdf.shape[0]:,} sessions")
                    st.session_state["data"] = _rdf
                    st.session_state["_force_ohlcv"] = True
                else:
                    progress_container.empty()
                    _last = pd.to_datetime(df["DATE"], errors="coerce").max() if "DATE" in df.columns else None
                    st.session_state["_pending_notices"] = [{
                        "kind": "warning", "title": "The prices were not refreshed",
                        "body": ("Yahoo Finance did not answer, so these pages still show the prices fetched before"
                                 + (f", through {_last:%d %b %Y}" if _last is not None and pd.notna(_last) else "")
                                 + ". Try Refresh data again in a few minutes."),
                    }]
                    if _rdf is not None:
                        st.session_state["data"] = _rdf
                # Recompute only when the data actually changed. A pull that
                # returned nothing leaves the session's frame as it was, and
                # re-running deterministic engines on it would reproduce the
                # same numbers after ~30 s of work.
                if _rdf is not None:
                    _clear_results()
                st.rerun()

        _render_appearance_control()

    _icfg = config_for(active_target)
    FWD_HORIZON = _icfg.forecast_horizon

    # ─── Data freshness: status chip + queued notices ──────────────────────
    _fresh, _notices = freshness(df, active_target)
    # Notices queued by an action on a previous run (a failed Refresh) are
    # dropped only once a page has rendered them (below).
    _notices = list(st.session_state.get("_pending_notices") or []) + _notices
    # The closing run (pipeline/closing.py) is on a schedule nothing in the app
    # drives; when it stops writing, for whatever reason, the app says so.
    if data_store.store() is not None:
        try:
            _cn = ledger.closing_notice(ledger.closing_lag())
            if _cn:
                _notices.append(_cn)
            from pipeline import livecheck
            _lv = livecheck.notice(livecheck.live_vs_backtest(data_store.archived("reads"),
                                                              data_store.archived("panel")), active_target)
            if _lv:
                _notices.append(_lv)
        except Exception as _e:  # noqa: BLE001 - a health check must not break a page
            usage.event("source", "skipped", "closing-run check", once=True, why=f"{type(_e).__name__}: {_e}")

    # ─── Prepare this target's panel ───────────────────────────────────────
    try:
        prep = prepare(df, active_target)
    except PrepError as e:
        if st.session_state.get("_unprepared") != (active_target, e.detail):      # said once, not on every click
            st.session_state["_unprepared"] = (active_target, e.detail)
            log_report(e.report, stage="fail")
            console.failure(e.title, e.detail)
            usage.event("run", "failed", target=active_target, why=e.title)
        title, message = e.title, e.user_message
        _hidden_pages(lambda: render_warning_box(title=title, content=message), title="Analysis", failed=title)
        return
    data = df  # the tape reads the fetched panel
    if prep.report.get("print_mask") == "inferred":
        _notices.append({
            "kind": "warning", "title": "Which prices were new had to be guessed",
            "body": ("This copy of the data does not say which prices were traded that session and which "
                     "were carried over, so it was worked out from the prices. The valuation can differ a "
                     "little; Refresh data in the rail restores the record."),
        })

    cache_key = f"{prep.cache_key}|{(df.attrs or {}).get('panel_fingerprint', '')}"
    if st.session_state.get("engine_cache") != cache_key:
        # Restore a result this session already computed for this exact config.
        _rcache = st.session_state.setdefault("results_cache", {})
        if cache_key in _rcache:
            for _bk, _bv in _rcache[cache_key].items():
                st.session_state[_bk] = _bv
            _rcache[cache_key] = _rcache.pop(cache_key)  # most-recently-used
            st.session_state["engine_cache"] = cache_key
            usage.event("run", "cached", target=active_target, held_by="this session")
            st.rerun()
        st.session_state.pop("engine", None)

        _run_t0 = time.perf_counter()
        console.header(f"{PRODUCT_NAME} · Analysis", VERSION)
        console.main_header("Analysis configuration", {
            "Target": active_target,
            "Predictors": f"{len(prep.features)} columns",
            "Date range": f"{len(prep.price)} observations · "
                          f"{prep.calendar[0]:%Y-%m-%d} → {prep.calendar[-1]:%Y-%m-%d}",
            "Horizon": f"{FWD_HORIZON} sessions",
        })
        console.start_phase("Data preparation", 1, 5)
        log_report(prep.report)

        # The target's own OHLCV — Swayam's input. Without them Swayam is skipped
        # and reads as absent.
        _tkr = ALL_TARGETS.get(active_target)
        target_ohlcv = None
        if _tkr:
            progress_bar(progress_container, 18, f"Fetching {active_target}'s Own Prices", _tkr)
            _start, _end = fetch_window()
            _t0, _served = time.perf_counter(), {}
            target_ohlcv = fetch_ohlcv(
                [_tkr], _start, _end,
                force=bool(st.session_state.pop("_force_ohlcv", False)), said=_served).get(_tkr)
            usage.event("source", _served["source"], "target bars", since=_t0, target=active_target,
                        bars=0 if target_ohlcv is None else len(target_ohlcv),
                        to=f"{target_ohlcv.index[-1]:%d %b %Y}" if target_ohlcv is not None and len(target_ohlcv) else None)
        if target_ohlcv is None or target_ohlcv.empty:
            console.warning(f"No OHLCV for {active_target} ({_tkr}) — Swayam unavailable")
        else:
            console.item("Target OHLCV", f"{_tkr} · {len(target_ohlcv):,} bars · "
                                         f"{target_ohlcv.index[0]:%Y-%m-%d} → {target_ohlcv.index[-1]:%Y-%m-%d}")
        console.end_phase("Data preparation")

        # The same target on the same prints may be finished already, by another
        # visitor or by this one before a reload (pipeline.results).
        _rkey = results.key(prep.cache_key, df, target_ohlcv)
        if st.session_state.get("_failed_run", ("",))[0] == _rkey:
            _analysis_failed(active_target)
            return
        with results.computing(_rkey):
            bundle = results.get(_rkey)
            _kept = bundle is not None
            if _kept:
                console.success(f"{active_target} was already analysed on these prints — no recompute")
            else:
                try:
                    result = run_prepared(
                        prep, df, ohlcv=target_ohlcv,
                        progress=lambda pct, title, detail="": progress_bar(progress_container, pct, title, detail))
                except Exception as _run_exc:  # noqa: BLE001 - said on the page, traced in the console
                    logging.getLogger("pipeline").exception("Analysis failed: %s", type(_run_exc).__name__)
                    console.end_run("FAILED")
                    usage.event("run", "failed", since=_run_t0, target=active_target,
                                why=f"{type(_run_exc).__name__}: {_run_exc}")
                    progress_container.empty()
                    st.session_state["_failed_run"] = (_rkey,)
                    _analysis_failed(active_target)
                    return
                bundle = {bk: getattr(result, bk, None) for bk in _BUNDLE_KEYS}
                bundle["run_key"] = _rkey
                results.put(_rkey, bundle)

        for _bk in _BUNDLE_KEYS:
            st.session_state[_bk] = bundle[_bk]
        st.session_state["engine_cache"] = cache_key
        console.summary("Run summary", {
            "Mūla Rows": len(bundle["engine"].ts_data),
            "Swayam Views": len(bundle["swayam_view_dfs"] or {}),
            "Scored Sessions": len(bundle["convergence_df"]),
            "Divergence Events": len(bundle["divergence_events"]),
            "Status": "SUCCESS",
        })
        console.end_run()
        usage.event("run", "cached" if _kept else "ok", since=_run_t0, target=active_target,
                    held_by="an earlier run" if _kept else None)
        _rcache = st.session_state.setdefault("results_cache", {})
        _rcache.pop(cache_key, None)
        _rcache[cache_key] = {bk: st.session_state.get(bk) for bk in _BUNDLE_KEYS}
        while len(_rcache) > _RESULTS_CACHE_MAX:
            _rcache.pop(next(iter(_rcache)))
        progress_container.empty()
        st.rerun()

    engine: FairValueEngine = st.session_state["engine"]
    signal = engine.get_current_signal()
    model_stats = engine.get_model_stats()
    ts = engine.ts_data.copy()
    ts["Date"] = prep.calendar
    _cached_periods = st.session_state.get("analogs")

    # ─── Hero verdict — computed once. Rendered in full only on Overview;
    # every page's command bar reads the SAME object, so nothing can disagree
    # with what Overview shows.
    verdict = _compute_hero_verdict(signal, active_target, FWD_HORIZON, prep)
    _record_read(verdict, signal, active_target, prep)

    # ─── Chart window — read here, RENDERED in a chart panel header ────────
    # Read here (the filtered series below needs it) but drawn inside the panel
    # header of each page's primary chart; a widget interaction reruns the
    # script, so session_state already holds the new value by this line. The
    # cut comes from the one helper every page uses (ui.components.window_cutoff).
    if st.session_state.get("tf_selected") not in (*TIMEFRAME_TRADING_DAYS, "ALL"):
        st.session_state["tf_selected"] = "6M"
    selected_tf = st.session_state["tf_selected"]
    ts_filtered = ts
    if selected_tf != "ALL":
        if pd.api.types.is_datetime64_any_dtype(ts["Date"]):
            _cut = window_cutoff(ts["Date"].max(), selected_tf)
            ts_filtered = ts[ts["Date"] >= _cut] if _cut is not None else ts
        else:
            ts_filtered = ts.iloc[max(0, len(ts) - TIMEFRAME_TRADING_DAYS.get(selected_tf, 252)):]
    x_axis = ts_filtered["Date"]

    # ─── Command-bar status (price / change / freshness chip) ──────────────
    _cb_price = _cb_chg = None
    if "Price" in ts.columns and len(ts) >= 2:
        _cb_tail = pd.to_numeric(ts["Price"], errors="coerce").tail(2)
        if pd.notna(_cb_tail.iloc[-1]):
            _cb_price = float(_cb_tail.iloc[-1])
            if pd.notna(_cb_tail.iloc[-2]) and _cb_tail.iloc[-2] != 0:
                # PERCENT POINTS, not a fraction.
                _cb_chg = float(_cb_tail.iloc[-1] / _cb_tail.iloc[-2] - 1.0) * 100.0
    _cb_status_label, _cb_status_tone = _fresh["label"], _fresh["tone"]
    _cb_asof = _fresh["as_of"].strftime("%d %b %Y") if _fresh["as_of"] is not None else ""
    _edges = st.session_state.get("edges") or {}

    def _top_bar(*, windowed: bool = False) -> None:
        """The page shell, identical on every page.

        Order is fixed and means something: the TAPE (the world) sits above
        the COMMAND BAR (this instrument), which sits above the NOTICE RAIL
        (the caveats on it). The bar names the chart window only on pages
        whose charts it actually frames — on Overview, Precedent and System it
        changed nothing and still claimed "Window 6M".
        """
        render_ticker(data)
        _meta = [("Read", f"{verdict['signal']} · {verdict['action']['label']}"),
                 ("Horizon", f"{FWD_HORIZON} sessions"), ("As of", _cb_asof)]
        if windowed:
            _meta.insert(1, ("Window", selected_tf))
        render_top_bar(
            target=active_target, price=_cb_price, change_pct=_cb_chg,
            status_label=_cb_status_label, status_tone=_cb_status_tone,
            meta_items=_meta, band={"Read": ("", str(verdict["signal"]))},
        )
        render_notice_rail(_notices)

    def _safe_render(name, render_fn):
        """Render a page's content; a failure says which page and why."""
        try:
            render_fn()
        except Exception as e:                       # noqa: BLE001 - one page, not the app
            usage.broken(name, e)
            render_warning_box(title=f"{name} could not be drawn", content=("The page stopped on an error, which is in the app's log. The other pages still "
                                        "work; if this one fails again, use Refresh data in the rail."))

    # ─── App shell — one real page per analytical surface (st.navigation).
    # Every page below is a THIN wrapper over the run above: none recompute
    # the pipeline, so every page reads the same objects.
    def _page_overview() -> None:
        """Overview — the read, its record, then the evidence."""
        _top_bar()
        _swd = st.session_state.get("swayam_daily")
        _os = _ob = None
        _swrow = (_swayam_asof(_swd, _mula_asof(signal, prep))
                  if _swd is not None and {"Oversold_Pct", "Overbought_Pct"} <= set(_swd.columns) else None)
        if _swrow is not None:
            _os, _ob = float(_swrow["Oversold_Pct"]), float(_swrow["Overbought_Pct"])
        # How past gaps on this target closed: the measured fact between "it is
        # cheap" and "price will rise". It replaced an "Engine Agreement" share
        # that a 5-session-return stand-in matches (66% vs 65%, catalogue median).
        _dir = {"bullish": 1, "bearish": -1}.get(verdict["direction"], 0)
        _CLAIM_WORD = {1: "cheap ", -1: "rich "}
        _clo = (((_edges.get("read") or {}).get("closure") or {})
                .get("long" if _dir > 0 else "short" if _dir < 0 else "all") or {})
        _ps = _clo.get("price_share")
        _ps = float(_ps) if _ps is not None and np.isfinite(_ps) else None
        _val = verdict["valuation"]
        _fvo_v = _val.get("fvo")
        _pct_txt = ordinal_percentile(_val.get("percentile"))
        _pct_txt = f"{_pct_txt} · " if _pct_txt else ""
        _trust = verdict["trust"]
        # The called side of this target's record, as the class record beside it.
        _own = (_edges.get("call") or {})
        if _dir:
            _own = _own.get("long" if _dir > 0 else "short") or {}
        _side_word = {1: "buy ", -1: "sell "}.get(_dir, "")
        _has_rec = _trust.get("hit") is not None and _trust.get("base") is not None
        _has_own = bool(_own.get("n_claims")) and np.isfinite(_own.get("hit", np.nan))
        render_kpi_strip([
            {"label": "Valuation", "value": (_val.get("state") or "—").title() if _fvo_v is not None else "—",
             "subtext": (f"{_fvo_v:+.2f}σ · {_pct_txt}{abs(_val['pct']):.1f}% {_val['side']}"
                         + (f" · day {_val['run']}" if _val.get("run") else "")
                         if _fvo_v is not None else "no published valuation"),
             "tooltip": ("How far price sits from fair value: in units of how far it typically lands from it "
                         "in one session, as a percentile of its past gaps, and in percent. Day counts the "
                         "sessions this word has held."),
             # A state, not a call: cheap is not "good" until the record says so.
             "color_class": "neutral"},
            {"label": "Class Record",
             "value": f"{_trust['hit']:.1f}%" if _has_rec else "—",
             "subtext": (f"vs {_trust['base']:.1f}% any day · t {_trust['t']:+.2f}"
                         if _has_rec and _trust.get("t") is not None else "no pooled record"),
             "tooltip": ("How often such claims on every target of this asset class were right, against how "
                         "often the same direction was right on any day. t is the smaller of the record's "
                         "two, as on System."),
             "color_class": "accent"},
            {"label": "This Target",
             "value": f"{_own['hit']:.1f}%" if _has_own else "—",
             "subtext": (f"vs {_own['base']:.1f}% any day · {_own['n_claims']:,} {_side_word}claims"
                         if _has_own else "no graded claims yet"),
             "tooltip": ("The same count for this target alone. It has too few claims to license a call by "
                         "itself."),
             "color_class": "info"},
            {"label": "Swayam Net Breadth",
             "value": f"{_os - _ob:+.0f} points" if _os is not None else "—",
             "subtext": f"{_os:.0f}% oversold · {_ob:.0f}% overbought" if _os is not None else "no Swayam read",
             "tooltip": ("Share of Swayam's views that read the price oversold, less the share that read it "
                         "overbought, each counted by its weight. Positive = the price looks depressed."),
             # Breadth's sign has not been shown to predict here — see the Read.
             "color_class": "neutral"},
            {"label": "Price's Share of Closing", "value": f"{_ps:.0f}%" if _ps is not None else "—",
             "subtext": (f"past {_CLAIM_WORD.get(_dir, '')}claims here · narrowed "
                         f"{float(_clo.get('narrowed_pct') or 0.0):.0f}% of {int(_clo.get('n') or 0):,}"
                         if _ps is not None else "no completed claims yet"),
             "tooltip": ("After past claims on this target, the part of the gap's closing that "
                         "price did; the rest was fair value moving to price. 100% = price did "
                         "all of it."),
             "color_class": "neutral"},
        ], max_cols=5)
        render_section_header(
            "The Read",
            "Where the target sits against the other markets, what followed the same reading "
            "before, whether the record allows a call, and the six readings behind it.",
            icon="target", accent="accent",
        )
        render_hero_card(verdict)
        _safe_render("As Issued", lambda: render_as_issued(active_target, signal))

    def _page_mula() -> None:
        _top_bar(windowed=True)
        _safe_render("Mūla", lambda: render_mula_tab(
            engine, ts_filtered, x_axis, signal, model_stats, ts, active_target,
            edge=_edges.get("mula"), horizon=FWD_HORIZON, read=_edges.get("read")))

    def _page_swayam() -> None:
        _top_bar(windowed=True)
        _safe_render("Swayam", lambda: render_swayam_tab(
            selected_tf=selected_tf, edge=_edges.get("swayam"), horizon=FWD_HORIZON,
            profile=_edges.get("swayam_profile")))

    def _page_convergence() -> None:
        _top_bar(windowed=True)
        _safe_render("Convergence", lambda: render_convergence_tab(
            ts_filtered, horizon=FWD_HORIZON))

    def _page_precedent() -> None:
        _top_bar()
        _safe_render("Precedent", lambda: render_precedent_tab(
            ts, active_target, _icfg.precedent_horizons, _icfg.analog_mom_window, _icfg.forecast_horizon,
            precomputed_periods=_cached_periods))

    def _page_universe() -> None:
        _top_bar()
        _safe_render("Universe", lambda: render_universe_tab(theme_choice()))

    def _page_system() -> None:
        _top_bar()
        _safe_render("System", lambda: render_diagnostics_tab(engine, signal, horizon=FWD_HORIZON))

    def _page_data() -> None:
        _top_bar(windowed=True)
        _safe_render("Data", lambda: render_data_tab(ts_filtered, ts, active_target))

    # Title → renderer. The rail's order comes from PAGES, not from this map.
    render_page = {"Overview": _page_overview, "Universe": _page_universe, "Mūla": _page_mula,
                   "Swayam": _page_swayam, "Convergence": _page_convergence, "Precedent": _page_precedent,
                   "System": _page_system, "Data": _page_data}
    pages: dict = {}
    for i, (group, title, icon, path) in enumerate(PAGES):
        pages.setdefault(group, []).append(
            st.Page(render_page[title], title=title, icon=icon, url_path=path, default=(i == 0)))
    st.session_state.pop("_pending_notices", None)     # shown on this render
    current = st.navigation(pages, position="sidebar")
    if st.session_state.pop("_to_overview", False) and current.url_path == "universe":
        st.switch_page(pages[""][0])
    _write_address(active_target, current.url_path)
    current.run()
    _watch_back(st.session_state["_address"])

    _render_footer()
    _opened(current.title, since, target=active_target)


if __name__ == "__main__":
    main()
