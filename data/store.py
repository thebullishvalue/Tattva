"""
Tattva — the data's home: a private GitHub repository, month by month.
तत्त्व (Tattva) — "Principle / Essence"

Streamlit Community Cloud keeps no files: every redeploy and every wake from
sleep starts on a fresh disk. Two things were lost each time:

  * **The panel's history.** A cold server rebuilt the eleven-year model matrix
    from one yfinance batch. When that batch came back with a few instruments
    rate-limited, the snapshot backfill had nothing on disk to refill them from,
    so the instrument fell out of the cross-section, and the factor basis, and
    every published fair value, moved with it (one instrument lost moved past
    fair values by a median 0.31%, up to 8%; three, up to 24%).
  * **What the Read said.** The record "as issued" is rebuilt each run by
    replaying today's code over history: after any change to an engine it is
    what the new code WOULD have said, a backtest. Nothing kept what the app
    actually told anyone.

So, as Vyāpti keeps NSE's archive and Nivesa its book, the repository holds:

  * ``<path>/panel/YYYY-MM.parquet`` — the model matrix's settled PRINTS (a
    cell is a value the source printed that session; NaN where it printed
    nothing, so a fill is never stored as a print), every version of each,
    one file per month.
  * ``<path>/ohlcv/YYYY-MM.parquet`` — each catalogue target's own bars, as
    the closing run read them, versioned the same way.
  * ``<path>/reads/YYYY-MM.parquet`` — one row per (session, target): the
    closing run's Read of that session, or else the last Read the app showed.

Mechanics:

  * ``restore`` — once per process, before a kind is first read: list the
    repository's month files and download the ones this server has not seen
    (a local mirror under ``~/.cache/tattva/archive`` is checked by blob sha
    first, so a warm disk downloads nothing).
  * ``save`` — upload every month whose merge with what the repository holds
    differs from what it holds (normally one: the current month). It runs in
    the background, so a run never waits on GitHub.
  * Every upload names the sha it last saw. If the stored file moved meanwhile
    (another server saved first) GitHub refuses; the two are merged with the
    kind's own rule and the merge is uploaded. **Nothing stored is lost**: a
    print the source revises is kept beside its earlier value, each stamped
    with when it was first seen, so the newest value is always used and the
    values any past run read can be rebuilt exactly (``archived(kind, asof)``);
    a Read for a session is replaced only by a later Read of the same session,
    and a closing Read only by a later closing Read.

Without settings (no repository or token) nothing here runs: the app behaves
exactly as it did. Nothing here imports Streamlit; ``app.py`` reads the
settings from its secrets (``[storage]``), or the ``TATTVA_STORE_*``
environment.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from core.logger_config import console

log = logging.getLogger(__name__)

API = "https://api.github.com"
_TIMEOUT = 60
DOWNLOADERS = 8
DEFAULT_PATH = "archive"
MIRROR_DIR = Path.home() / ".cache" / "tattva" / "archive"


class StoreError(Exception):
    """The repository could not be read or written."""


class StoreConflict(StoreError):
    """The stored file changed since this server last read it; the upload was refused."""


def blob_sha(data: bytes) -> str:
    """Git's blob id for ``data``: what the contents API calls a file's ``sha``."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@dataclass
class GitHubStore:
    """Files in one GitHub repository, through the REST contents API."""
    repo: str                       # "owner/name": a PRIVATE repository
    token: str                      # fine-grained: this repository only, Contents read and write
    path: str = DEFAULT_PATH        # the folder in the repository that holds the archive
    branch: str | None = None       # None = the repository's default branch
    http: object = field(default=None, repr=False)

    def __post_init__(self):
        self.http = self.http or requests.Session()
        self.path = self.path.strip("/")

    def _url(self, rel: str) -> str:
        return f"{API}/repos/{self.repo}/contents/" + "/".join(p for p in (self.path, rel) if p)

    def _headers(self, accept: str) -> dict:
        return {"Authorization": f"Bearer {self.token}", "Accept": accept,
                "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "tattva"}

    def _get(self, rel: str, accept: str):
        params = {"ref": self.branch} if self.branch else None
        try:
            return self.http.get(self._url(rel), headers=self._headers(accept), params=params,
                                 timeout=_TIMEOUT)
        except requests.RequestException as e:
            raise StoreError(f"could not reach GitHub: {type(e).__name__}") from e

    def listing(self, folder: str) -> dict[str, str]:
        """``{file name: sha}`` in ``folder``; empty when the folder does not exist yet."""
        r = self._get(folder, "application/vnd.github+json")
        if r.status_code == 404:
            return {}
        if r.status_code != 200:
            raise StoreError(f"GitHub answered {r.status_code} listing {self.repo}/{self.path}/{folder}")
        body = r.json()
        if not isinstance(body, list):
            raise StoreError(f"{self.repo}/{self.path}/{folder} is a file, not a folder")
        return {e["name"]: e["sha"] for e in body if e.get("type") == "file"}

    def fetch(self, rel: str) -> tuple[bytes | None, str | None]:
        """``(content, sha)``, or ``(None, None)`` when the file does not exist."""
        r = self._get(rel, "application/vnd.github.raw")
        if r.status_code == 404:
            return None, None
        if r.status_code != 200:
            raise StoreError(f"GitHub answered {r.status_code} reading {self.repo}/{self.path}/{rel}")
        return r.content, blob_sha(r.content)

    def size_kb(self) -> int | None:
        """The repository's size as GitHub reports it (KB, history included; updated lazily)."""
        try:
            r = self.http.get(f"{API}/repos/{self.repo}", headers=self._headers("application/vnd.github+json"),
                              timeout=_TIMEOUT)
        except requests.RequestException:
            return None
        return int(r.json().get("size")) if r.status_code == 200 else None

    def put(self, rel: str, data: bytes, sha: str | None, message: str) -> str:
        """Commit ``data`` over the file whose sha is ``sha`` (None: create it). Returns the new sha."""
        body = {"message": message, "content": base64.b64encode(data).decode("ascii")}
        if sha:
            body["sha"] = sha
        if self.branch:
            body["branch"] = self.branch
        try:
            r = self.http.put(self._url(rel), headers=self._headers("application/vnd.github+json"),
                              json=body, timeout=_TIMEOUT)
        except requests.RequestException as e:
            raise StoreError(f"could not reach GitHub: {type(e).__name__}") from e
        if r.status_code == 409 or (r.status_code == 422 and not sha):
            raise StoreConflict(f"{rel} changed in the repository (GitHub {r.status_code})")
        if r.status_code not in (200, 201):
            raise StoreError(f"GitHub answered {r.status_code} saving {self.repo}/{self.path}/{rel}")
        return r.json()["content"]["sha"]


# ══════════════════════════════════════════════════════════════════════════════
# KINDS: how each kind of month file is tidied, merged and keyed
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Kind:
    name: str
    tidy: Callable[[pd.DataFrame], pd.DataFrame]          # canonical form (sorted, typed)
    combine: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]   # (stored, ours) -> merged
    dates: Callable[[pd.DataFrame], pd.DatetimeIndex]     # each row's session date
    describe: Callable[[pd.DataFrame], str]               # for the commit message
    versioned: bool = False                               # every value kept with when it was first seen


def _tidy_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Prints, one row per session, columns sorted; a row with no print is dropped."""
    out = frame.copy()
    out.attrs = {}
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).normalize().astype("datetime64[ns]")
    out.index.name = "DATE"
    out.columns = [str(c) for c in out.columns]
    out = out.apply(pd.to_numeric, errors="coerce").astype("float64")
    out = out[~out.index.duplicated(keep="first")]
    out = out.dropna(how="all").dropna(axis=1, how="all")
    return out.sort_index()[sorted(out.columns)]


# ── Versioned values (panel, ohlcv) ─────────────────────────────────────────
# A cell is (session, series). Each value a cell has held is kept with the time
# this system first saw it (``seen``, UTC). A month written before 3.8.0 holds
# one value per cell and no stamp: that value counts as known from the start.
# The current view takes each cell's latest value; the view as of a time T,
# the latest value seen by T, which is exactly what a run at T read.

VERSION_COLUMNS = ("DATE", "series", "value", "seen")


def _tidy_versions(frame: pd.DataFrame) -> pd.DataFrame:
    """Versions sorted by cell then time; a version repeating the cell's previous value is dropped."""
    out = frame.copy()
    out.attrs = {}
    if "seen" not in out.columns:
        out["seen"] = pd.NaT
    out = out[list(VERSION_COLUMNS)]
    out["DATE"] = pd.to_datetime(out["DATE"]).dt.normalize().astype("datetime64[ns]")
    out["series"] = out["series"].astype(str)
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    out["seen"] = pd.to_datetime(out["seen"], utc=True)
    out = out.dropna(subset=["value"])
    out = out.sort_values(["DATE", "series", "seen"], na_position="first", kind="mergesort")
    out = out.drop_duplicates(subset=["DATE", "series", "seen"], keep="last")
    prev = out.groupby(["DATE", "series"], sort=False)["value"].shift()
    out = out[prev.isna() | ~_same_value(out["value"], prev)]
    return out.reset_index(drop=True)


def _same_value(a, b) -> np.ndarray:
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    with np.errstate(invalid="ignore"):
        return np.abs(a - b) <= 1e-12 * np.maximum(np.abs(b), 1e-300)


def _combine_versions(stored: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """Every version either side holds: nothing stored is ever lost."""
    if stored is None or stored.empty:
        return _tidy_versions(ours)
    return _tidy_versions(pd.concat([stored, ours], ignore_index=True))


def _describe_versions(f: pd.DataFrame) -> str:
    cells = int(f[["DATE", "series"]].drop_duplicates().shape[0])
    revised = len(f) - cells
    return (f"{f['DATE'].nunique()} sessions, {cells:,} prints"
            + (f", {revised:,} revised" if revised else ""))


def _long(wide: pd.DataFrame, seen) -> pd.DataFrame:
    """A wide frame of prints (sessions x series) as versions stamped ``seen``."""
    if wide is None or wide.empty:
        return pd.DataFrame(columns=list(VERSION_COLUMNS))
    w = wide.copy()
    w.attrs = {}
    w.index = pd.DatetimeIndex(pd.to_datetime(w.index)).normalize()
    w.columns = [str(c) for c in w.columns]
    out = (w.rename_axis(index="DATE", columns="series").apply(pd.to_numeric, errors="coerce")
           .stack(future_stack=True).dropna().rename("value").reset_index())
    out["seen"] = pd.Timestamp(seen)
    return out


def latest(versions: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Each cell's newest value (seen by ``asof``, when given) as a wide frame of prints."""
    v = versions
    if asof is not None and not v.empty:
        t = pd.Timestamp(asof)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        v = v[v["seen"].isna() | (v["seen"] <= t)]
    if v.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="DATE"), dtype="float64")
    v = v.drop_duplicates(subset=["DATE", "series"], keep="last")   # sorted by time within a cell
    wide = v.pivot(index="DATE", columns="series", values="value")
    wide.columns = [str(c) for c in wide.columns]
    return _tidy_panel(wide)


#: The ledger's columns, in order. A Read is what the Overview showed.
READ_COLUMNS = (
    "date", "target", "ticker", "issued_at", "version", "panel", "price",
    "fvo", "pct", "state", "direction", "signal", "licensed", "action",
    "horizon", "oversold_pct", "overbought_pct", "precedent_pos", "precedent_base",
    "issued_by", "note",
)

#: Who wrote a Read, and which outranks which for the same session: the
#: scheduled closing run (``pipeline/closing.py``) over a Read shown in the app.
#: A row written before 3.7.0 carries no ``issued_by`` and counts as the app's.
ISSUERS = {"app": 0, "close": 1}


def _tidy_reads(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.attrs = {}
    for c in READ_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[list(READ_COLUMNS)]
    out["date"] = pd.to_datetime(out["date"]).dt.normalize().astype("datetime64[ns]")
    out["issued_at"] = pd.to_datetime(out["issued_at"], utc=True)
    out["issued_by"] = out["issued_by"].where(out["issued_by"].isin(list(ISSUERS)), "app")
    for c in ("target", "ticker", "version", "panel", "state", "direction", "signal", "action",
              "issued_by", "note"):
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    for c in ("price", "fvo", "pct", "oversold_pct", "overbought_pct", "precedent_pos",
              "precedent_base", "horizon"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out["licensed"] = out["licensed"].fillna(False).astype(bool)
    # One Read per (session, target): the closing run's over the app's. Among
    # closing Reads the FIRST issued stands (``pipeline.ledger.record_closing``),
    # enforced here too, where two runs that overlap are merged; among the app's
    # the latest does.
    rank = out["issued_by"].map(ISSUERS)
    out = out.assign(_rank=rank).sort_values(["date", "target", "_rank", "issued_at"])
    close = out[out["_rank"] == ISSUERS["close"]].drop_duplicates(subset=["date", "target"], keep="first")
    app = out[out["_rank"] != ISSUERS["close"]].drop_duplicates(subset=["date", "target"], keep="last")
    out = (pd.concat([app, close]).drop_duplicates(subset=["date", "target"], keep="last")
           .sort_values(["date", "target"]).drop(columns="_rank"))
    return out.reset_index(drop=True)


def _combine_reads(stored: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """One Read per (session, target): the closing run's first if there is one, else the latest."""
    if stored is None or stored.empty:
        return _tidy_reads(ours)
    return _tidy_reads(pd.concat([_tidy_reads(stored), _tidy_reads(ours)], ignore_index=True))


KINDS = {
    "panel": Kind("panel", _tidy_versions, _combine_versions, lambda f: pd.DatetimeIndex(f["DATE"]),
                  _describe_versions, versioned=True),
    # A target's own bars (Swayam's input), one series per "<ticker>|<field>":
    # kept by the closing run so that a Read can be replayed exactly.
    "ohlcv": Kind("ohlcv", _tidy_versions, _combine_versions, lambda f: pd.DatetimeIndex(f["DATE"]),
                  _describe_versions, versioned=True),
    # A session's close rebuilt from the source's hourly bars where it never
    # posted the daily one (data/hourly.py): kept apart from the panel's prints,
    # and used only where the panel has none.
    "hourly": Kind("hourly", _tidy_versions, _combine_versions, lambda f: pd.DatetimeIndex(f["DATE"]),
                   _describe_versions, versioned=True),
    "reads": Kind("reads", _tidy_reads, _combine_reads, lambda f: pd.DatetimeIndex(f["date"]),
                  lambda f: f"{len(f)} reads"),
}


def _month(name: str) -> str | None:
    stem = name.removesuffix(".parquet")
    return stem if name.endswith(".parquet") and len(stem) == 7 and stem[4] == "-" else None


def _to_bytes(kind: Kind, frame: pd.DataFrame) -> bytes:
    """A month as a parquet file. A versioned kind is written long (DATE, series, value, seen;
    prints only): a wide month of ~210 columns is mostly per-column metadata, 164 KB against 25 KB."""
    buf = io.BytesIO()
    if kind.versioned:
        out = frame[list(VERSION_COLUMNS)].copy()
        out["series"] = out["series"].astype("category")
    else:
        out = frame.copy()
    out.attrs = {}                  # pandas writes attrs into the file's metadata: a month holds data only
    out.to_parquet(buf, index=False, compression="zstd")
    return buf.getvalue()


def _from_bytes(kind: Kind, data: bytes) -> pd.DataFrame:
    frame = pd.read_parquet(io.BytesIO(data))       # a month from before 3.8.0 has no "seen"
    return kind.tidy(frame)


def digest(frame: pd.DataFrame | None) -> str:
    """What a month holds, independent of how it was serialised."""
    if frame is None or frame.empty:
        return ""
    h = hashlib.sha256("|".join(map(str, frame.columns)).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def _by_month(kind: Kind, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if frame is None or frame.empty:
        return {}
    # Months as integers: as text, every fetch spent 8 s here (formatting 640,000
    # dates, then comparing them all once per month), cached prices or not.
    dates = pd.DatetimeIndex(kind.dates(frame))
    keys = np.asarray(dates.year * 12 + dates.month - 1)
    return {f"{k // 12:04d}-{k % 12 + 1:02d}": kind.tidy(frame[keys == k]) for k in np.unique(keys)}


# ══════════════════════════════════════════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════════════════════════════════════════

_store: GitHubStore | None = None


def configure(repo: str | None = None, token: str | None = None, path: str | None = None,
              branch: str | None = None, http=None) -> GitHubStore | None:
    """Point the archive at its repository (or, with no repository or token, at none).

    Unset values fall back to ``TATTVA_STORE_REPO`` / ``_TOKEN`` / ``_PATH`` / ``_BRANCH``.
    """
    global _store
    repo = repo or os.environ.get("TATTVA_STORE_REPO")
    token = token or os.environ.get("TATTVA_STORE_TOKEN")
    path = path or os.environ.get("TATTVA_STORE_PATH") or DEFAULT_PATH
    branch = branch or os.environ.get("TATTVA_STORE_BRANCH") or None
    new = GitHubStore(repo=repo, token=token, path=path, branch=branch, http=http) if repo and token else None
    same = (new is None and _store is None) or (
        new is not None and _store is not None and http is None
        and (new.repo, new.path, new.branch, new.token) == (_store.repo, _store.path, _store.branch, _store.token))
    if not same:
        _store = new
        with _state_lock:
            _state.clear()
    return _store


def store() -> GitHubStore | None:
    return _store


# ══════════════════════════════════════════════════════════════════════════════
# MONTHS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class _State:
    restored: bool = False
    shas: dict = field(default_factory=dict)      # file name -> sha, as last seen in the repository
    held: dict = field(default_factory=dict)      # month -> the frame the repository holds
    error: str | None = None                      # the last failure, until a later success
    refused: str | None = None                    # a write that would have lost stored data (kept until restart)
    saved_at: pd.Timestamp | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_state: dict[str, _State] = {}
_state_lock = threading.Lock()
_push_lock = threading.Lock()                     # one commit at a time: concurrent ones race the branch
_pushers: list[threading.Thread] = []


def _state_for(kind: str) -> _State:
    with _state_lock:
        return _state.setdefault(kind, _State())


def _mirror(kind: str) -> Path:
    return MIRROR_DIR / kind


def _read_mirror(kind: str, name: str, sha: str) -> bytes | None:
    """This server's own copy of a month file, if it is the version the repository holds."""
    try:
        p = _mirror(kind) / name
        if p.exists():
            data = p.read_bytes()
            if blob_sha(data) == sha:
                return data
    except OSError:
        pass
    return None


def _write_mirror(kind: str, name: str, data: bytes) -> None:
    try:
        d = _mirror(kind)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{name}.{os.getpid()}-{threading.get_ident()}.tmp"
        tmp.write_bytes(data)
        tmp.replace(d / name)
    except OSError:
        pass                                      # a mirror is a convenience; the repository is the record


def restore(kind_name: str) -> bool:
    """Once per process: read every month the repository holds. True when the archive is readable."""
    st_ = _store
    if st_ is None:
        return False
    kind, state = KINDS[kind_name], _state_for(kind_name)
    with state.lock:
        if state.restored:
            return True
        t0 = time.perf_counter()
        try:
            listing = {n: s for n, s in st_.listing(kind_name).items() if _month(n)}

            def _get(item):
                name, sha = item
                data = _read_mirror(kind_name, name, sha)
                if data is None:
                    data, sha = st_.fetch(f"{kind_name}/{name}")
                    if data is not None:
                        _write_mirror(kind_name, name, data)
                return name, data, sha

            with ThreadPoolExecutor(max_workers=DOWNLOADERS) as pool:
                got = list(pool.map(_get, listing.items()))
        except StoreError as e:
            state.error = str(e)
            console.event("source", "failed", f"archive of {kind_name}", took=time.perf_counter() - t0,
                          once=f"restore-{kind_name}", why=e, instead="carrying on without it")
            return False                          # carry on without it, and save nothing blind
        for name, data, sha in got:
            if data is None:
                continue
            try:
                state.held[_month(name)] = _from_bytes(kind, data)
            except Exception as e:  # noqa: BLE001 - one unreadable month must not sink the rest
                log.error("Archive month unreadable (%s/%s): %s", kind_name, name, e)
                continue
            state.shas[name] = sha
        state.restored, state.error = True, None
        console.event("source", "archive", kind_name, took=time.perf_counter() - t0, months=len(state.held))
        return True


def versions(kind_name: str) -> pd.DataFrame | None:
    """Every version a versioned kind holds, oldest first within each cell."""
    if not restore(kind_name):
        return None
    state = _state_for(kind_name)
    with state.lock:
        frames = [state.held[m] for m in sorted(state.held)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return _tidy_versions(pd.DataFrame(columns=list(VERSION_COLUMNS)))
    return pd.concat(frames, ignore_index=True)      # each month is tidy, and months are disjoint


def archived(kind_name: str, asof=None) -> pd.DataFrame | None:
    """Everything the repository holds of ``kind``; None when no archive is configured or readable.

    A versioned kind comes back wide, each cell at its newest value, or at the
    newest seen by ``asof`` (the values a run at that time read).
    """
    if KINDS[kind_name].versioned:
        v = versions(kind_name)
        return None if v is None else latest(v, asof)
    if not restore(kind_name):
        return None
    kind, state = KINDS[kind_name], _state_for(kind_name)
    with state.lock:
        frames = [state.held[m] for m in sorted(state.held)]
    if not frames:
        return kind.tidy(pd.DataFrame(columns=list(READ_COLUMNS))) if kind_name == "reads" \
            else pd.DataFrame(index=pd.DatetimeIndex([], name="DATE"), dtype="float64")
    return kind.tidy(pd.concat(frames, ignore_index=True))


# ══════════════════════════════════════════════════════════════════════════════
# GROWTH: what a write may do to the repository's history
# ══════════════════════════════════════════════════════════════════════════════
# Every write of a month file adds the whole file to git's history, and the
# contents API cannot delete history. A month is small (~25 KB), so the cost
# is a bug that rewrites many months over and over. Two rules hold every write:
# a stored version or kept Read is never dropped or altered (the store only
# grows), and one process rewrites at most REWRITE_BUDGET of existing files a
# UTC day (creating a month is the data itself and is not counted). A refused
# write is named on the System page and in the closing run's log; the months
# stay as they are and the next write tries again.

REWRITE_BUDGET = 8 * 2**20      # one rewrite of the whole store (~4 MB of panel) fits, a loop of them does not
REPO_WARN_MB = 500              # GitHub recommends keeping a repository under 1 GB


@dataclass
class _Written:
    day: str = ""
    created: int = 0            # bytes of new month files
    rewritten: int = 0          # bytes of existing month files written again
    files: int = 0


_written = _Written()
_written_lock = threading.Lock()


def written() -> dict:
    """What this process has written today (UTC): files, bytes created, bytes rewritten."""
    with _written_lock:
        today = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"
        if _written.day != today:
            return {"day": today, "files": 0, "created": 0, "rewritten": 0}
        return {"day": _written.day, "files": _written.files, "created": _written.created,
                "rewritten": _written.rewritten}


def _account(nbytes: int, rewrite: bool) -> str | None:
    """Count a write about to be made; a reason when it would pass today's rewrite budget."""
    with _written_lock:
        today = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"
        if _written.day != today:
            _written.day, _written.created, _written.rewritten, _written.files = today, 0, 0, 0
        if rewrite and _written.rewritten + nbytes > REWRITE_BUDGET:
            return (f"today's rewrites would pass {REWRITE_BUDGET // 2**20} MB "
                    f"({_written.rewritten / 2**20:.1f} MB already); refused to keep the history small")
        if rewrite:
            _written.rewritten += nbytes
        else:
            _written.created += nbytes
        _written.files += 1
        return None


def _keeps(kind: Kind, held: pd.DataFrame | None, merged: pd.DataFrame) -> str | None:
    """None when ``merged`` keeps everything ``held`` holds; else what it would lose."""
    if held is None or held.empty:
        return None
    if kind.versioned:
        key = ["DATE", "series", "seen"]
        j = held[key + ["value"]].merge(merged[key + ["value"]], on=key, how="left", suffixes=("", "_new"))
        lost = int((j["value_new"].isna() | ~_same_value(j["value"], j["value_new"])).sum())
        return f"{lost} stored versions would be dropped or altered" if lost else None
    key = ["date", "target"]
    gone = held[key].merge(merged[key].drop_duplicates(), on=key, how="left", indicator=True)
    lost = int((gone["_merge"] == "left_only").sum())
    return f"{lost} kept Reads would be dropped" if lost else None


def growth(st_: GitHubStore | None = None) -> dict:
    """This process's writes today, and the repository's size (MB; None when GitHub does not say)."""
    st_ = st_ or _store
    kb = st_.size_kb() if st_ is not None else None
    return {**written(), "repo_mb": None if kb is None else kb / 1024}


def save(kind_name: str, frame: pd.DataFrame, *, background: bool = True, seen=None) -> list[str]:
    """Upload every month whose merge with the stored month differs from it. Returns those months.

    For a versioned kind, ``frame`` is wide (sessions x series, prints only):
    a value differing from its cell's newest stored value is added as a new
    version stamped ``seen`` (default: now); nothing stored is replaced.
    """
    st_ = _store
    if st_ is None or frame is None or frame.empty:
        return []
    if not restore(kind_name):
        return []                                 # the repository is unreachable: save nothing blind
    kind, state = KINDS[kind_name], _state_for(kind_name)
    combine = kind.combine
    if kind.versioned:
        frame = _long(frame, seen if seen is not None else pd.Timestamp.now(tz="UTC"))
        if frame.empty:
            return []
    shards = {}
    with state.lock:
        for m, ours in _by_month(kind, frame).items():
            held = state.held.get(m)
            if kind.versioned:
                ours = _new_versions(held, ours)
                if ours.empty:
                    continue
            merged = combine(held, ours)
            if digest(merged) != digest(held):
                lost = _keeps(kind, held, merged)
                if lost:
                    state.refused = f"{kind.name} {m}: {lost}; not written"
                    console.event("save", "refused", f"archive of {kind.name}", month=m, why=lost)
                    continue
                shards[m] = merged
    if not shards:
        return []

    def push():
        with _push_lock:
            _push(st_, kind, state, shards, combine)

    if background:
        t = threading.Thread(target=push, name=f"tattva-save-{kind_name}", daemon=True)
        _pushers.append(t)
        t.start()
    else:
        push()
    return sorted(shards)


def _new_versions(held: pd.DataFrame | None, ours: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``ours`` whose value differs from (or is missing in) the cell's newest held value."""
    if held is None or held.empty:
        return ours
    newest = held.drop_duplicates(subset=["DATE", "series"], keep="last")[["DATE", "series", "value"]]
    j = ours.merge(newest, on=["DATE", "series"], how="left", suffixes=("", "_held"))
    keep = j["value_held"].isna().to_numpy() | ~_same_value(j["value"], j["value_held"])
    return ours[keep]


def _push(st_: GitHubStore, kind: Kind, state: _State, shards: dict,
          combine: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame] | None = None) -> None:
    combine = combine or kind.combine
    t0 = time.perf_counter()
    try:
        for m, shard in shards.items():
            name = f"{m}.parquet"
            over = _account(len(_to_bytes(kind, shard)), rewrite=name in state.shas)
            if over:
                raise StoreError(f"{kind.name}/{name}: {over}")
            for _ in range(3):
                try:
                    data = _to_bytes(kind, shard)
                    sha = st_.put(f"{kind.name}/{name}", data, state.shas.get(name),
                                  f"Tattva: {kind.name} {m} ({kind.describe(shard)})")
                    break
                except StoreConflict:
                    # Another server saved this month first: keep both, by the kind's own rule.
                    theirs, sha = st_.fetch(f"{kind.name}/{name}")
                    if theirs is not None:
                        shard = combine(_from_bytes(kind, theirs), shard)
                    state.shas[name] = sha
            else:
                raise StoreError(f"{kind.name}/{name} kept changing in the repository")
            _write_mirror(kind.name, name, data)
            with state.lock:
                state.shas[name], state.held[m] = sha, shard
        state.error, state.saved_at = None, pd.Timestamp.now(tz="UTC")
        console.event("save", "ok", f"archive of {kind.name}", took=time.perf_counter() - t0, months=", ".join(shards))
    except StoreError as e:
        state.error = str(e)                      # the next save tries again: those months still differ
        console.event("save", "failed", f"archive of {kind.name}", took=time.perf_counter() - t0, why=e,
                      instead="the next save tries again")


def wait(timeout: float | None = None) -> None:
    """Let background saves finish (tests, scripts)."""
    while _pushers:
        _pushers.pop(0).join(timeout)


def status() -> dict:
    """What the System page says about the archive's home."""
    if _store is None:
        return {"kept": False}
    out = {"kept": True, "repo": _store.repo, "path": _store.path, "kinds": {}}
    errors, saved = [], []
    for name in KINDS:
        s = _state.get(name)
        if s is None:
            continue
        if s.refused:
            errors.append(s.refused)
        if s.error:
            errors.append(f"{name}: {s.error}")
        if s.saved_at is not None:
            saved.append(s.saved_at)
        months = sorted(s.held)
        out["kinds"][name] = {"months": len(months), "first": months[0] if months else None,
                              "last": months[-1] if months else None,
                              "rows": int(sum(len(f) for f in s.held.values()))}
    out["error"] = errors[0] if errors else None
    out["saved_at"] = max(saved) if saved else None
    return out
