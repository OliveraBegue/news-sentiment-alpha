"""Resumable, cached headline scoring (Loughran-McDonald and FinBERT).

Scope: the distinct ``headline_hash`` values of headline rows that map to a trading session,
sit on a ticker that was an S&P 500 member at some session from ``dates.dev_start`` to
``dates.data_end`` or on one of the five FAANG names, and survive the repeated-headline rule
of Task 7 (``text.repeated_headline_*``). Headlines carry no returns, so holdout-dated
headlines are scored too (news is read through ``nsa.data.loaders.load_news``).

Cache key: ``headline_hash`` = sha1 of the normalized title (``nsa.data.news``), and the
normalized title ``title_norm`` is what gets scored. Two raw titles that normalize alike
(case, typographic quotes, whitespace) therefore share one score, by design.

Cache layout: ``data/interim/scores/<method>/part-NNNNN.parquet``. Each part holds one chunk
of scored headlines (``headline_hash, title_norm`` plus the scorer's columns) and is written
atomically (temporary file in the same folder, then rename): a killed run leaves complete
parts only, and stray temporary files are removed by the next run. Before scoring, hashes
already in the cache are skipped, so re-running resumes where the last run stopped.

Fingerprint: each part's Parquet metadata stores the scorer's fingerprint (FinBERT:
:func:`nsa.text.finbert.model_fingerprint`; LM: dictionary sha256 and scoring rules). A run
whose fingerprint differs from any cached part raises :class:`ScoreCacheMismatchError` and
writes nothing: scores from different models are never mixed, and nothing is silently
rescored or overwritten. Move the old folder away to rescore.

Safety: a run holds an exclusive lock file ``.lock`` in the cache folder (created with
``O_CREAT | O_EXCL``, removed when the run ends), so two runs never write the same folder; a
part is never written over an existing one; stray temporary files are removed only after the
fingerprint check passes, so a refused run leaves the folder as it was. A ``headline_hash``
present in two parts is reported as :class:`ScoreCacheCorruptError`.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nsa.data.universe import FAANG
from nsa.text.lexicon import (
    HEADLINE_MASKS,
    HEADLINE_STOPWORDS,
    NEGATION_WINDOW,
    NEGATORS,
    LMDictionary,
    lm_score,
    lm_score_headline,
)

if TYPE_CHECKING:
    from nsa.config import Settings

METHODS = ("lm", "finbert")
KEY_COLUMNS = ["headline_hash", "title_norm"]
CANDIDATE_COLUMNS = ["headline_hash", "title_norm", "first_session"]
DEFAULT_CHUNK = {"lm": 100_000, "finbert": 16_000}
_META_KEY = b"nsa_scores"
_PART_GLOB = "part-*.parquet"
_LOCK_NAME = ".lock"


class ScoreCacheMismatchError(RuntimeError):
    """A cached part was scored under another fingerprint than the current scorer's."""


class ScoreCacheCorruptError(RuntimeError):
    """The cache holds the same ``headline_hash`` in more than one row (e.g. in two parts)."""


class ScoreCacheLockedError(RuntimeError):
    """Another scoring run holds the cache folder's lock file."""


class Scorer(Protocol):
    def fingerprint(self) -> dict: ...

    def score(self, titles: list[str]) -> pd.DataFrame: ...


# --------------------------------------------------------------------------------------------
# Scorers
# --------------------------------------------------------------------------------------------


class LMScorer:
    """Loughran-McDonald counts, ``lm_score`` (canonical, also ``score``) and the headline
    stoplist variant ``lm_score_headline`` (robustness)."""

    def __init__(self, lm: LMDictionary, fingerprint: dict) -> None:
        self.lm = lm
        self._fingerprint = dict(fingerprint)
        self.revision = str(fingerprint.get("dictionary_sha256", ""))[:12]

    def fingerprint(self) -> dict:
        return dict(self._fingerprint)

    def score(self, titles: list[str]) -> pd.DataFrame:
        series = pd.Series(list(titles), dtype=object)
        out = lm_score(series, self.lm)
        out["lm_score_headline"] = lm_score_headline(series, self.lm)
        out["score"] = out["lm_score"]
        out["model_revision"] = self.revision
        return out.reset_index(drop=True)


def lm_fingerprint(dictionary_sha256: str, lm: LMDictionary) -> dict:
    """What determines an LM score: the dictionary file and the scoring rules."""
    return {
        "scorer": "loughran-mcdonald",
        "dictionary_sha256": dictionary_sha256,
        "n_positive": len(lm.positive),
        "n_negative": len(lm.negative),
        "negators": sorted(NEGATORS),
        "negation_window": NEGATION_WINDOW,
        "headline_stopwords": sorted(HEADLINE_STOPWORDS),
        "headline_masks": [p.pattern for p, _ in HEADLINE_MASKS],
    }


_SHORT = {"positive": "p_pos", "negative": "p_neg", "neutral": "p_neu"}


class FinBertCacheScorer:
    """Wraps a :class:`nsa.text.finbert.FinBertScorer`: probability columns in the model's label
    order (``p_pos, p_neg, p_neu`` named by label) and ``score = p_pos - p_neg``."""

    def __init__(self, scorer, fingerprint: dict) -> None:
        self.scorer = scorer
        self.labels = list(scorer.labels)
        self._fingerprint = dict(fingerprint)
        self.revision = str(fingerprint.get("revision") or "")

    def fingerprint(self) -> dict:
        return dict(self._fingerprint)

    def score(self, titles: list[str]) -> pd.DataFrame:
        probs = np.asarray(self.scorer.score(list(titles)), dtype=np.float32)
        out = pd.DataFrame({_SHORT[lab]: probs[:, i] for i, lab in enumerate(self.labels)})
        out["score"] = (out["p_pos"] - out["p_neg"]).astype(np.float32)
        out["model_revision"] = self.revision
        return out


def build_scorer(
    settings: Settings, method: str, *, threads: int = 8, batch_size: int | None = None
):
    """The canonical scorer of ``method``: LM from the pinned dictionary, or FinBERT ONNX fp32
    (``text.finbert_precision``) with length-sorted batches of ``batch_size`` (default
    ``text.batch_size``). Built once per run."""
    _check_method(method)
    cfg = settings.text
    batch_size = batch_size or cfg.batch_size
    if method == "lm":
        from nsa.data.download import LM_FILENAME
        from nsa.text.finbert import _sha256
        from nsa.text.lexicon import load_lm

        path = settings.paths.raw / "lm" / LM_FILENAME
        sha = _sha256(path)
        if cfg.lm_dictionary_sha256 and sha != cfg.lm_dictionary_sha256:
            raise ValueError(f"{path}: sha256 {sha} differs from the pinned dictionary")
        lm = load_lm(path)
        return LMScorer(lm, lm_fingerprint(sha, lm))
    # The model is pinned and cached locally: never reach the Hub during a scoring run.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from nsa.text import finbert

    model = finbert.ensure_onnx(settings)
    tok = finbert.load_tokenizer(cfg.finbert_repo, cfg.finbert_revision)
    inner = finbert.FinBertScorer(
        model, tok, cfg.max_length, batch_size, threads, sort_by_length=True
    )
    fp = finbert.model_fingerprint(model, max_length=cfg.max_length)
    return FinBertCacheScorer(inner, fp)


# --------------------------------------------------------------------------------------------
# Scope
# --------------------------------------------------------------------------------------------


def scope_universe(members: pd.DataFrame) -> set[str]:
    """Canonical tickers in scope: every ticker of ``members`` (``session, ticker`` rows over
    the study window) plus the five FAANG names."""
    return set(members["ticker"].dropna()) | set(FAANG)


def scope_table(keyed: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    """Distinct headlines to score: ``headline_hash, title_norm, first_session``.

    ``keyed`` holds filtered rows with ``headline_hash, title_norm, ticker`` (canonical) and
    ``session``. Rows without a session, or on a ticker outside ``universe``, are out of scope.
    ``first_session`` is the earliest in-scope session of the headline.
    """
    rows = keyed[keyed["session"].notna() & keyed["ticker"].isin(universe)]
    out = (
        rows.groupby("headline_hash", sort=True)
        .agg(title_norm=("title_norm", "first"), first_session=("session", "min"))
        .reset_index()
    )
    return out[CANDIDATE_COLUMNS]


SCOPE_VARIANTS = ("rule", "max3", "nofilter")
ROW_COLUMNS = ["headline_hash", "ticker", "session", "source_file", "ts_source", "ticker_raw"]


def load_members(settings: Settings) -> pd.DataFrame:
    """``session, ticker``: one row per canonical S&P 500 member on each NYSE session of
    ``[dates.dev_start, dates.data_end]`` (constituents file; no prices)."""
    from nsa.data import loaders
    from nsa.data.coverage import membership_panel, panel_sessions
    from nsa.data.universe import load_constituents

    sessions = panel_sessions(settings.dates.dev_start, settings.dates.data_end)
    members = membership_panel(
        load_constituents(loaders.constituents_path(settings)),
        sessions,
        loaders.ticker_map(settings),
    )
    members = members[members["session"] >= pd.Timestamp(settings.dates.dev_start)]
    return members.reset_index(drop=True)


def load_scope_keyed(settings: Settings) -> tuple[pd.DataFrame, set[str]]:
    """All keyed headline rows (via ``nsa.data.loaders``; ``session`` and canonical ``ticker``
    over ``[dates.dev_start, dates.data_end]``, titles included) and the ticker universe
    (members over that window plus FAANG). Headlines only: no prices or returns."""
    from nsa.data import loaders
    from nsa.data.coverage import panel_sessions
    from nsa.text import repeats

    tmap = loaders.ticker_map(settings)
    sessions = panel_sessions(settings.dates.dev_start, settings.dates.data_end)
    columns = [*repeats.NEWS_COLUMNS, "title", "title_norm"]
    keyed = repeats.load_keyed_news(settings, sessions=sessions, ticker_map=tmap, columns=columns)
    return keyed, scope_universe(load_members(settings))


def scope_rows(
    settings: Settings,
    keyed: pd.DataFrame,
    universe: set[str],
    *,
    variant: str = "rule",
    columns: list[str] | None = ROW_COLUMNS,
) -> pd.DataFrame:
    """Rows of ``keyed`` kept by the repeated-headline filter, with a session and a ticker in
    ``universe``. ``variant``: ``rule`` (configured ``text.repeated_headline_*``, canonical),
    ``max3`` (n_tickers <= 3, no rescue) or ``nofilter``. ``n_tickers`` is counted on the whole
    of ``keyed``, as :func:`nsa.text.repeats.filter_repeated` requires."""
    from nsa.data.download import sp500_names_path
    from nsa.text import repeats
    from nsa.text.names import load_name_table

    if variant not in SCOPE_VARIANTS:
        raise ValueError(f"variant must be one of {SCOPE_VARIANTS}, got {variant!r}")
    cfg = settings.text
    if variant == "rule":
        max_tickers = cfg.repeated_headline_max_tickers
        rescue = cfg.repeated_headline_rescue_max if cfg.repeated_headline_rescue else None
    else:
        max_tickers, rescue = (3 if variant == "max3" else None), None
    names = None
    if rescue is not None:
        raw = settings.paths.raw
        names = load_name_table(
            [sp500_names_path(raw, c) for c in settings.sources.sp500_names_commits]
        )
    kept, _ = repeats.filter_repeated(keyed, max_tickers, rescue_max=rescue, name_table=names)
    kept = kept[kept["session"].notna() & kept["ticker"].isin(universe)]
    return kept[columns] if columns is not None else kept


def load_scope(settings: Settings) -> pd.DataFrame:
    """:func:`scope_table` of all headlines (via ``nsa.data.loaders``) after the configured
    repeated-headline rule; members over ``[dates.dev_start, dates.data_end]`` plus FAANG."""
    keyed, universe = load_scope_keyed(settings)
    rows = scope_rows(settings, keyed, universe, columns=None)
    return scope_table(rows, universe)


# --------------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------------


def cache_dir(settings: Settings, method: str) -> Path:
    return settings.paths.interim / "scores" / method


def _parts(directory: Path) -> list[Path]:
    return sorted(directory.glob(_PART_GLOB)) if directory.exists() else []


def _fp_json(fp: dict) -> str:
    return json.dumps(fp, sort_keys=True, default=str)


def part_fingerprint(path: Path) -> dict:
    """Fingerprint stored in a cache part's Parquet metadata."""
    meta = pq.read_schema(path).metadata or {}
    if _META_KEY not in meta:
        raise ScoreCacheMismatchError(f"{path} carries no scoring fingerprint")
    return json.loads(meta[_META_KEY])["fingerprint"]


_QUANTIZATION = {"fp32": "none", "int8": "dynamic-int8"}


def pinned_fingerprint(settings: Settings, method: str) -> dict:
    """The fingerprint entries the config pins: LM ``dictionary_sha256``
    (``text.lm_dictionary_sha256``); FinBERT ``repo``, ``revision`` and ``quantization``
    (``text.finbert_repo``, ``text.finbert_revision``, ``text.finbert_precision``)."""
    _check_method(method)
    cfg = settings.text
    if method == "lm":
        return {"dictionary_sha256": cfg.lm_dictionary_sha256}
    return {
        "repo": cfg.finbert_repo,
        "revision": cfg.finbert_revision,
        "quantization": _QUANTIZATION.get(cfg.finbert_precision, cfg.finbert_precision),
    }


def cache_fingerprint(settings: Settings, method: str) -> dict | None:
    """The one fingerprint of the cached parts of ``method`` (``None`` for an empty cache).

    Raises :class:`ScoreCacheMismatchError` when the parts carry more than one fingerprint, or
    when it disagrees with :func:`pinned_fingerprint` (scores made off the pinned model or
    dictionary are never used).
    """
    directory = cache_dir(settings, method)
    parts = _parts(directory)
    if not parts:
        return None
    seen = {_fp_json(part_fingerprint(p)) for p in parts}
    if len(seen) > 1:
        raise ScoreCacheMismatchError(f"{directory} holds parts with more than one fingerprint")
    fp = part_fingerprint(parts[0])
    bad = {
        k: {"cache": fp.get(k), "pinned": v}
        for k, v in pinned_fingerprint(settings, method).items()
        if fp.get(k) != v
    }
    if bad:
        raise ScoreCacheMismatchError(f"{directory} was not scored under the pinned config: {bad}")
    return fp


def load_scores(
    settings: Settings, method: str, columns: list[str] | None = None, *, verify: bool = True
) -> pd.DataFrame:
    """All cached scores of ``method`` (one row per ``headline_hash``).

    ``verify`` (default) first checks the cache with :func:`cache_fingerprint` (one fingerprint,
    matching the config's pinned FinBERT revision or LM dictionary sha256). Only the scoring
    run itself, which compares parts with its own scorer, passes ``verify=False``.
    """
    _check_method(method)
    if verify:
        cache_fingerprint(settings, method)
    parts = _parts(cache_dir(settings, method))
    if not parts:
        return pd.DataFrame(columns=columns or KEY_COLUMNS)
    out = pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)
    if "headline_hash" in out and not out["headline_hash"].is_unique:
        n_dup = int(out["headline_hash"].duplicated().sum())
        raise ScoreCacheCorruptError(
            f"duplicate headline_hash in {cache_dir(settings, method)} ({n_dup:,} repeated rows)"
        )
    return out


def _write_part(frame: pd.DataFrame, path: Path, meta: dict) -> None:
    """Write ``frame`` to ``path`` atomically (temporary file, then rename).

    Refuses (``FileExistsError``) to replace an existing part: parts are never overwritten.
    """
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta, default=str).encode()}
    )
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        pq.write_table(table, tmp)
        if path.exists():
            raise FileExistsError(f"{path} already exists; cache parts are never overwritten")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


@contextmanager
def _run_lock(directory: Path) -> Iterator[None]:
    """Hold ``directory/.lock`` (exclusive create) for the duration of a run."""
    lock = directory / _LOCK_NAME
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ScoreCacheLockedError(
            f"{lock} exists: another scoring run is using {directory}. If no run is active "
            "(a killed run leaves its lock behind), delete the lock file and retry."
        ) from None
    try:
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------


@dataclass
class ScoringReport:
    method: str
    n_candidates: int
    n_cached_before: int
    n_scored: int
    n_failed: int
    seconds: float
    n_chunks: int = 0
    n_cached_after: int = 0
    scoring_seconds: float = 0.0
    fingerprint: dict = field(default_factory=dict)

    @property
    def titles_per_s(self) -> float | None:
        """Headlines per second of scoring and writing (scope loading excluded)."""
        if self.scoring_seconds <= 0 or not self.n_scored:
            return None
        return self.n_scored / self.scoring_seconds

    def to_dict(self) -> dict:
        return {**asdict(self), "titles_per_s": self.titles_per_s}


def _check_method(method: str) -> None:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def _valid_title(t: object) -> bool:
    return isinstance(t, str) and bool(t.strip())


def score_headlines(
    settings: Settings,
    method: str,
    *,
    limit: int | None = None,
    scorer: Scorer | None = None,
    candidates: pd.DataFrame | None = None,
    chunk_size: int | None = None,
    progress: Callable[[dict], None] | None = None,
) -> ScoringReport:
    """Score in-scope headlines not yet in the ``method`` cache, chunk by chunk.

    ``limit`` caps the number of headlines scored in this run (the rest wait for the next).
    ``candidates`` (default :func:`load_scope`) and ``scorer`` (default :func:`build_scorer`)
    can be injected. Titles that are missing or blank are never scored and count as
    ``n_failed``. ``progress`` receives a dict after each chunk. Raises
    :class:`ScoreCacheMismatchError` if a cached part has another fingerprint and
    :class:`ScoreCacheLockedError` if another run holds the cache lock.
    """
    _check_method(method)
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    chunk_size = chunk_size or DEFAULT_CHUNK[method]
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    t0 = time.perf_counter()
    if scorer is None:
        scorer = build_scorer(settings, method)
    directory = cache_dir(settings, method)
    directory.mkdir(parents=True, exist_ok=True)
    with _run_lock(directory):
        return _score_locked(
            settings, method, scorer, directory, candidates, limit, chunk_size, progress, t0
        )


def _score_locked(
    settings: Settings,
    method: str,
    scorer: Scorer,
    directory: Path,
    candidates: pd.DataFrame | None,
    limit: int | None,
    chunk_size: int,
    progress: Callable[[dict], None] | None,
    t0: float,
) -> ScoringReport:
    fingerprint = scorer.fingerprint()
    parts = _parts(directory)
    for part in parts:
        if _fp_json(part_fingerprint(part)) != _fp_json(fingerprint):
            raise ScoreCacheMismatchError(
                f"{part} was scored under another fingerprint than the current scorer "
                f"({part_fingerprint(part)} vs {fingerprint}); refusing to mix scores. "
                f"Move {directory} away to rescore."
            )
    # Only now (lock held, fingerprint accepted) remove temp files left by a killed run.
    for stray in directory.glob(".part-*.tmp"):
        stray.unlink()
    # Parts were just checked against this scorer's own fingerprint.
    cached = load_scores(settings, method, columns=["headline_hash"], verify=False)
    cached_set = set(cached["headline_hash"])
    if candidates is None:
        candidates = load_scope(settings)
    candidates = candidates.drop_duplicates("headline_hash")
    todo = candidates[~candidates["headline_hash"].isin(cached_set)]
    valid = todo["title_norm"].map(_valid_title).astype(bool)
    n_failed = int((~valid).sum())
    todo = todo[valid].sort_values("headline_hash", kind="stable")
    if limit is not None:
        todo = todo.head(limit)
    next_idx = 1 + max((int(p.stem.split("-")[1]) for p in parts), default=-1)
    n_scored = n_chunks = 0
    total = len(todo)
    t_score = time.perf_counter()
    for start in range(0, total, chunk_size):
        chunk = todo.iloc[start : start + chunk_size]
        titles = chunk["title_norm"].tolist()
        scores = scorer.score(titles)
        if len(scores) != len(chunk):
            raise RuntimeError(f"scorer returned {len(scores)} rows for {len(chunk)} titles")
        frame = pd.concat(
            [chunk[KEY_COLUMNS].reset_index(drop=True), scores.reset_index(drop=True)], axis=1
        )
        meta = {"method": method, "fingerprint": fingerprint, "columns": list(frame.columns)}
        _write_part(frame, directory / f"part-{next_idx:05d}.parquet", meta)
        next_idx += 1
        n_scored += len(chunk)
        n_chunks += 1
        if progress is not None:
            elapsed = time.perf_counter() - t_score
            progress(
                {
                    "method": method,
                    "chunks_done": n_chunks,
                    "scored": n_scored,
                    "remaining": total - n_scored,
                    "seconds": elapsed,
                }
            )
    return ScoringReport(
        method=method,
        n_candidates=int(len(candidates)),
        n_cached_before=int(candidates["headline_hash"].isin(cached_set).sum()),
        n_scored=n_scored,
        n_failed=n_failed,
        seconds=time.perf_counter() - t0,
        n_chunks=n_chunks,
        n_cached_after=len(cached_set) + n_scored,
        scoring_seconds=time.perf_counter() - t_score,
        fingerprint=fingerprint,
    )
