"""Resumable, cached headline scoring (fake scorers; no model, no processed data)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from nsa.config import Settings, load_settings
from nsa.data.news import headline_hash, normalize_title
from nsa.text import scoring
from nsa.text.lexicon import LMDictionary


def _settings(root: Path) -> Settings:
    s = load_settings()
    paths = s.paths.model_copy(
        update={
            "root": root,
            "raw": root / "data" / "raw",
            "interim": root / "data" / "interim",
            "processed": root / "data" / "processed",
            "results": root / "results",
            "reports": root / "reports",
        }
    )
    return s.model_copy(update={"paths": paths})


@pytest.fixture
def settings(tmp_path) -> Settings:
    return _settings(tmp_path)


class FakeScorer:
    """Scores a title by its length; records every call; can fail on the n-th call."""

    method = "fake"

    def __init__(self, tag: str = "v1", fail_on_call: int | None = None) -> None:
        self.tag = tag
        self.fail_on_call = fail_on_call
        self.calls: list[list[str]] = []

    def fingerprint(self) -> dict:
        return {"scorer": "fake", "tag": self.tag}

    def score(self, titles: list[str]) -> pd.DataFrame:
        self.calls.append(list(titles))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("simulated crash in the middle of a chunk")
        return pd.DataFrame({"score": [float(len(t)) for t in titles], "model_revision": self.tag})

    @property
    def seen(self) -> list[str]:
        return [t for call in self.calls for t in call]


def _candidates(titles: list[str | None]) -> pd.DataFrame:
    hashes = [
        headline_hash(t) if isinstance(t, str) else f"nohash{i}" for i, t in enumerate(titles)
    ]
    return pd.DataFrame(
        {
            "headline_hash": hashes,
            "title_norm": titles,
            "first_session": pd.Timestamp("2015-03-02"),
        }
    )


TITLES = [f"headline number {i} about company {i % 3}" for i in range(10)]


def _cache(settings: Settings, method: str = "lm") -> pd.DataFrame:
    # Fake scorers carry no pinned fingerprint: skip the config check.
    return scoring.load_scores(settings, method, verify=False)


def _part_files(settings: Settings, method: str = "lm") -> list[Path]:
    return sorted(scoring.cache_dir(settings, method).iterdir())


# --------------------------------------------------------------------------------------------
# Resume and atomic chunks
# --------------------------------------------------------------------------------------------


def test_resume_does_not_rescore(settings):
    cands = _candidates(TITLES)
    first = FakeScorer()
    rep1 = scoring.score_headlines(
        settings, "lm", limit=4, scorer=first, candidates=cands, chunk_size=3
    )
    assert (rep1.n_candidates, rep1.n_cached_before, rep1.n_scored, rep1.n_failed) == (10, 0, 4, 0)
    assert len(first.seen) == 4
    assert len(_cache(settings)) == 4

    second = FakeScorer()
    rep2 = scoring.score_headlines(settings, "lm", scorer=second, candidates=cands, chunk_size=3)
    assert (rep2.n_candidates, rep2.n_cached_before, rep2.n_scored) == (10, 4, 6)
    assert set(second.seen).isdisjoint(first.seen)
    assert sorted(first.seen + second.seen) == sorted(TITLES)

    cache = _cache(settings)
    assert len(cache) == 10 and cache["headline_hash"].is_unique
    assert set(cache["headline_hash"]) == set(cands["headline_hash"])
    # A third run has nothing left to do.
    third = FakeScorer()
    rep3 = scoring.score_headlines(settings, "lm", scorer=third, candidates=cands, chunk_size=3)
    assert (rep3.n_cached_before, rep3.n_scored) == (10, 0)
    assert third.calls == []


def test_interrupted_batch_not_half_written(settings):
    cands = _candidates(TITLES)
    crashing = FakeScorer(fail_on_call=2)
    with pytest.raises(RuntimeError, match="simulated crash"):
        scoring.score_headlines(settings, "lm", scorer=crashing, candidates=cands, chunk_size=3)
    # Only the first, complete chunk is in the cache; nothing of the second one.
    files = _part_files(settings)
    assert [f.name for f in files] == ["part-00000.parquet"]
    assert len(_cache(settings)) == 3

    resumed = FakeScorer()
    rep = scoring.score_headlines(settings, "lm", scorer=resumed, candidates=cands, chunk_size=3)
    assert (rep.n_cached_before, rep.n_scored) == (3, 7)
    assert set(resumed.seen).isdisjoint(crashing.calls[0])
    cache = _cache(settings)
    assert len(cache) == 10 and cache["headline_hash"].is_unique


def test_crash_while_writing_leaves_no_part(settings, monkeypatch):
    cands = _candidates(TITLES)
    real_write = pq.write_table

    def broken_write(table, where, **kw):
        Path(where).write_bytes(b"half a parquet file")
        raise OSError("disk full")

    monkeypatch.setattr(scoring.pq, "write_table", broken_write)
    with pytest.raises(OSError, match="disk full"):
        scoring.score_headlines(settings, "lm", scorer=FakeScorer(), candidates=cands, chunk_size=3)
    assert not list(scoring.cache_dir(settings, "lm").glob("part-*.parquet"))

    monkeypatch.setattr(scoring.pq, "write_table", real_write)
    # A stray temporary file from a killed process is ignored and removed on the next run.
    stray = scoring.cache_dir(settings, "lm") / ".part-00007.parquet.tmp"
    stray.write_bytes(b"junk")
    rep = scoring.score_headlines(settings, "lm", scorer=FakeScorer(), candidates=cands)
    assert rep.n_scored == 10
    assert not stray.exists()
    assert len(_cache(settings)) == 10


def test_same_normalized_title_shares_score(settings):
    raw = ["Apple  Beats Estimates", "apple beats estimates ", "APPLE BEATS ESTIMATES"]
    keyed = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "AAPL"],
            "session": pd.to_datetime(["2015-03-02", "2015-03-03", "2016-01-05"]),
            "title_norm": [normalize_title(t) for t in raw],
        }
    )
    keyed["headline_hash"] = keyed["title_norm"].map(headline_hash)
    cands = scoring.scope_table(keyed, {"AAPL"})
    assert len(cands) == 1
    assert cands["first_session"].iloc[0] == pd.Timestamp("2015-03-02")

    fake = FakeScorer()
    rep = scoring.score_headlines(settings, "lm", scorer=fake, candidates=cands)
    assert rep.n_scored == 1 and fake.seen == ["apple beats estimates"]
    joined = keyed.merge(_cache(settings), on="headline_hash", how="left")
    assert joined["score"].notna().all() and joined["score"].nunique() == 1


def test_scope_includes_faang_and_members_only():
    keyed = pd.DataFrame(
        {
            "ticker": ["AAPL", "XYZ", "NOPE", "XYZ", None, "XYZ"],
            "session": pd.to_datetime(
                ["2015-01-05", "2022-03-01", "2015-01-05", None, "2015-01-05", "2012-01-04"]
            ),
            "title_norm": [
                "faang news",
                "member news",
                "other news",
                "no session",
                "no ticker",
                "member news",
            ],
        }
    )
    keyed["headline_hash"] = keyed["title_norm"].map(headline_hash)
    members = pd.DataFrame(
        {"session": pd.to_datetime(["2013-01-02", "2014-01-02"]), "ticker": ["XYZ", "XYZ"]}
    )
    universe = scoring.scope_universe(members)
    assert {"AAPL", "AMZN", "META", "NFLX", "GOOGL", "XYZ"} == universe
    cands = scoring.scope_table(keyed, universe)
    assert sorted(cands["title_norm"]) == ["faang news", "member news"]
    assert list(cands.columns) == ["headline_hash", "title_norm", "first_session"]
    member = cands.set_index("title_norm").loc["member news", "first_session"]
    assert member == pd.Timestamp("2012-01-04")  # earliest session; holdout rows are in scope too


def test_fingerprint_mismatch_refuses_to_resume(settings):
    cands = _candidates(TITLES)
    scoring.score_headlines(settings, "lm", limit=4, scorer=FakeScorer("v1"), candidates=cands)
    before = {p.name: p.stat().st_mtime_ns for p in _part_files(settings)}
    other = FakeScorer("v2")
    with pytest.raises(scoring.ScoreCacheMismatchError, match="fingerprint"):
        scoring.score_headlines(settings, "lm", scorer=other, candidates=cands)
    assert other.calls == []
    assert {p.name: p.stat().st_mtime_ns for p in _part_files(settings)} == before
    # Each part stores the fingerprint it was scored with.
    assert scoring.part_fingerprint(_part_files(settings)[0]) == {"scorer": "fake", "tag": "v1"}


def test_missing_titles_are_counted_failed(settings):
    titles = ["good headline", None, np.nan, "", "   ", "another headline"]
    cands = _candidates(titles)
    fake = FakeScorer()
    rep = scoring.score_headlines(settings, "lm", scorer=fake, candidates=cands)
    assert (rep.n_candidates, rep.n_scored, rep.n_failed) == (6, 2, 4)
    assert sorted(fake.seen) == ["another headline", "good headline"]
    assert len(_cache(settings)) == 2


def test_unknown_method_raises(settings):
    with pytest.raises(ValueError, match="method"):
        scoring.score_headlines(settings, "vader", scorer=FakeScorer(), candidates=_candidates([]))


def test_report_fields(settings):
    rep = scoring.score_headlines(
        settings, "lm", scorer=FakeScorer(), candidates=_candidates(TITLES), chunk_size=4
    )
    d = rep.to_dict()
    for key in ("n_candidates", "n_cached_before", "n_scored", "n_failed", "seconds"):
        assert key in d
    assert d["n_chunks"] == 3
    assert d["method"] == "lm"
    assert d["fingerprint"] == {"scorer": "fake", "tag": "v1"}


# --------------------------------------------------------------------------------------------
# Scorer adapters
# --------------------------------------------------------------------------------------------


def test_lm_scorer_columns():
    lm = LMDictionary(positive=frozenset({"good", "best"}), negative=frozenset({"despite"}))
    scorer = scoring.LMScorer(lm, {"dictionary_sha256": "abc"})
    out = scorer.score(["good results despite weak sales", "best buy shares rise"])
    assert list(out.columns) == [
        "n_tokens",
        "n_pos",
        "n_neg",
        "lm_score",
        "lm_score_headline",
        "score",
        "model_revision",
    ]
    assert out["score"].tolist() == out["lm_score"].tolist() == [0.0, 1.0]
    # The headline variant drops "despite" and masks "best buy".
    assert out["lm_score_headline"].tolist() == [1.0, 0.0]
    assert scorer.fingerprint()["dictionary_sha256"] == "abc"


class _FakeFinBert:
    labels = ["neutral", "positive", "negative"]

    def score(self, titles):
        return np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (len(titles), 1))


def test_finbert_adapter_maps_labels():
    scorer = scoring.FinBertCacheScorer(_FakeFinBert(), {"revision": "0bc2ac10dda6xxxx"})
    out = scorer.score(["a", "b"])
    # Probability columns follow the model's label order; score = p_pos - p_neg.
    assert list(out.columns) == ["p_neu", "p_pos", "p_neg", "score", "model_revision"]
    np.testing.assert_allclose(out["p_pos"], 0.3)
    np.testing.assert_allclose(out["p_neg"], 0.2)
    np.testing.assert_allclose(out["score"], 0.1, atol=1e-6)
    assert (out["model_revision"] == "0bc2ac10dda6xxxx").all()


# --------------------------------------------------------------------------------------------
# Cache safety (Task 10 review minors)
# --------------------------------------------------------------------------------------------


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def test_run_lock_refuses_concurrent_run(settings):
    cands = _candidates(TITLES)
    directory = scoring.cache_dir(settings, "lm")
    directory.mkdir(parents=True)
    (directory / ".lock").write_text("12345", encoding="utf-8")
    fake = FakeScorer()
    with pytest.raises(scoring.ScoreCacheLockedError, match="lock"):
        scoring.score_headlines(settings, "lm", scorer=fake, candidates=cands)
    assert fake.calls == []
    assert [p.name for p in directory.iterdir()] == [".lock"]  # the other run's lock is kept


def test_run_lock_closes_fd_and_removes_lock_when_write_fails(tmp_path, monkeypatch):
    closed: list[int] = []
    real_close = os.close

    def boom(fd, data):
        raise OSError("disk full")

    def spy_close(fd):
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(scoring.os, "write", boom)
    monkeypatch.setattr(scoring.os, "close", spy_close)
    with pytest.raises(OSError, match="disk full"), scoring._run_lock(tmp_path):
        pass
    assert len(closed) == 1
    assert not (tmp_path / ".lock").exists()


def test_run_lock_released_after_success_and_failure(settings):
    cands = _candidates(TITLES)
    directory = scoring.cache_dir(settings, "lm")
    scoring.score_headlines(settings, "lm", scorer=FakeScorer(), candidates=cands, limit=3)
    assert not (directory / ".lock").exists()
    with pytest.raises(RuntimeError, match="simulated crash"):
        scoring.score_headlines(
            settings, "lm", scorer=FakeScorer(fail_on_call=1), candidates=cands, chunk_size=3
        )
    assert not (directory / ".lock").exists()


def test_write_part_refuses_to_overwrite(settings, tmp_path):
    frame = pd.DataFrame({"headline_hash": ["a"], "title_norm": ["t"], "score": [1.0]})
    path = tmp_path / "part-00000.parquet"
    scoring._write_part(frame, path, {"fingerprint": {}})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        scoring._write_part(frame.assign(score=2.0), path, {"fingerprint": {}})
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["part-00000.parquet"]


def test_duplicate_hash_across_parts_is_corruption(settings):
    cands = _candidates(TITLES)
    scoring.score_headlines(settings, "lm", scorer=FakeScorer(), candidates=cands, chunk_size=5)
    directory = scoring.cache_dir(settings, "lm")
    first = directory / "part-00000.parquet"
    (directory / "part-00002.parquet").write_bytes(first.read_bytes())  # same hashes again
    with pytest.raises(scoring.ScoreCacheCorruptError, match="duplicate headline_hash"):
        scoring.load_scores(settings, "lm", verify=False)
    assert not issubclass(scoring.ScoreCacheCorruptError, scoring.ScoreCacheMismatchError)


def test_refused_run_leaves_folder_unchanged(settings):
    cands = _candidates(TITLES)
    scoring.score_headlines(settings, "lm", limit=4, scorer=FakeScorer("v1"), candidates=cands)
    directory = scoring.cache_dir(settings, "lm")
    (directory / ".part-00009.parquet.tmp").write_bytes(b"maybe another run's temp file")
    before = _snapshot(directory)
    with pytest.raises(scoring.ScoreCacheMismatchError):
        scoring.score_headlines(settings, "lm", scorer=FakeScorer("v2"), candidates=cands)
    assert _snapshot(directory) == before


def test_build_scorer_finbert_sets_hf_offline(settings, monkeypatch):
    from nsa.text import finbert

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}

    def fake_tokenizer(repo, revision):
        seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
        return object()

    class Inner:
        labels = ["positive", "negative", "neutral"]

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(finbert, "ensure_onnx", lambda s: Path("model.onnx"))
    monkeypatch.setattr(finbert, "load_tokenizer", fake_tokenizer)
    monkeypatch.setattr(finbert, "FinBertScorer", Inner)
    monkeypatch.setattr(finbert, "model_fingerprint", lambda m, max_length: {"revision": "x"})
    scorer = scoring.build_scorer(settings, "finbert")
    assert isinstance(scorer, scoring.FinBertCacheScorer)
    assert seen["offline"] == "1"
    # An explicit user setting is respected.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    scoring.build_scorer(settings, "finbert")
    assert seen["offline"] == "0"


# --------------------------------------------------------------------------------------------
# Pinned fingerprints (config) on load
# --------------------------------------------------------------------------------------------


class PinnedScorer(FakeScorer):
    def __init__(self, fp: dict) -> None:
        super().__init__()
        self.fp = fp

    def fingerprint(self) -> dict:
        return dict(self.fp)


def _pinned_fp(settings: Settings, method: str, **override) -> dict:
    cfg = settings.text
    if method == "lm":
        fp = {"scorer": "loughran-mcdonald", "dictionary_sha256": cfg.lm_dictionary_sha256}
    else:
        fp = {"repo": cfg.finbert_repo, "revision": cfg.finbert_revision, "quantization": "none"}
    return {**fp, **override}


@pytest.mark.parametrize("method", ["lm", "finbert"])
def test_load_scores_accepts_the_pinned_fingerprint(settings, method):
    cands = _candidates(TITLES[:3])
    fp = _pinned_fp(settings, method)
    scoring.score_headlines(settings, method, scorer=PinnedScorer(fp), candidates=cands)
    assert len(scoring.load_scores(settings, method)) == 3
    assert scoring.cache_fingerprint(settings, method) == fp


@pytest.mark.parametrize(
    ("method", "override"),
    [
        ("lm", {"dictionary_sha256": "0" * 64}),
        ("finbert", {"revision": "deadbeef"}),
        ("finbert", {"quantization": "dynamic-int8"}),
        ("finbert", {"repo": "someone/else"}),
    ],
)
def test_load_scores_refuses_a_cache_scored_off_the_pinned_config(settings, method, override):
    cands = _candidates(TITLES[:3])
    fp = _pinned_fp(settings, method, **override)
    scoring.score_headlines(settings, method, scorer=PinnedScorer(fp), candidates=cands)
    with pytest.raises(scoring.ScoreCacheMismatchError, match="pinned config"):
        scoring.load_scores(settings, method)
    with pytest.raises(scoring.ScoreCacheMismatchError, match="pinned config"):
        scoring.cache_fingerprint(settings, method)


def test_load_scores_refuses_mixed_fingerprints(settings):
    fp = _pinned_fp(settings, "lm")
    scoring.score_headlines(
        settings, "lm", scorer=PinnedScorer(fp), candidates=_candidates(TITLES[:3])
    )
    # A part written under another (also pinned-compatible) fingerprint.
    other = {**fp, "negation_window": 99}
    part = scoring.cache_dir(settings, "lm") / "part-00000.parquet"
    frame = pd.read_parquet(part)
    scoring._write_part(
        frame.assign(headline_hash=frame["headline_hash"] + "x"),
        part.with_name("part-00001.parquet"),
        {"fingerprint": other},
    )
    with pytest.raises(scoring.ScoreCacheMismatchError, match="more than one fingerprint"):
        scoring.load_scores(settings, "lm")


def test_score_table_and_panel_report_carry_the_fingerprints(settings):
    from nsa.features import sentiment

    for method in ("lm", "finbert"):
        scorer = PinnedScorer(_pinned_fp(settings, method))
        base = scorer.score

        def score(titles, base=base, method=method):
            out = base(titles)
            if method == "lm":
                out["lm_score"] = out["score"]
                out["lm_score_headline"] = out["score"]
            return out

        scorer.score = score
        scoring.score_headlines(settings, method, scorer=scorer, candidates=_candidates(TITLES))
    table = sentiment.score_table(settings)
    assert set(table["method"]) == {"lm", "lm_headline", "finbert"}
    fps = sentiment.score_fingerprints(settings)
    assert fps == {m: _pinned_fp(settings, m) for m in ("lm", "finbert")}
    # A cache scored off the pinned model is refused by score_table itself.
    bad = scoring.cache_dir(settings, "finbert") / "part-00000.parquet"
    frame = pd.read_parquet(bad)
    bad.unlink()
    off = {**_pinned_fp(settings, "finbert"), "revision": "other"}
    scoring._write_part(frame, bad, {"fingerprint": off})
    with pytest.raises(scoring.ScoreCacheMismatchError):
        sentiment.score_table(settings)
