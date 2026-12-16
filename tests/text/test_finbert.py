"""FinBERT ONNX export, scorer (fp32 canonical, int8 optional) and parity with PyTorch fp32.

Fast tests use a tiny random BERT built in ``tmp_path`` (no network). The slow parity test uses
the pinned ProsusAI/finbert revision and development headlines from ``data/processed``.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nsa.text import finbert

TINY_VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    *"stock shares rise fall beats misses earnings guidance profit loss ceo resigns apple "
    "raises cuts strong weak record low high quarter sales after amid probe".split(),
]
TITLES = [
    "apple beats earnings",
    "stock",
    "shares fall after ceo resigns amid probe",
    "record quarter sales rise",
    "weak guidance cuts profit , shares fall to record low after earnings misses",
    "loss",
    "strong",
]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> dict:
    """Tiny BERT classifier with a non-standard label order, its tokenizer and ONNX export."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    root = tmp_path_factory.mktemp("tiny")
    model_dir = root / "model"
    model_dir.mkdir()
    vocab = model_dir / "vocab.txt"
    vocab.write_text("\n".join(TINY_VOCAB) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    tok.save_pretrained(model_dir)
    torch.manual_seed(0)
    cfg = BertConfig(
        vocab_size=len(TINY_VOCAB),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
        num_labels=3,
        id2label={0: "neutral", 1: "Positive", 2: "NEGATIVE"},
        label2id={"neutral": 0, "Positive": 1, "NEGATIVE": 2},
    )
    BertForSequenceClassification(cfg).eval().save_pretrained(model_dir)
    out_dir = root / "onnx"
    int8 = finbert.export_onnx(str(model_dir), None, out_dir)
    tok = finbert.load_tokenizer(str(model_dir))
    return {"model_dir": str(model_dir), "int8": int8, "tok": tok}


def test_label_order_from_config(tiny):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(tiny["model_dir"])
    assert finbert.labels_from_config(cfg) == ["neutral", "positive", "negative"]
    # The exported models carry the config's order; the scorer reads it, never assumes it.
    scorer = finbert.FinBertScorer(tiny["int8"], tiny["tok"])
    assert scorer.labels == ["neutral", "positive", "negative"]
    fp32 = finbert.FinBertScorer(finbert.fp32_path(tiny["int8"]), tiny["tok"])
    ref = finbert.torch_probs(tiny["model_dir"], None, TITLES, max_length=64)
    np.testing.assert_allclose(fp32.score(TITLES), ref, atol=1e-5)
    pol = finbert.polarity(ref, scorer.labels)
    np.testing.assert_allclose(pol, ref[:, 1] - ref[:, 2])


def test_labels_from_config_rejects_unknown_set():
    class Cfg:
        id2label = {0: "up", 1: "down", 2: "neutral"}

    with pytest.raises(ValueError, match="labels"):
        finbert.labels_from_config(Cfg())


def test_export_writes_fp32_and_int8(tiny):
    int8 = Path(tiny["int8"])
    fp32 = finbert.fp32_path(int8)
    assert int8.exists() and fp32.exists()
    assert int8.suffix == ".onnx" and "int8" in int8.name
    assert int8.stat().st_size < fp32.stat().st_size
    meta = finbert.model_metadata(int8)
    assert meta["labels"] == ["neutral", "positive", "negative"]
    assert meta["quantization"] == "dynamic-int8"
    assert finbert.model_metadata(fp32)["quantization"] == "none"


def test_scores_are_probabilities(tiny):
    scorer = finbert.FinBertScorer(tiny["int8"], tiny["tok"], batch_size=3)
    out = scorer.score(TITLES)
    assert out.shape == (len(TITLES), 3)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-5)
    assert finbert.FinBertScorer(tiny["int8"], tiny["tok"]).score([]).shape == (0, 3)


def test_length_sorted_batches_keep_each_score(tiny):
    """Sorting by token length (less padding) must not change any title's score or order.

    Checked exactly on the fp32 model: there a title's output does not depend on its batch.
    """
    titles = TITLES * 5
    fp32 = finbert.fp32_path(tiny["int8"])
    kw = {"batch_size": 4, "threads": 1}
    plain = finbert.FinBertScorer(fp32, tiny["tok"], sort_by_length=False, **kw)
    srt = finbert.FinBertScorer(fp32, tiny["tok"], sort_by_length=True, **kw)
    a, b = plain.score(titles), srt.score(titles)
    np.testing.assert_allclose(a, b, atol=1e-6)
    # Each title scored alone (no padding at all) gives the same result.
    one = finbert.FinBertScorer(fp32, tiny["tok"], batch_size=1, threads=1)
    np.testing.assert_allclose(one.score(titles), b, atol=1e-6)
    ref = finbert.torch_probs(tiny["model_dir"], None, titles)
    np.testing.assert_allclose(b, ref, atol=1e-5)


def test_int8_batch_effect_is_small(tiny):
    """Dynamic int8 quantizes activations with one scale per batch tensor, so a title's int8
    score depends slightly on its batch mates (and their padding); bound that effect."""
    titles = TITLES * 5
    kw = {"batch_size": 4, "threads": 1}
    plain = finbert.FinBertScorer(tiny["int8"], tiny["tok"], sort_by_length=False, **kw)
    srt = finbert.FinBertScorer(tiny["int8"], tiny["tok"], sort_by_length=True, **kw)
    a, b = plain.score(titles), srt.score(titles)
    np.testing.assert_allclose(a, b, atol=1e-3)
    # Same batches in, same scores out: the effect is deterministic.
    np.testing.assert_array_equal(srt.score(titles), b)


def test_truncation_at_max_length(tiny):
    """Titles are cut to max_length tokens: 200 words score like their first 6 words."""
    fp32 = finbert.fp32_path(tiny["int8"])
    scorer = finbert.FinBertScorer(fp32, tiny["tok"], max_length=8)
    long = " ".join(["stock", "falls", "after", "ceo", "resigns", "amid"] + ["probe"] * 200)
    short = "stock falls after ceo resigns amid"
    np.testing.assert_allclose(scorer.score([long]), scorer.score([short]), atol=1e-6)
    ref = finbert.torch_probs(tiny["model_dir"], None, [long], max_length=8)
    np.testing.assert_allclose(scorer.score([long]), ref, atol=1e-5)


def test_benchmark_reports_rate(tiny):
    scorer = finbert.FinBertScorer(tiny["int8"], tiny["tok"], batch_size=2)
    out = finbert.benchmark(scorer, TITLES)
    assert out["n_titles"] == len(TITLES)
    assert out["seconds"] > 0
    assert out["titles_per_s"] == pytest.approx(len(TITLES) / out["seconds"])
    assert out["batch_size"] == 2 and out["sort_by_length"] is True


def test_length_sorted_batches_keep_input_order(tiny):
    """A permuted input comes back permuted the same way, each score unchanged (1e-5)."""
    titles = TITLES * 3
    fp32 = finbert.fp32_path(tiny["int8"])
    srt = finbert.FinBertScorer(fp32, tiny["tok"], batch_size=4, sort_by_length=True)
    base = srt.score(titles)
    perm = np.random.default_rng(0).permutation(len(titles))
    np.testing.assert_allclose(srt.score([titles[i] for i in perm]), base[perm], atol=1e-5)


def _fake_settings(root: Path, precision: str = "fp32"):
    text = SimpleNamespace(
        finbert_repo="x/finbert",
        finbert_revision="0123456789abcdef",
        finbert_precision=precision,
        max_length=64,
    )
    return SimpleNamespace(text=text, paths=SimpleNamespace(interim=root))


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_ensure_onnx_returns_configured_precision(tmp_path, monkeypatch, precision):
    settings = _fake_settings(tmp_path, precision)
    fp32, int8 = finbert.onnx_paths(finbert.models_dir(settings), "0123456789abcdef")
    calls = []

    def fake_export(repo, revision, out_dir, *, max_length=64):
        calls.append(revision)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fp32.write_bytes(b"")
        int8.write_bytes(b"")
        return int8

    monkeypatch.setattr(finbert, "export_onnx", fake_export)
    expected = fp32 if precision == "fp32" else int8
    assert finbert.ensure_onnx(settings) == expected
    assert finbert.ensure_onnx(settings) == expected  # second call reuses the files
    assert calls == ["0123456789abcdef"]
    other = "int8" if precision == "fp32" else "fp32"
    assert finbert.ensure_onnx(settings, precision=other) == (int8 if other == "int8" else fp32)
    with pytest.raises(ValueError, match="precision"):
        finbert.ensure_onnx(settings, precision="fp16")


def _real_parity(precision: str) -> dict:
    """ONNX ``precision`` vs PyTorch fp32 on 5,000 development headlines (seed 2026)."""
    from nsa.config import load_settings

    settings = load_settings()
    cfg = settings.text
    titles = finbert.sample_dev_titles(settings, 5000, seed=2026)
    assert len(titles) == 5000
    model = finbert.ensure_onnx(settings, precision=precision)
    tok = finbert.load_tokenizer(cfg.finbert_repo, cfg.finbert_revision)
    scorer = finbert.FinBertScorer(model, tok, max_length=cfg.max_length)
    ref = finbert.torch_probs(
        cfg.finbert_repo, cfg.finbert_revision, titles, max_length=cfg.max_length
    )
    stats = finbert.parity_stats(scorer.score(titles), ref, scorer.labels)
    print(precision, stats)
    return stats


@pytest.mark.slow
def test_onnx_fp32_parity():
    """Canonical scorer (ONNX fp32, length-sorted batches) vs PyTorch fp32.

    Thresholds (plan, Review Focus 3): p99 of |delta(p_pos - p_neg)| < 0.02 and Pearson
    correlation > 0.99. fp32 also gets tight regression guards (measured p99 2.4e-6, argmax
    100%) so an onnxruntime or exporter change that moves scores is caught.
    """
    stats = _real_parity("fp32")
    assert stats["p99_abs_diff"] < 0.02
    assert stats["pearson"] > 0.99
    assert stats["p99_abs_diff"] < 1e-4
    assert stats["argmax_agreement"] >= 0.999


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="dynamic int8 fails parity (2026-12-04: p99 |delta| 0.89, Pearson 0.887); "
    "rejected, see docs/data_notes.md FinBERT",
)
def test_onnx_int8_parity():
    """Records that dynamic int8 ONNX fails the same thresholds (kept as an option only)."""
    stats = _real_parity("int8")
    assert stats["p99_abs_diff"] < 0.02
    assert stats["pearson"] > 0.99


@pytest.mark.slow
def test_length_sorted_batches_real_model():
    """Length-sorted batching on the real fp32 model: same scores, input order, within 1e-5."""
    from nsa.config import load_settings

    settings = load_settings()
    cfg = settings.text
    titles = finbert.sample_dev_titles(settings, 300, seed=7)
    model = finbert.ensure_onnx(settings, precision="fp32")
    tok = finbert.load_tokenizer(cfg.finbert_repo, cfg.finbert_revision)
    kw = {"max_length": cfg.max_length, "batch_size": 32, "threads": 4}
    plain = finbert.FinBertScorer(model, tok, sort_by_length=False, **kw).score(titles)
    srt = finbert.FinBertScorer(model, tok, sort_by_length=True, **kw).score(titles)
    np.testing.assert_allclose(srt, plain, atol=1e-5)
    alone = finbert.FinBertScorer(model, tok, max_length=cfg.max_length, batch_size=1)
    np.testing.assert_allclose(srt[:40], alone.score(titles[:40]), atol=1e-5)


@pytest.mark.parametrize(
    "opt",
    [
        ["--threads", "4,x"],
        ["--batch-sizes", "0"],
        ["--threads", ""],
        ["--precision", "fp16"],
    ],
)
def test_cli_benchmark_rejects_bad_lists(opt, monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    def boom(*a, **k):
        raise AssertionError("must fail before loading headlines")

    monkeypatch.setattr(finbert, "sample_dev_titles", boom)
    result = CliRunner().invoke(app, ["text", "benchmark", *opt])
    assert result.exit_code == 2


def test_cli_benchmark_defaults_to_configured_precision(monkeypatch):
    from typer.testing import CliRunner

    from nsa.cli import app

    seen = []

    class Stop(Exception):
        pass

    def fake_ensure(settings, precision=None):
        seen.append(precision)
        raise Stop

    monkeypatch.setattr(finbert, "sample_dev_titles", lambda *a, **k: ["x"])
    monkeypatch.setattr(finbert, "ensure_onnx", fake_ensure)
    result = CliRunner().invoke(app, ["text", "benchmark", "--n", "1"])
    assert isinstance(result.exception, Stop)
    assert seen == ["fp32"]


def test_model_fingerprint(tiny):
    import hashlib
    from importlib.metadata import version

    fp32 = finbert.fp32_path(tiny["int8"])
    fp = finbert.model_fingerprint(fp32, max_length=64)
    assert fp["onnx_sha256"] == hashlib.sha256(Path(fp32).read_bytes()).hexdigest()
    assert fp["onnx_file"] == Path(fp32).name
    assert fp["labels"] == ["neutral", "positive", "negative"]
    assert fp["max_length"] == 64
    assert fp["revision"] is None
    assert fp["quantization"] == "none"
    assert fp["onnxruntime"] == version("onnxruntime")
    assert fp["transformers"] == version("transformers")
    assert fp["torch"] == version("torch")
    assert finbert.model_fingerprint(fp32, max_length=32) != fp
