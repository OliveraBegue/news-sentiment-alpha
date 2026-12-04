"""FinBERT ONNX export, int8 scorer and parity with PyTorch fp32.

Fast tests use a tiny random BERT built in ``tmp_path`` (no network). The slow parity test uses
the pinned ProsusAI/finbert revision and development headlines from ``data/processed``.
"""

from pathlib import Path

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


@pytest.mark.slow
def test_onnx_int8_parity():
    """int8 ONNX vs PyTorch fp32 on 5,000 development headlines (seed 2026).

    Thresholds (plan, Review Focus 3): p99 of |delta(p_pos - p_neg)| < 0.02 and Pearson
    correlation > 0.99.
    """
    from nsa.config import load_settings

    settings = load_settings()
    cfg = settings.text
    titles = finbert.sample_dev_titles(settings, 5000, seed=2026)
    assert len(titles) == 5000
    int8 = finbert.ensure_onnx(settings)
    tok = finbert.load_tokenizer(cfg.finbert_repo, cfg.finbert_revision)
    scorer = finbert.FinBertScorer(int8, tok, max_length=cfg.max_length)
    ref = finbert.torch_probs(
        cfg.finbert_repo, cfg.finbert_revision, titles, max_length=cfg.max_length
    )
    stats = finbert.parity_stats(scorer.score(titles), ref, scorer.labels)
    print(stats)
    assert stats["p99_abs_diff"] < 0.02
    assert stats["pearson"] > 0.99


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
