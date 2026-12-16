"""FinBERT headline sentiment on CPU: ONNX export and scoring.

``export_onnx`` traces the Hugging Face classifier (pinned revision) to ONNX with dynamic batch
and sequence axes, then also writes a dynamic-int8 copy with
``onnxruntime.quantization.quantize_dynamic``. The canonical scorer is the fp32 model with
length-sorted batches (``text.finbert_precision: fp32``): it matches PyTorch fp32, while the
int8 copy fails the parity test and is kept only as an option (docs/data_notes.md, FinBERT).
Both files carry the model's label order (read from ``config.id2label``, never assumed) in
their ONNX metadata, and :class:`FinBertScorer` reads it from there.
Probabilities come out in that order; the headline score is ``p_pos - p_neg`` (:func:`polarity`).

Model files go to ``data/interim/models/`` (ignored by git), named by revision.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from nsa.config import Settings

LABELS = frozenset({"positive", "negative", "neutral"})
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
OPSET = 17
_META_KEY = "nsa_finbert"


# --------------------------------------------------------------------------------------------
# Labels and scores
# --------------------------------------------------------------------------------------------


def labels_from_config(config) -> list[str]:
    """Lower-cased labels in output-index order from ``config.id2label``.

    Raises ``ValueError`` unless the labels are exactly positive, negative and neutral.
    """
    id2label = {int(k): str(v).lower() for k, v in config.id2label.items()}
    labels = [id2label[i] for i in sorted(id2label)]
    if sorted(id2label) != list(range(len(labels))) or set(labels) != LABELS or len(labels) != 3:
        raise ValueError(f"unexpected labels {config.id2label}; need {sorted(LABELS)}")
    return labels


def polarity(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    """``p_pos - p_neg`` for each row of ``probs`` (columns in ``labels`` order)."""
    return probs[:, labels.index("positive")] - probs[:, labels.index("negative")]


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------


def _tag(revision: str | None) -> str:
    return revision[:12] if revision else "local"


def onnx_paths(out_dir: Path, revision: str | None) -> tuple[Path, Path]:
    """``(fp32, int8)`` model paths for ``revision`` in ``out_dir``."""
    stem = f"finbert-{_tag(revision)}"
    return Path(out_dir) / f"{stem}-fp32.onnx", Path(out_dir) / f"{stem}-int8.onnx"


def fp32_path(int8_path: Path | str) -> Path:
    """The fp32 model exported next to ``int8_path``."""
    p = Path(int8_path)
    return p.with_name(p.name.replace("-int8.onnx", "-fp32.onnx"))


def _set_metadata(path: Path, meta: dict) -> None:
    import onnx

    model = onnx.load(str(path))
    del model.metadata_props[:]
    entry = model.metadata_props.add()
    entry.key, entry.value = _META_KEY, json.dumps(meta, sort_keys=True)
    onnx.save(model, str(path))


def model_metadata(path: Path | str) -> dict:
    """Metadata written by :func:`export_onnx` (repo, revision, labels, quantization, ...)."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    props = {p.key: p.value for p in model.metadata_props}
    if _META_KEY not in props:
        raise ValueError(f"{path} was not written by nsa.text.finbert.export_onnx")
    return json.loads(props[_META_KEY])


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _version(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None


def model_fingerprint(path: Path | str, *, max_length: int) -> dict:
    """What determines a score: the ONNX file (sha256), its export metadata (repo, revision,
    quantization, label order), ``max_length`` and the onnxruntime, tokenizers, transformers and
    torch versions. Scores made under different fingerprints must not be mixed."""
    path = Path(path)
    meta = model_metadata(path)
    return {
        "onnx_file": path.name,
        "onnx_sha256": _sha256(path),
        "repo": meta.get("repo"),
        "revision": meta.get("revision"),
        "quantization": meta.get("quantization"),
        "labels": list(meta["labels"]),
        "max_length": int(max_length),
        "onnxruntime": _version("onnxruntime"),
        "tokenizers": _version("tokenizers"),
        "transformers": _version("transformers"),
        "torch": _version("torch"),
    }


def export_onnx(repo: str, revision: str | None, out_dir: Path, *, max_length: int = 64) -> Path:
    """Export ``repo@revision`` to fp32 ONNX and a dynamic-int8 copy; return the int8 path.

    ``repo`` is a Hub id (``revision`` = commit sha) or a local directory (``revision=None``).
    Inputs ``input_ids, attention_mask, token_type_ids`` (int64, dynamic batch and sequence
    axes); output ``logits`` (batch, 3) in ``config.id2label`` order.
    """
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32, int8 = onnx_paths(out_dir, revision)
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).eval()
    labels = labels_from_config(model.config)

    class _Logits(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids):
            out = self.inner(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            )
            return out.logits

    tok = load_tokenizer(repo, revision)
    dummy = tok(
        ["a short headline", "a somewhat longer headline used only for tracing"],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    axes = {name: {0: "batch", 1: "sequence"} for name in INPUT_NAMES}
    axes["logits"] = {0: "batch"}
    tmp32 = fp32.with_suffix(".tmp")
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            _Logits(model),
            tuple(dummy[name] for name in INPUT_NAMES),
            str(tmp32),
            input_names=list(INPUT_NAMES),
            output_names=["logits"],
            dynamic_axes=axes,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    base = {"repo": repo, "revision": revision, "labels": labels, "opset": OPSET}
    _set_metadata(tmp32, {**base, "quantization": "none"})
    tmp32.replace(fp32)
    tmp8 = int8.with_suffix(".tmp")
    quantize_dynamic(str(fp32), str(tmp8), weight_type=QuantType.QInt8)
    _set_metadata(tmp8, {**base, "quantization": "dynamic-int8"})
    tmp8.replace(int8)
    return int8


def models_dir(settings: Settings) -> Path:
    return settings.paths.interim / "models"


PRECISIONS = ("fp32", "int8")


def ensure_onnx(settings: Settings, precision: str | None = None) -> Path:
    """ONNX model of the configured repo and revision at ``precision`` (default
    ``text.finbert_precision``, canonically fp32); both files are exported first if missing.

    int8 (dynamic quantization) fails the parity test against PyTorch fp32 and is kept only as
    an option (docs/data_notes.md, FinBERT).
    """
    cfg = settings.text
    precision = precision or cfg.finbert_precision
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if not cfg.finbert_revision:
        raise ValueError("text.finbert_revision is not set in the config")
    fp32, int8 = onnx_paths(models_dir(settings), cfg.finbert_revision)
    if not (fp32.exists() and int8.exists()):
        export_onnx(
            cfg.finbert_repo, cfg.finbert_revision, models_dir(settings), max_length=cfg.max_length
        )
    return fp32 if precision == "fp32" else int8


def load_tokenizer(repo: str, revision: str | None = None):
    """Fast tokenizer of ``repo@revision`` (Hub id or local directory)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo, revision=revision, use_fast=True)


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------


class FinBertScorer:
    """Score headlines with an ONNX FinBERT model on CPU (onnxruntime).

    ``score(titles)`` returns float32 probabilities of shape ``(n, 3)`` in the model's label
    order (``self.labels``, from the ONNX metadata). Titles are truncated to ``max_length``
    tokens. ``sort_by_length`` batches titles of similar token length together (less padding);
    results come back in input order. ``threads`` sets onnxruntime's intra-op threads (``None``:
    onnxruntime default).
    """

    def __init__(
        self,
        model_path: Path | str,
        tokenizer,
        max_length: int = 64,
        batch_size: int = 64,
        threads: int | None = None,
        *,
        sort_by_length: bool = True,
    ) -> None:
        import onnxruntime as ort

        if batch_size < 1 or max_length < 2:
            raise ValueError("batch_size must be >= 1 and max_length >= 2")
        self.model_path = Path(model_path)
        self.meta = model_metadata(self.model_path)
        self.labels: list[str] = list(self.meta["labels"])
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.threads = threads
        self.sort_by_length = sort_by_length
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        if threads is not None:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._pad = int(tokenizer.pad_token_id)

    def _encode(self, titles: list[str]) -> list[list[int]]:
        enc = self.tokenizer(
            titles, truncation=True, max_length=self.max_length, return_attention_mask=False
        )
        return enc["input_ids"]

    def _batch_logits(self, ids: list[list[int]]) -> np.ndarray:
        width = max(len(x) for x in ids)
        input_ids = np.full((len(ids), width), self._pad, dtype=np.int64)
        mask = np.zeros((len(ids), width), dtype=np.int64)
        for i, row in enumerate(ids):
            input_ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        feed = {
            "input_ids": input_ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(input_ids),
        }
        return self.session.run(["logits"], feed)[0]

    def score(self, titles: list[str]) -> np.ndarray:
        titles = list(titles)
        out = np.empty((len(titles), len(self.labels)), dtype=np.float32)
        if not titles:
            return out
        ids = self._encode(titles)
        if self.sort_by_length:
            order = np.argsort(np.fromiter(map(len, ids), dtype=np.int64), kind="stable")
        else:
            order = np.arange(len(ids))
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            out[idx] = _softmax(self._batch_logits([ids[i] for i in idx]))
        return out


def torch_probs(
    repo: str,
    revision: str | None,
    titles: list[str],
    *,
    max_length: int = 64,
    batch_size: int = 64,
) -> np.ndarray:
    """Reference probabilities from the PyTorch fp32 model (``config.id2label`` order)."""
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).eval()
    tok = load_tokenizer(repo, revision)
    parts = []
    with torch.no_grad():
        for start in range(0, len(titles), batch_size):
            enc = tok(
                list(titles[start : start + batch_size]),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            parts.append(_softmax(model(**enc).logits.numpy()))
    if not parts:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(parts)


def benchmark(scorer: FinBertScorer, titles: list[str]) -> dict:
    """Score ``titles`` once and time it: ``titles_per_s`` plus the scorer's settings."""
    t0 = time.perf_counter()
    scorer.score(titles)
    seconds = time.perf_counter() - t0
    return {
        "model": scorer.model_path.name,
        "threads": scorer.threads,
        "batch_size": scorer.batch_size,
        "sort_by_length": scorer.sort_by_length,
        "n_titles": len(titles),
        "seconds": seconds,
        "titles_per_s": len(titles) / seconds,
    }


def parity_stats(probs: np.ndarray, ref: np.ndarray, labels: list[str]) -> dict:
    """Agreement of ``probs`` with reference ``ref`` (same label order) on ``p_pos - p_neg``."""
    a, b = polarity(probs, labels), polarity(ref, labels)
    diff = np.abs(a - b)
    return {
        "n": int(len(a)),
        "p99_abs_diff": float(np.quantile(diff, 0.99)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "pearson": float(np.corrcoef(a, b)[0, 1]),
        "argmax_agreement": float((probs.argmax(axis=1) == ref.argmax(axis=1)).mean()),
    }


def sample_dev_titles(settings: Settings, n: int, *, seed: int) -> list[str]:
    """``n`` distinct normalized development headlines (stamped in ``[dates.dev_start,
    dates.holdout_start)``, via ``nsa.data.loaders``), drawn without replacement with ``seed``."""
    import pandas as pd

    from nsa.data import loaders

    cols = ["ts_source", "title_norm"]
    news = loaders.load_news(cols, settings, until=settings.dates.holdout_start)
    news = news[pd.to_datetime(news["ts_source"]) >= pd.Timestamp(settings.dates.dev_start)]
    pool = np.sort(news["title_norm"].dropna().unique())
    rng = np.random.default_rng(seed)
    return [str(t) for t in rng.choice(pool, size=n, replace=False)]
