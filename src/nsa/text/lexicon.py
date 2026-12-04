"""Loughran-McDonald (LM) dictionary sentiment for headlines.

Source: Loughran, T. and McDonald, B. (2011), "When Is a Liability Not a Liability? Textual
Analysis, Dictionaries, and 10-Ks", Journal of Finance 66(1), 35-65. File
``Loughran-McDonald_MasterDictionary_1993-2025.csv`` (academic use).

In the master dictionary the ``Positive`` and ``Negative`` columns hold the year a word was
added to that list (0 = not in the list). A negative value (e.g. ``-2020``) marks a word that
was removed from the list in that year. Only current entries (value > 0) are used here.

Scoring: titles are lowercased and split into ``[a-z]+`` tokens (digits and punctuation
separate tokens). Negation follows Loughran and McDonald (2011): a positive word preceded
within 3 tokens by one of their six negators (``no``, ``not``, ``none``, ``neither``,
``never``, ``nobody``) counts as negative; negative words are never flipped. Contractions
split ("don't" -> "don", "t"), so they never negate (0.14% of positive hits in headlines).
``lm_score = (n_pos - n_neg) / max(n_pos + n_neg, 1)``, so a title with no LM word scores 0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_TOKEN = re.compile(r"[a-z]+")
NEGATORS = frozenset({"no", "not", "none", "neither", "never", "nobody"})
NEGATION_WINDOW = 3


@dataclass(frozen=True)
class LMDictionary:
    """Current LM positive and negative words, lowercase."""

    positive: frozenset[str]
    negative: frozenset[str]


def load_lm(path: Path) -> LMDictionary:
    """Read the LM master dictionary CSV; keep words whose Positive/Negative year is > 0."""
    df = pd.read_csv(
        path, usecols=["Word", "Positive", "Negative"], keep_default_na=False, dtype={"Word": str}
    )
    words = df["Word"].str.lower()
    return LMDictionary(
        positive=frozenset(words[df["Positive"] > 0]),
        negative=frozenset(words[df["Negative"] > 0]),
    )


def _count(title: object, lm: LMDictionary) -> tuple[int, int, int]:
    if not isinstance(title, str):
        return 0, 0, 0
    tokens = _TOKEN.findall(title.lower())
    n_pos = n_neg = 0
    for i, tok in enumerate(tokens):
        if tok in lm.positive:
            window = tokens[max(0, i - NEGATION_WINDOW) : i]
            if NEGATORS.intersection(window):
                n_neg += 1
            else:
                n_pos += 1
        elif tok in lm.negative:
            n_neg += 1
    return len(tokens), n_pos, n_neg


def lm_score(titles: pd.Series, lm: LMDictionary) -> pd.DataFrame:
    """Per title: ``n_tokens``, ``n_pos``, ``n_neg`` and ``lm_score``, on the index of ``titles``.

    Missing titles score as empty (0 tokens, score 0).
    """
    counts = [_count(t, lm) for t in titles]
    out = pd.DataFrame(counts, index=titles.index, columns=["n_tokens", "n_pos", "n_neg"])
    out = out.astype("int64")
    total = (out["n_pos"] + out["n_neg"]).clip(lower=1)
    out["lm_score"] = (out["n_pos"] - out["n_neg"]) / total
    return out
