"""Loughran-McDonald dictionary loading and headline scoring."""

from pathlib import Path

import pandas as pd
import pytest

from nsa.text.lexicon import LMDictionary, lm_score, lm_score_headline, load_lm

FIXTURE = Path(__file__).parents[1] / "fixtures" / "lm_sample.csv"


@pytest.fixture(scope="module")
def lm() -> LMDictionary:
    return load_lm(FIXTURE)


def _score(lm: LMDictionary, *titles) -> pd.DataFrame:
    return lm_score(pd.Series(list(titles)), lm)


def test_load_keeps_current_entries_lowercase(lm):
    assert lm.positive == frozenset({"good", "gain", "strong"})
    assert lm.negative == frozenset({"loss", "decline", "weak"})


def test_removed_entries_are_dropped(lm):
    # Negative year = word removed from the list (BENEFIT, BREAKING were removed in 2020).
    assert "benefit" not in lm.positive
    assert "breaking" not in lm.negative


def test_counts(lm):
    out = _score(lm, "Strong GAIN offsets weak loss, stock good")
    assert list(out.columns) == ["n_tokens", "n_pos", "n_neg", "lm_score"]
    row = out.iloc[0]
    assert row["n_tokens"] == 7
    assert row["n_pos"] == 3
    assert row["n_neg"] == 2
    assert row["lm_score"] == pytest.approx(1 / 5)


def test_index_is_preserved(lm):
    titles = pd.Series(["good", "loss"], index=[10, 42])
    out = lm_score(titles, lm)
    assert list(out.index) == [10, 42]
    assert out["lm_score"].tolist() == [1.0, -1.0]


def test_no_sentiment_words_scores_zero(lm):
    out = _score(lm, "Apple stock opens at 150", "", None, "Benefit and breaking news")
    assert out["n_pos"].tolist() == [0, 0, 0, 0]
    assert out["n_neg"].tolist() == [0, 0, 0, 0]
    assert out["lm_score"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert out["n_tokens"].tolist() == [4, 0, 0, 4]


def test_tokens_are_lowercase_letter_runs(lm):
    # Digits and punctuation split tokens; "Q3-gain" -> q, gain.
    out = _score(lm, "Q3-gain: 10% GOOD!")
    assert out.iloc[0]["n_tokens"] == 3
    assert out.iloc[0]["n_pos"] == 2


def test_negation_flips_positive(lm):
    out = _score(lm, "Company did not report good results")
    assert out.iloc[0]["n_pos"] == 0
    assert out.iloc[0]["n_neg"] == 1
    assert out.iloc[0]["lm_score"] == -1.0


@pytest.mark.parametrize("negator", ["no", "not", "none", "neither", "never", "nobody"])
def test_each_negator_flips(lm, negator):
    out = _score(lm, f"{negator} gain")
    assert (out.iloc[0]["n_pos"], out.iloc[0]["n_neg"]) == (0, 1)


def test_without_is_not_a_negator(lm):
    # Loughran-McDonald (2011) list six negators; "without" is not one of them.
    out = _score(lm, "without gain")
    assert (out.iloc[0]["n_pos"], out.iloc[0]["n_neg"]) == (1, 0)


def test_negation_exactly_three_tokens_back_counts(lm):
    out = _score(lm, "not a very good quarter")
    assert (out.iloc[0]["n_pos"], out.iloc[0]["n_neg"]) == (0, 1)


def test_negation_four_tokens_back_does_not_count(lm):
    out = _score(lm, "not a very very good quarter")
    assert (out.iloc[0]["n_pos"], out.iloc[0]["n_neg"]) == (1, 0)


def test_negation_never_flips_negative(lm):
    out = _score(lm, "no loss this year")
    assert (out.iloc[0]["n_pos"], out.iloc[0]["n_neg"]) == (0, 1)


def test_negator_inside_another_word_does_not_count(lm):
    # "nothing", "know", "nonstop", "notable" contain no/not but are not negation tokens.
    out = _score(lm, "nothing good", "know good", "notable gain")
    assert out["n_pos"].tolist() == [1, 1, 1]
    assert out["n_neg"].tolist() == [0, 0, 0]


def test_negation_applies_to_each_positive_in_window(lm):
    out = _score(lm, "no strong gain")
    assert (out.iloc[0]["n_pos"], out.iloc[0]["n_neg"]) == (0, 2)


# --------------------------------------------------------------------------------------------
# Headline stoplist variant (robustness score, Task 10)
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lm_headline() -> LMDictionary:
    return LMDictionary(
        positive=frozenset({"best", "strong", "good", "alliance", "exclusive"}),
        negative=frozenset({"despite", "disclosed", "volatility", "loss"}),
    )


def _variant(lm: LMDictionary, *titles) -> list[float]:
    return lm_score_headline(pd.Series(list(titles)), lm).tolist()


def test_headline_variant_drops_stopwords(lm_headline):
    titles = [
        "EXCLUSIVE-Alliance shares rise",
        "Good quarter despite low volatility",
        "loss widens",
    ]
    assert _score(lm_headline, *titles)["lm_score"].tolist() == [1.0, -1 / 3, -1.0]
    assert _variant(lm_headline, *titles) == [0.0, 1.0, -1.0]


def test_headline_variant_masks_phrases(lm_headline):
    titles = [
        "Best Buy posts loss",
        "Zacks Rank #1 (Strong Buy): good pick",
        "Strong-Buy stocks",
        "No terms disclosed in good deal",
        "Terms not disclosed",
        "best quarter, strong demand",
    ]
    assert _variant(lm_headline, *titles) == [-1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    # Pure LM is unchanged by the variant.
    assert _score(lm_headline, *titles)["lm_score"].tolist()[0] == 0.0


def test_headline_variant_index_and_missing(lm_headline):
    titles = pd.Series(["best buy", None, "good"], index=[5, 6, 7])
    out = lm_score_headline(titles, lm_headline)
    assert out.name == "lm_score_headline"
    assert list(out.index) == [5, 6, 7]
    assert out.tolist() == [0.0, 0.0, 1.0]
