# FinBERT vs a lexicon (Loughran-McDonald)

This project scores every headline twice: with the Loughran-McDonald (LM) word lists and with
FinBERT. This note explains how the two work, why they disagree, and what the disagreement
looks like on this project's headlines. All numbers are from `reports/scoring_audit.md`
(development sessions, 2010-2021) unless stated otherwise.

## Two ways to turn text into a number

**A lexicon** is a list of words with a sign. Loughran and McDonald (2011) built theirs from
10-K filings because general-purpose lists mislabel finance words ("liability", "tax",
"cost" are neutral in a filing, negative in everyday English). Scoring is counting:

```
lm_score = (n_pos - n_neg) / max(n_pos + n_neg, 1)
```

with one refinement from the paper: a positive word with a negator (no, not, none, neither,
never, nobody) among the three tokens before it counts as negative. The list used here has 347
positive and 2,345 negative words.

Properties that follow directly from the formula:

- **Transparent.** Every score can be traced to the words that produced it.
- **Fast.** 703,208 headlines in about 11 seconds (62,000 titles/s).
- **Sparse.** A headline with no listed word scores exactly 0. Development headlines are
  short: 10.2 LM tokens on average (median 9; all 600,348 development headlines) and 16.5
  FinBERT word-pieces (median 15; a 50,000-headline sample, seed 0, without [CLS]/[SEP]; only
  0.15% exceed the 64-token limit). So **77% of development headlines score 0**.
- **Nearly discrete.** With one or two hits per headline, scores are almost always -1, 0 or +1.
- **Blind to context.** "Misses" is negative, but "beats" is not in the list, so
  "X misses on revenue, beats on EPS" scores -1. "Downgrade" is negative, "upgrade" is not
  listed. "Best Buy" (a company) and "Strong Buy" (a rating boilerplate) count as positive.
  The `lm_headline` variant removes a few such cases; it correlates 0.968 (Spearman) with
  pure LM, so the fixes are small.

**FinBERT** (`ProsusAI/finbert`) is BERT, a transformer language model, further trained on
financial text and fine-tuned to classify sentences as positive, negative or neutral (Araci
2019, Financial PhraseBank labels). It reads the whole sentence: word order, negation scope,
"beats" and "upgrade", numbers in context. The project's score is

```
finbert = p_pos - p_neg     (in [-1, 1])
```

Properties:

- **Dense.** Every headline gets a continuous score; it is never exactly 0.
- **Contextual.** It can tell "shares fall despite record profit" from "record profit".
- **Opaque and slower.** About 60 titles/s on a laptop CPU (3-4 hours for the whole scope),
  and no simple way to say why a score came out as it did.
- **Its own biases.** The fine-tuning sentences were annotated by people reading news
  sentences, not headlines from 2010-2021, and it can read tone into neutral wording. (Why an
  int8 version of it was rejected is a separate story: `quantization.md`.)

## How much do they agree here?

Rank correlation (Spearman), LM vs FinBERT:

| unit | Spearman |
|---|---|
| headline, pooled development | 0.413 |
| ticker-session `mean_score`, pooled development | 0.411 |
| headline, by year | 0.345 (2021) to 0.456 (2013) |
| headline, only where LM is non-zero (pooled / All_external / Nasdaq) | 0.653 / 0.660 / 0.628 |
| ticker-session, by source (All_external / Nasdaq) | 0.451 / 0.345 |

Spearman is used rather than Pearson because LM is nearly discrete and has a mass at zero;
ranks handle ties and do not let a few extreme values drive the result. But the ties also cap
it. LM takes only three values on almost every headline (about 13% negative, 77% zero, 10%
positive), so all 77% zeros share one average rank. Even a continuous score that ordered the
headlines exactly like LM could not reach 1: the highest possible Spearman is
`sd(LM mid-ranks) / sd(1..n)`, which is **0.734** on the 600,348 development headlines (0.800
for the ticker-session means, which have fewer ties). So 0.413 is about 56% of what is
attainable, not 41%. Measured where LM takes a side (non-zero), the correlation is 0.653:
when LM has something to say, FinBERT broadly agrees.

The sign matrix (headlines; FinBERT's argmax label, with neutral counted as zero) shows where
the disagreement comes from:

| LM \ FinBERT | negative | neutral | positive |
|---|---|---|---|
| negative | 7.7% | 3.8% | 1.5% |
| zero | 9.0% | 48.0% | 20.1% |
| positive | 0.8% | 2.9% | 6.1% |

Read it in three parts:

1. **When both take a side, they mostly agree**: of the headlines where both are non-zero,
   85.8% have the same sign. Outright contradictions (LM positive, FinBERT negative or the
   reverse) are only 2.3% of headlines.
2. **The big difference is coverage**: 29% of headlines have no LM word but a FinBERT label
   (20.1% positive, 9.0% negative). This is the "sparse vs dense" difference above. Part of
   the gap between 0.41 and 1 is the tie ceiling (0.734) and most of the rest comes from these
   headlines: on headlines where LM is non-zero the correlation rises to 0.653.
3. **FinBERT leans positive**: it labels 20% of LM-neutral headlines positive and only 9%
   negative, while LM leans negative (its negative list is about seven times its positive
   list, and "misses"/"downgrades" are listed without their opposites). The two scores have
   different levels as well as different spread, which is one reason raw levels must not be
   compared across methods.

At the ticker-session level (mean of the headlines of one ticker on one session) the matrix
looks different because averaging fills in LM zeros only when a ticker has several headlines:
LM is still zero on 71% of ticker-sessions, and FinBERT's mean is never exactly zero.

## Why the comparison also differs by source

The two FNSPID news files are different products. Over 2010-2019, All_external headlines are
more often classified by FinBERT as having a tone (FinBERT neutral share about 13 points lower
than in the Nasdaq file) and have a higher FinBERT mean (+0.06), while LM scores them slightly
more negatively (-0.04). Agreement is also higher in All_external (headline Spearman 0.36-0.48
by year) than in the Nasdaq file (0.30-0.45). All_external ends in June 2020, so a pooled series
changes composition there. This is why later plans standardise within source and report
results per source and per period.

## What this means for using them

- Treat them as **two different signals**, not two measurements of one thing. Averaging them
  would mix a sparse, negatively-biased count with a dense, positively-biased classifier.
- LM is the **canonical** score of the project (transparent, comparable with the literature);
  FinBERT is the main alternative; `lm_headline` is a robustness check.
- For time-series use, compare each score with its own history (`abn_score`, a z-score against
  the previous 60 news sessions of the same ticker and method), so level differences between
  methods and sources cancel out.
- Whether either one predicts returns is a Plan 3 question, answered on the development period
  only; nothing in Plan 2 looks at returns.

## References

- Loughran, T. and McDonald, B. (2011). When Is a Liability Not a Liability? Textual Analysis,
  Dictionaries, and 10-Ks. *Journal of Finance* 66(1), 35-65.
- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.
  arXiv:1908.10063.
- Malo, P. et al. (2014). Good debt or bad debt: Detecting semantic orientations in economic
  texts. *JASIST* 65(4) (the Financial PhraseBank).
