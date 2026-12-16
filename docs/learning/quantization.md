# Quantization, and why dynamic int8 failed for FinBERT here

The plan was to score 703,208 headlines with an int8-quantized FinBERT, because int8 is
usually 2-4 times faster on a CPU at a small cost in accuracy. On this model and these
headlines the cost was not small: int8 changed 15% of the labels. This note explains what
quantization does, why it broke here, and how the project decided. Numbers come from the Task 9
parity tests and diagnostics (`results/finbert_parity.json`, `docs/data_notes.md`, FinBERT).

## What quantization does

A neural network layer is mostly matrix multiplications `y = W x` with 32-bit floats (fp32).
Quantization stores numbers as 8-bit integers (int8, 256 levels) plus a **scale** (and a zero
point) that maps them back:

```
x_real ~= scale * (x_int8 - zero_point)
```

Integer matrix products are cheaper and the weights take a quarter of the memory (FinBERT's
ONNX file: 418 MiB fp32, 105 MiB int8).

The precision of an int8 tensor is its range divided by 255. If the values of a tensor span
[-4, 4], one step is about 0.03; if one value is 60, the range is [-60, 60] and one step is
about 0.47, so every ordinary value (mostly between -1 and 1) is rounded to one of three or
four levels.

Variants:

- **Weights**: quantized once, offline. *Per-tensor* uses one scale for a whole matrix;
  *per-channel* uses one scale per output row, which handles rows of different magnitude.
- **Activations** (the `x` flowing through the network) change with every input, so they need
  either a scale measured on calibration data in advance (**static** quantization) or a scale
  computed at run time for each batch (**dynamic** quantization). ONNX Runtime's
  `quantize_dynamic` and PyTorch's `quantize_dynamic` do the latter, with **one scale per
  activation tensor** (per batch).

## Why BERT-type models are fragile under dynamic int8

Transformers are known to develop a few **outlier dimensions**: a handful of the 768 hidden
features take values tens of times larger than the rest, consistently, in the residual stream
and the feed-forward layers (Bondarenko et al. 2021; Dettmers et al. 2022). With one scale per
activation tensor, those few features set the range, and every other feature loses almost all
its resolution. Per-channel *weights* do not help, because the problem is in the activations.

The damage comes from those outliers: the rounding error they cause in every other feature
reaches the logits. How much the score then moves depends on where the headline sits:

1. **Near the decision boundary, small logit errors matter.** When one class is near
   probability 1 the softmax is flat there, so a small logit error barely moves
   `p_pos - p_neg`. When two classes are close (for example positive against neutral), the
   softmax is steep and the same error moves the score a lot or flips the label. The 15%
   of headlines whose label changed are the ones where the quantized logits crossed such a
   boundary; the error itself is the outlier effect above, not the saturation.
2. **Errors compound over 12 layers.** Each layer's rounding error becomes input noise for the
   next.

There is also a subtler issue: with dynamic quantization the activation scale depends on the
whole batch, so a headline's score depends on which other headlines are in its batch. Sorting
batches by length (the main speed trick here) would then change int8 scores. fp32 scores do not
depend on the batch (within 1e-5).

## What was measured

Parity test: 5,000 development headlines (seed 2026), ONNX output compared with the PyTorch
fp32 model. The thresholds were set in advance: p99 |difference in `p_pos - p_neg`| < 0.02 and
Pearson > 0.99.

| ONNX model | p99 abs diff | max abs diff | Pearson | same label |
|---|---|---|---|---|
| fp32 | 2.4e-6 | 7.5e-6 | 1.000000 | 100% |
| dynamic int8 | 0.892 | 1.252 | 0.887 | 85.4% |

A max difference of 1.25 on a [-1, 1] score means some headlines went from clearly positive to
clearly negative. fp32 ONNX matches PyTorch to rounding error, so the export is not the cause:
the loss comes from quantization itself.

Diagnostics (first 1,000 or 400 headlines of the same sample):

| variant | p99 abs diff |
|---|---|
| default `quantize_dynamic` (QInt8, per-tensor) | 0.845 |
| per-channel weights | 0.839 |
| QUInt8 weights | 0.787 |
| per-channel + `reduce_range` | 0.836 |
| only the weight MatMuls quantized | 0.891 |
| same, per-channel | 0.794 |
| PyTorch's own dynamic int8 (400) | 0.924 |
| only the 12 query projections (400) | 0.034 |
| only the 12 key projections (400) | 0.041 |
| only the 12 value projections (400) | 0.126 |
| only the 12 feed-forward intermediate projections (400) | 0.257 |
| quantizer run with every MatMul excluded (400; the 2 Gemm layers still quantized) | 0.007 |

How to read it:

- **Changing the weight scheme does nothing** (0.79-0.92 whatever the weight format). That
  points at the activations, not the weights, which fits the outlier-dimension explanation.
- **Two different toolchains fail the same way** (ONNX Runtime and PyTorch), so it is not a bug
  of one library.
- **Quantizing one family of projections at a time** localises the damage. Even the mildest
  family alone (queries, 0.034) already breaks the 0.02 threshold. The value projections
  (0.126) and especially the feed-forward intermediate projections (0.257) hurt most. The
  feed-forward input is where outlier features are largest, so this is the expected pattern.
  Quantized together, the families compound to the 0.85-0.9 of the full model.
- The last row is the quantizer run with all 96 MatMul nodes excluded (0.007). A re-check
  (2026-12-16, 400 headlines, against fp32 ONNX: p99 0.0067) found that this model still
  contains 2 `MatMulInteger` nodes: the pooler and classifier layers are exported as `Gemm`,
  were not in the exclusion list, and were quantized. So the 0.007 comes from those two
  layers. It does not come from the 24 activation x activation MatMuls (QK^T and
  attention x V): ONNX Runtime's dynamic quantizer never quantized them, because excluding only
  the 72 weight MatMuls gives the identical graph and scores. Either way the cost is small: the
  damage is the int8 arithmetic in the encoder's weight projections.

## The decision

int8 was rejected and fp32 ONNX is the canonical scorer. Like for like (4 threads, batch 32,
length-sorted), int8 ran at 83 titles/s against 35.5 for fp32, about 2.3 times faster. But
fp32 was fast enough: its best benchmark setting (8 threads, batch 128) gave 57.6 titles/s and
the final scoring run 61.0, so the whole scope needs about 3.4 hours at the benchmark rate,
well inside the 12-hour budget beyond which a cloud GPU would have been needed. A 2.3 times
speed-up is not worth changing one label in seven.

Options that might have passed, and were not pursued because fp32 was fast enough:

- **Static quantization** with calibration data and per-channel activation handling.
- **Mixed precision**: keep the feed-forward and value projections in fp32, quantize the rest.
- **Outlier-aware schemes** such as LLM.int8() (outlier features kept in 16-bit) or
  SmoothQuant (moves the activation range into the weights).

## Lessons

- **Never assume** quantization is harmless: measure parity against the full-precision model,
  on the project's own inputs, with thresholds fixed in advance.
- **Separate the export from the quantization** (fp32 ONNX first): otherwise an export bug and
  a quantization loss look the same.
- **Speed tricks interact**: dynamic int8 would have made scores depend on batch composition,
  which length sorting changes.

## References

- Bondarenko, Y., Nagel, M., Blankevoort, T. (2021). Understanding and Overcoming the
  Challenges of Efficient Transformer Quantization. EMNLP.
- Dettmers, T. et al. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at
  Scale. NeurIPS.
- Xiao, G. et al. (2023). SmoothQuant: Accurate and Efficient Post-Training Quantization for
  Large Language Models. ICML.
