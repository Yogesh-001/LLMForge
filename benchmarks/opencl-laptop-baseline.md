# Laptop OpenCL baseline (user-reported)

Windows laptop: Intel Core i5-8250U, 8 GB system RAM; Intel UHD Graphics 620
(OpenCL 3.0 NEO, 24 CUs, 64 KB local memory), AMD Radeon R7 M460 / Iceland
(OpenCL 2.0 AMD-APP 3075.13, 6 CUs, 2 GB global and 32 KB local memory).
Both devices reported FP16 support; FP16 arithmetic has not been validated.

The following timings were supplied from a real local run, not independently
re-executed in the development environment. All vector and GEMM checks passed.

## Vector addition

One million FP32 elements, one kernel timing: Intel 0.928662 ms,
AMD 0.405777 ms. Transfer times were not recorded.

## 512x512 FP32 GEMM

Random FP32 arrays, NumPy reference, 5 repetitions after warm-up.

| GPU | Kernel | Tile | Kernel median (ms) | End-to-end median (ms) |
|---|---|---:|---:|---:|
| Intel | Naive | 8 | 11.069122 | 12.232400 |
| Intel | Tiled | 8 | 7.894301 | 9.556900 |
| Intel | Naive | 16 | 10.384625 | 11.489000 |
| Intel | Tiled | 16 | 6.710723 | 7.801200 |
| AMD | Naive | 8 | 4.547111 | 7.862300 |
| AMD | Tiled | 8 | 2.689778 | 5.665900 |
| AMD | Naive | 16 | 4.305185 | 7.650100 |
| AMD | Tiled | 16 | 1.646223 | 4.399600 |

CPU NumPy median: 1.260600 ms. Maximum absolute difference from NumPy:
0.00021362305 for all eight cases; each passed rtol=1e-4, atol=1e-3.
AMD naive vs tiled at 16x16: 2.62x kernel-only speedup, 61.8% time reduction.
CPU was still faster than the best GPU end-to-end path. These measurements
do **not** establish a speedup for LLM training. The next experiment is
GPU-resident linear training with forward, backward, and parameter updates.

## GPU-resident linear training (user-reported)

Commit 3c2d17d8b914198f92123784a807586c22f5f550; FP32, tile=16,
X=(129,65), W=(65,33), 50 full-batch SGD steps, no host tensor copies within
timed GPU training. All four unittest cases passed in 10.877 seconds,
including device/shape/tile gradient checks on both GPUs.

| Backend | One-time GPU setup/upload (ms) | Avg training-step wall time (ms) | Held-out MSE |
|---|---:|---:|---:|
| CPU NumPy | Not measured | 0.055152 | 0.12133355 |
| Intel UHD 620 | 24.251300 | 0.696492 | 0.12133355 |
| AMD Iceland | 320.881800 | 0.477728 | 0.12133355 |

Initial held-out MSE: 0.70326769. Forward, dX, dW, weight updates and
final weights matched the CPU reference on both GPUs within the test
tolerances. The GPU was slower than NumPy on this small workload; no LLM
training speed or model accuracy result is inferred from synthetic regression.

## Synthetic tool-token prediction (user-reported)

Commit 48b2b598da7441b0cc6596f86b5c9c9ae80c3f82, FP32.
180 training prompts, 90 test prompts, 30-token vocabulary, 5,760 trainable
parameters, 200 full-batch SGD updates. Identifiers are held out, but verbs
and templates are shared. All three token tests passed in 9.526 seconds.

| Backend | Avg step wall time (ms) | Held-out loss | Held-out accuracy |
|---|---:|---:|---:|
| CPU NumPy | 0.516363 | 0.0529155470 | 100% |
| Intel UHD 620 | 1.781354 | 0.0529155247 | 100% |
| AMD Iceland | 1.174117 | 0.0529155321 | 100% |

Initial held-out loss 3.40575051; accuracy 2.22% (2/90).
First and final GPU parameter updates matched NumPy on both GPUs.
GPU-trained weights were evaluated with NumPy. These are synthetic routing
results, not a general LLM/tool-calling benchmark. CPU remains faster.

## Attention-only decoder: 300-step trajectory discrepancy (user-reported)

Commit 06110b2fd11e37b856f80ff4022afc837fcf24df, 3,864 parameters,
synthetic 180/90 train/test, FP32 SGD learning rate 0.4. All three attention
unit tests passed. First full-batch GPU update matched all seven NumPy
parameter matrices on both devices.

| Backend | Average step (ms) | Independent final weight tolerance |
|---|---:|---|
| CPU | 2.317177 | Reference |
| Intel | 6.081467 | Failed, E matrix 183/720 violations; max violation 0.0032087 |
| AMD | 3.640274 | Failed, E matrix 313/720 violations; max violation 0.01074016 |

CPU held-out loss 0.0038492626, accuracy 100%; GPU held-out metrics were not
printed by the original script because the final parameter assertion failed.

Developer-side CPU-only diagnostic: perturbing each weight by one FP32 ULP
after the first SGD update, with seed 1, produced independent max parameter
drift of 0.00924736 at step 300 at lr=0.4. Both CPU paths scored 100% on
the synthetic holdout. This shows sensitivity to rounding but does not prove
GPU kernels correct. Same-state gradient diagnostics are required; the
original final-weight check is preserved.

## Attention same-state gradient diagnostic (user-reported)

Commit 1bdb465499fb3ed984c5b07de38d6ad4f561bb2a; FP32 lr=0.4, 300 updates,
nine checks at steps 1, 5, 20, 50, 75, 100, 150, 200 and 300. Each check
compared logits, all seven gradient matrices and parameter updates with
NumPy initialized from the *same* pre-update GPU weights.

| Backend | Same-state checks | Maximum observed gradient absolute error | Independent final max weight diff | Held-out loss | Held-out accuracy |
|---|---|---:|---:|---:|---:|
| CPU | Reference | — | — | 0.0038492626 | 100% |
| Intel | 9/9 pass | 1.4528632e-7 | 0.0076687634 | 0.0038402795 | 100% |
| AMD | 9/9 pass | 1.4901161e-7 | 0.011626631 | 0.0038077359 | 100% |

Independent final-weight tolerance failed on both GPUs, as documented.
A CPU-only one-ULP perturbation produced 0.0092473626 final max drift
with the same 100% accuracy. Evidence supports FP32 trajectory sensitivity;
it does not establish bitwise reproducibility or correctness for all inputs.

## One-block decoder: AMD validation (user-reported)

Commit 7ec64b06904c4b473ff60d97ceccedad2a56a54a; 7,368 parameters,
synthetic 180/90 train/held-out, 200 FP32 full-batch SGD updates, lr=0.1.
All three decoder tests passed on the laptop. Initial and final-state
12-matrix checks passed on AMD. GPU-trained weights were evaluated with NumPy.

| Backend | Average step (ms) | Held-out loss | Held-out accuracy |
|---|---:|---:|---:|
| CPU | 2.971483 | 0.0876495913 | 100% |
| AMD Iceland | 6.403480 | 0.0845521837 | 100% |

Initial held-out loss 3.3223178387, accuracy 6.67%.
Independent final max weight delta 0.0691043437; no claim of exact
reproducibility. GPU is slower for this small workload. Local weights saved.

## CLINC150 20-intent pilot (developer-side CPU reference)

UCI archive data_full.json SHA256:
36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0.
First 20 alphabetical intents from training labels, 2,000/400/600 official
train/validation/test examples; zero token-identical cross-split removals.
535 vocabulary entries (train-only word vocabulary + reserved tokens),
45,056 parameters, batch 40, lr 0.1, 15 epochs, seed 42. Selected epoch 12
using validation macro-F1 (tie-break: loss). CPU run is not a laptop
speed benchmark; test scores intentionally withheld.

| Method | Validation accuracy | Macro-F1 |
|---|---:|---:|
| Majority class | 5.00% | 0.00476 |
| Multinomial Naive Bayes | 94.50% | 0.94390 |
| Untrained decoder, full-vocab argmax | 0.00% | 0.00000 |
| Trained decoder, full-vocab argmax | 91.25% | 0.91266 |

Selected validation token loss 0.309744; Naive Bayes is stronger at this stage.
GPU pilot not yet measured.

## CLINC150 SGD: AMD laptop validation (user-reported)

Commit 85d3b7ac0ca0e1a84ec95a93d0498525ffb4344c. Dataset SHA256,
45,056 parameters, batch 40, lr 0.1, 15 epochs, seed 42 match the CPU
reference above. Both intent tests, initial same-state check and selected
checkpoint gradient/update check passed. Validation accuracy 91.25%,
macro-F1 0.9126607563, loss 0.3097442389, best epoch 12. Naive Bayes
94.50%. The 600-example test set was not scored. Training throughput
ranged from 3,862.7 to 4,835.9 examples/s across epochs; parameter
readback and NumPy validation excluded. No matching laptop CPU timing
for this training experiment yet.

## Controlled optimizer comparison (developer-side CPU reference)

Same dataset, vocabulary, model, 15 epochs, batch 40, shuffled minibatches
and checkpoint selection by validation macro-F1 (loss tie-breaker).
SGD lr=0.1 vs AdamW lr=0.003, beta1=0.9, beta2=0.999, epsilon=1e-8,
decoupled weight decay 0.01 excluding RMSNorm scales. No architecture
changes. Three fixed seeds. Results of these two training recipes, not
proof AdamW always wins or that hyperparameters are globally optimal.

| Seed | SGD best epoch | SGD val acc | AdamW best epoch | AdamW val acc |
|---|---:|---:|---:|---:|
| 42 | 12 | 91.25% | 3 | 96.00% |
| 43 | 15 | 92.25% | 3 | 96.00% |
| 44 | 15 | 93.25% | 9 | 96.25% |
| Mean | — | 92.25% | — | 96.08% |

Naive Bayes validation accuracy 94.50%; AdamW exceeds it on these
validation runs. Small subset, same validation set used for checkpoint
selection; no test accuracy claim. GPU AdamW validation pending.

## CLINC150 AdamW: AMD laptop validation (user-reported)

Commit e834348d38387412232d8b2081c8f9dc0f2c3f55. Same dataset hash, seed 42,
45,056 parameters, batch 40, 15 epochs, lr=0.003, decay=0.01. Both optimizer
tests passed; initial and selected-state gradient, moment and update audits
passed. Selected epoch 3 (150 updates), 96.00% validation accuracy,
macro-F1 0.9595541732, loss 0.2115873396. The test split was not scored.

Compared with same-laptop SGD, +4.75 percentage points validation accuracy
and 75% fewer updates to selected checkpoint (both runs trained all 15
epochs). Naive Bayes 94.50% validation accuracy. AdamW throughput ranged
from 2,494.7 to 4,208.3 examples/s across epochs; no explanation for the
decline established. The original AMD AdamW seed-42 checkpoint is the frozen
release candidate; the upcoming embedding kernel benchmark does not modify it.

## Indexed embedding gradient (experimental)

Dense scratch position lists build a per-token ordered index on device,
then reduce only occurrences. The default scan remains unchanged.
Benchmark compares both stages in sum against old kernel event duration,
and full synchronized training-step wall time against scan and laptop CPU.
Device execution and performance not yet verified.

## Indexed embedding gradient: AMD laptop benchmark (user-reported)

Commit 1377a02440e22a6461aec719bbf634dcc5ec6014; CLINC subset, batch
40, 100 AdamW steps per repeat, three alternating-order repeats,
same initial weights and batches, 5 warmup steps. Indexed-gradient
unit test passed; both modes passed gradient/update audits.

| Method | Embedding kernel median (ms) | Full step median (ms) |
|---|---:|---:|
| Scan | 0.2585925 | 10.5533070 |
| Indexed (both stages) | 0.3411850 | 11.0478090 |
| NumPy CPU | — | 2.6950540 |

Indexed vs scan kernel speedup 0.757925x; full training speedup
0.955240x; indexed vs CPU speedup 0.243945x. The indexed approach is
slower, despite fewer theoretical comparisons. Causes were not isolated.
Original scan remains default. This is a workload-specific comparison,
not a general claim about GPU or CPU hardware.

## Frozen AMD AdamW release candidate: independent test (user-reported)

Source checkpoint SHA256:
4c2e05fd502c01378e2c89476f0dd2bb43238ed5b6abfd059a5f97c700349aa0.
Original training commit e834348d38387412232d8b2081c8f9dc0f2c3f55,
evaluation commit 1377a02440e22a6461aec719bbf634dcc5ec6014.
Seed 42; selected epoch 3. Re-evaluation of saved checkpoint using
NumPy, no retraining, confirms identical validation metrics.

| Method | Validation accuracy | Independent test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| Majority | 5.00% | 5.00% | 0.0047619 |
| Naive Bayes | 94.50% | 95.00% | 0.9494302 |
| LLMForge AdamW | 96.00% | 93.6667% | 0.9352846 |

Test loss 0.2534312308, 562/600 correct. Restricted and unrestricted
test accuracy identical. Naive Bayes wins on the independent test;
no superiority or state-of-the-art claim. This 20-class closed-set subset
is not the full CLINC150 benchmark. Freeze release recipe and report all
results; no hyperparameter tuning using this test split.
