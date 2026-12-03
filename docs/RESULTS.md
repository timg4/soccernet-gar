# Experiment results

Last completed research block: November 12, 2026. The adopted method remains the fixed SUM/MEAN ensemble. This record includes unsuccessful extensions so that future work can build on what was actually tested.

## Development comparisons

Three outer folds together cover 62,159 TRAIN clips from 45 games. Each fold uses 24 games for training, six for inner selection, and 15 for outer assessment, with disjoint game groups. After repeated experimentation, these are known development games.

All values below are balanced accuracy percentages unless stated otherwise:

| Experiment | Comparison | Result |
| --- | --- | --- |
| G01 | BA-based instead of loss-based checkpoint selection | 77.1285 vs. 76.2169; positive pooled difference, game-bootstrap interval includes zero |
| R01 | Temporal relational branch | 75.5055 vs. original control 77.1285; not adopted |
| G02 | Complete missing tactical roles | 71.9068 vs. 77.1285; not adopted |
| G03 | Average rather than sum neighbor messages | 77.4491 vs. 77.1285; only one positive fold, no robust single-model winner |
| G04 | Fixed 50/50 SUM/MEAN ensemble | **78.4834 vs. 77.1285**, all three folds positive; adopted |
| G06 | Geometry weighting with 81 extra parameters | 77.9085 vs. zero control 77.2604; only one positive fold, criterion not met |
| G07 | Add an edge from the nearest opponent within 5 m | 76.3327 vs. 77.1285; all three folds negative |
| G08 | Spatial attention readout with 64 extra parameters | 77.3542 vs. fresh uniform control 77.6150; control identity also failed, descriptive only |
| G09 | Local ball/team branch with temporal convolution | 76.7746 vs. 77.1285; not adopted |

The descriptive 95% game-bootstrap interval for G04 minus SUM is [+0.3678, +2.4312] percentage points. It captures uncertainty in the fixed game-level predictions, not all uncertainty from retraining or adaptive model selection.

## Stability of the fixed ensemble

| Seed | SUM | MEAN | Ensemble | Ensemble minus SUM, percentage points |
| --- | ---: | ---: | ---: | ---: |
| 42 | 77.1285 | 77.4491 | 78.4834 | +1.3550 |
| 43 | 77.8942 | 76.8548 | 78.4862 | +0.5920 |
| 44 | 77.5567 | 77.4769 | 77.9690 | +0.4123 |

Both additional seeds meet the predeclared stability criterion: a positive pooled difference and at least two positive folds. Their game-bootstrap intervals include zero. No ensemble across seeds was tested, and no favorable seed was selected afterward.

The ensemble reduces TACKLE recall in all three seeds while improving TACKLE precision and F1. For seed 42, correct TACKLE predictions fall from 4,429 to 4,220 out of 7,716 examples. The BA gain is therefore not a general improvement in tackle recognition.

## Other unsuccessful extensions

A trajectory branch scored 75.6697% on the known official VALID split, compared with 77.8711% for its pointwise control. These values do not belong in the table of game-disjoint development folds.

A controlled ball-flag comparison scored 75.9808% internally with real quality flags versus 76.3991% with constant added channels. Source flags carry class information but did not provide an additional benefit in this experiment.

The G09 duel branch added 2,272 parameters: ball-proximity-weighted team representations, a ball representation, geometric scalar features, and a small temporal convolution. Its fresh original control reproduced every historical E01 class decision. BA fell by 0.3539 percentage points and TACKLE recall by 3.6029 points. The new fixed ensemble also lost to G04: 78.1750 vs. 78.4834%. This was a negative model comparison after successful technical checks.

## Tracking diagnostics

A preselected cohort of 847 known TRAIN clips, stratified by game and class, was used for diagnosis. In this cohort, frame 9 is closest to the event anchor. Existing models already respond near that anchor; the audit did not establish general temporal blindness.

A change in the team nearest the ball is not an observed possession change. With a predeclared 2 m convention for additional ball proximity and opponent pressure, the pattern appeared in 2 of 90 PASS clips, 16 of 90 TACKLE clips, and 18 of 90 SHOT clips. Unknown cases were tracked separately. The signal overlaps other target classes and covers only part of TACKLE. No hard decision rule or new model was adopted from it.

## Competition and selection validation

The final submission used SUM/seed 42/epoch 65 and MEAN/seed 42/epoch 37. Both models trained on all 45 TRAIN games and used the nine known VALID games for selection.

| Evaluation | SUM | MEAN | Fixed ensemble |
| --- | ---: | ---: | ---: |
| Known selection VALID, BA | 77.6044% | 76.8540% | 76.6248% |

The ensemble's decline on these selection data was recorded. Its weights were not adjusted afterward. Codabench submission 1033011 on November 4, 2026 later scored **78.9445% BA**, 57.2177% macro-F1, and 76.3094% accuracy. This platform score is separate from internal development and selection validation.

| Class | Codabench recall |
| --- | ---: |
| PASS | 78.2662% |
| TACKLE | 51.3018% |
| OUT | 91.8552% |
| HEADER | 75.4325% |
| THROW IN | 85.9694% |
| CROSS | 88.7608% |
| FREE KICK | 88.2353% |
| SHOT | 77.9570% |
| GOAL | 76.6667% |
| HIGH PASS | 75.0000% |

Balanced accuracy weights these ten recalls equally. TRAIN contains 40,745 PASS clips, but only 135 GOAL and 64 HIGH PASS clips. A few correct predictions in a rare class can therefore noticeably change the overall metric.
