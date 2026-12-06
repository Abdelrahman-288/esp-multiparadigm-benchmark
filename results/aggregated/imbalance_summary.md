# Imbalance strategies (Step 5B): S1, tuned, tabular, M=50, seeds 42 and 6546

Tuned HPs were chosen with imbalance 'none'; the other strategies reuse them (not re-tuned). +/- is the standard deviation over 2 seeds (P3) or folds x seeds (P2), not a CI. 'better'/'worse' vs 'none' only when Holm p < 0.05 on the 11 P3 pump blocks. ER: class counts for weights/margins include the replay memory (it trains on stage + memory). GDumb: loss re-weighting is not applicable (it trains only on its class-balanced memory, after the last single-class stage, so weights are all 1); balanced_ce/effective_number equal 'none' by design. The balanced sampler acts on stage data only, so for ER/GDumb it only changes stage 0.

## er

Friedman over 11 pump blocks x 7 strategies: chi2 = 17.53, p = 7.51e-03.

| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none | Never predicts | seeds | P2 runs |
|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|
| 1 | balanced_both | 0.586 +/- 0.025 | 0.764 +/- 0.050 | 0.355 +/- 0.034 | 0.596 +/- 0.088 | not distinguishable | - | 2 | 8 |
| 2 | balanced_ce | 0.499 +/- 0.033 | 0.643 +/- 0.071 | 0.484 +/- 0.009 | 0.534 +/- 0.121 | not distinguishable | - | 2 | 8 |
| 3 | effective_number | 0.494 +/- 0.018 | 0.679 +/- 0.007 | 0.393 +/- 0.003 | 0.532 +/- 0.108 | not distinguishable | - | 2 | 8 |
| 4 | balanced_sampler | 0.487 +/- 0.008 | 0.414 +/- 0.057 | 0.200 +/- 0.097 | 0.557 +/- 0.085 | not distinguishable | - | 2 | 8 |
| 5 | focal | 0.460 +/- 0.050 | 0.736 +/- 0.121 | 0.162 +/- 0.121 | 0.439 +/- 0.106 | not distinguishable | - | 2 | 8 |
| 6 | none | 0.446 +/- 0.036 | 0.429 +/- 0.171 | 0.216 +/- 0.098 | 0.445 +/- 0.124 | reference | - | 2 | 8 |
| 7 | ldam | 0.438 +/- 0.045 | 0.964 +/- 0.007 | 0.033 +/- 0.033 | 0.419 +/- 0.128 | not distinguishable | - | 2 | 8 |

## gdumb

Friedman over 11 pump blocks x 7 strategies: chi2 = 20.40, p = 2.35e-03.

| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none | Never predicts | seeds | P2 runs |
|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|
| 1 | focal | 0.590 +/- 0.025 | 0.814 +/- 0.000 | 0.593 +/- 0.066 | 0.512 +/- 0.113 | better | - | 2 | 8 |
| 2 | balanced_both | 0.575 +/- 0.003 | 0.800 +/- 0.057 | 0.669 +/- 0.117 | 0.568 +/- 0.065 | not distinguishable | - | 2 | 8 |
| 3 | balanced_sampler | 0.575 +/- 0.003 | 0.800 +/- 0.057 | 0.669 +/- 0.117 | 0.568 +/- 0.065 | not distinguishable | - | 2 | 8 |
| 4 | ldam | 0.569 +/- 0.026 | 0.757 +/- 0.014 | 0.471 +/- 0.053 | 0.543 +/- 0.117 | not distinguishable | - | 2 | 8 |
| 5 | balanced_ce | 0.562 +/- 0.021 | 0.779 +/- 0.021 | 0.519 +/- 0.074 | 0.532 +/- 0.109 | identical | - | 2 | 8 |
| 6 | effective_number | 0.562 +/- 0.021 | 0.779 +/- 0.021 | 0.519 +/- 0.074 | 0.532 +/- 0.109 | identical | - | 2 | 8 |
| 7 | none | 0.562 +/- 0.021 | 0.779 +/- 0.021 | 0.519 +/- 0.074 | 0.532 +/- 0.109 | reference | - | 2 | 8 |

## cumulative

Friedman over 11 pump blocks x 7 strategies: chi2 = 23.92, p = 5.40e-04.

| # | Strategy | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | P2 Macro-F1 | vs none | Never predicts | seeds | P2 runs |
|--:|:--|--:|--:|--:|--:|:--|:--|--:|--:|
| 1 | effective_number | 0.689 +/- 0.006 | 0.614 +/- 0.029 | 0.545 +/- 0.017 | 0.704 +/- 0.070 | not distinguishable | - | 2 | 8 |
| 2 | ldam | 0.666 +/- 0.048 | 0.386 +/- 0.214 | 0.421 +/- 0.052 | 0.685 +/- 0.043 | not distinguishable | - | 2 | 8 |
| 3 | none | 0.661 +/- 0.027 | 0.329 +/- 0.100 | 0.407 +/- 0.038 | 0.682 +/- 0.062 | reference | - | 2 | 8 |
| 4 | balanced_ce | 0.647 +/- 0.011 | 0.650 +/- 0.036 | 0.641 +/- 0.014 | 0.692 +/- 0.100 | not distinguishable | - | 2 | 8 |
| 5 | focal | 0.644 +/- 0.030 | 0.271 +/- 0.086 | 0.360 +/- 0.050 | 0.681 +/- 0.058 | not distinguishable | - | 2 | 8 |
| 6 | balanced_sampler | 0.641 +/- 0.003 | 0.571 +/- 0.000 | 0.609 +/- 0.040 | 0.708 +/- 0.104 | not distinguishable | - | 2 | 8 |
| 7 | balanced_both | 0.560 +/- 0.007 | 0.693 +/- 0.036 | 0.734 +/- 0.017 | 0.643 +/- 0.106 | worse | - | 2 | 8 |

