# Table 2: Imbalance Mitigation Comparison

### Final Macro-F1 by Imbalance Strategy:

| method      |   balanced_sampler |   balanced_softmax |   class_weighted |   effective_number |    focal |     ldam |    smote |
|:------------|-------------------:|-------------------:|-----------------:|-------------------:|---------:|---------:|---------:|
| balanced_er |           0.241632 |           0.442228 |         0.370451 |           0.31654  | 0.215472 | 0.362097 | 0.152288 |
| dggn_fscfd  |           0.174916 |           0.335802 |         0.343817 |           0.319779 | 0.207619 | 0.365399 | 0.166945 |
| er          |           0.411167 |           0.362684 |         0.281036 |           0.412461 | 0.276643 | 0.389995 | 0.313768 |
| icarl       |           0.382898 |           0.372785 |         0.382197 |           0.374044 | 0.371766 | 0.406121 | 0.371642 |

### Misalignment Recall by Imbalance Strategy:

| method      |   balanced_sampler |   balanced_softmax |   class_weighted |   effective_number |    focal |     ldam |    smote |
|:------------|-------------------:|-------------------:|-----------------:|-------------------:|---------:|---------:|---------:|
| balanced_er |           0        |           0        |         0        |           0        | 0        | 0        | 0        |
| dggn_fscfd  |           0        |           0        |         0        |           0        | 0        | 0        | 0        |
| er          |           0        |           0        |         0        |           0        | 0        | 0        | 0        |
| icarl       |           0.288462 |           0.576923 |         0.692308 |           0.673077 | 0.634615 | 0.730769 | 0.346154 |
