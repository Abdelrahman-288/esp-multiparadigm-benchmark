# Table 5: Resource & Edge Deployment Profiling

| method       | fidelity   |   train_time_sec |   peak_memory_mb |   inference_latency_ms |
|:-------------|:-----------|-----------------:|-----------------:|-----------------------:|
| gdumb        | FAITHFUL   |          3.40248 |          17.4482 |              0.0436571 |
| lwf          | FAITHFUL   |          5.49211 |          17.4922 |              0.0458208 |
| online_ewc   | FAITHFUL   |          5.59387 |          17.5273 |              0.0415088 |
| ewc          | FAITHFUL   |          5.60081 |          17.6855 |              0.041973  |
| icarl        | FAITHFUL   |          5.83229 |          17.5244 |              0.0489944 |
| asbr_cl      | ADAPTED    |          5.96741 |          17.4609 |              0.0420779 |
| finetune     | FAITHFUL   |          6.70806 |          17.4482 |              0.0371377 |
| si           | FAITHFUL   |          6.90915 |          17.6152 |              0.0497345 |
| mas          | FAITHFUL   |          7.6665  |          17.5273 |              0.0628868 |
| dggn_fscfd   | ADAPTED    |          7.73411 |          17.4692 |              0.0523429 |
| lucir        | FAITHFUL   |          8.44286 |          17.5396 |              0.0695808 |
| scil         | ADAPTED    |          9.20051 |          17.4619 |              0.0360762 |
| balanced_er  | FAITHFUL   |          9.90705 |          17.457  |              0.0456968 |
| risca_replay | ADAPTED    |         12.295   |          17.4653 |              0.0487999 |
| cir_buffer   | ADAPTED    |         12.3064  |          17.457  |              0.040264  |
| uciln        | ADAPTED    |         12.392   |          17.5146 |              0.0378682 |
| er           | FAITHFUL   |         15.5903  |          17.457  |              0.0390645 |
| der_plus     | FAITHFUL   |         16.4069  |          17.4614 |              0.0440839 |
| agem         | FAITHFUL   |         17.9181  |          17.4985 |              0.0383178 |
| cumulative   | FAITHFUL   |         19.0211  |          17.5146 |              0.0391004 |
| joint        | FAITHFUL   |         20.0827  |          17.5146 |              0.0392072 |
