# Extended 0.5-second hold

Owner requested continuation on 2026-11-06. Non-deployment only. Keep the larger MPC dataset (768 states per refresh), same three seeds, model, learning rate, search settings and acceptance thresholds. Change only the maximum stage budget from 2000 to 10000 updates. Include matched PDE-only baselines at the same budget. Stop each run as soon as all gates pass or at the budget limit. No longer horizon is present in this configuration.

Runs restart from the same initialization and sampling seeds to reproduce the original prefix; the earlier checkpoints lack random-generator state, so an unrecorded approximate resume would weaken reproducibility. These prefixes are computationally inexpensive. Source code is unchanged from the corrected pilot. Preserve all prior results.

Validation anchors have now informed the coverage/budget experiments, so they are validation data, not an untouched final test. Any passing checkpoint requires a separately sampled blind test before a scientific acceptance claim or horizon extension. Finite searched responses are not certified game-value bounds.
