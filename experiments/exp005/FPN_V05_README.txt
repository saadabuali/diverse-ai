Experiment 005 — Constraint-Guided Floating Network (CGFN V0.4)

Reproduce on Linux or WSL with Python 3, CPU PyTorch, NumPy and SciPy:
  pip install torch numpy scipy
  python fpn_v05_experiment.py --seeds 10
  python fpn_v05_summary.py

Files: fpn_v05_experiment.py is the new prototype. Dependencies from Experiments 001–004 are included. Results JSON contains every evaluation and worker metadata; CSV contains one row per evaluation. Summary JSON and logs are generated from the actual run.

Protocol: same generated subset-sum problems as Experiment 004 (256 train, 24 validation, 160 disjoint test problems per dimension). Partition descending-weight assignments into 4 or 6 prefix bits, then enumerate middle sums and look up exact matching 12-bit suffix sums. Controller scores binary subtree viability, learned using exact training labels (not test labels), using a common mixture binary log-likelihood and 0.25 entropy penalty. One phase shared across an entire frontier at inference; independently sampled training angles across states. Gaussian perturbations use norm-matched expected squared displacement per state. Validation selects perturbation scales by mean discounted gain over 24 validation problems, 3 draws each. Fixed, noisy and floating models have identical parameter counts. Phase-off is evaluated after phase using the same model and worker; its memory peak is cumulative. Analytic priority is residual proximity to half the remaining total. All methods independently verify each output from original integer weights.

Limits: 250 ms process-CPU training loop, 10 ms process-CPU inference per problem, common RLIMIT_AS ceiling (parent VMS + 64 MiB per dimension). Train step and search block boundaries can overrun; only outputs verified before the deadline are counted. The optimized MITM is all-or-nothing if its entire output batch misses the deadline. Dataset/label preparation, validation tuning, model/optimizer initialization and Python process startup are outside training budget and should be considered for end-to-end costs. Resident memory includes shared inherited runtime and data, not just solver workspace. Actual timing and seed outcomes can vary by machine, CPU scheduling and number of training steps completed. No continuous-time stochastic dynamics implemented. No claim of novelty or general-purpose advantage.
