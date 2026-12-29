FPN Experiment 004 — harder planted sparse subset-sum benchmark
Python 3, Linux (fork, /proc, RLIMIT_AS), CPU PyTorch and NumPy.
Install: pip install torch numpy
Run in extracted folder:
  python fpn_v04_experiment.py
  python fpn_v04_summary.py
  python fpn_v04_classical_check.py

All original runs: 10 seeds per dimension, 16/24/32 variables, 4 neural and 3 classical/random methods, 3360 problem evaluations. The prior source files are dependencies; V0.3 cached solver is imported unchanged. The network input/output sizes change with dimension. The same mixture loss with entropy coefficient .25 is estimated using 32 uniform correct assignments per problem instead of a full solution mask. Data generated deterministically; exact counts via meet-in-the-middle outside the measured inference pipeline. No test truth masks are used by solvers. Each seed has disjoint test problems.

Training CPU limit 250 ms, validation scale selection separately timed, inference output deadline 10 ms per problem, common absolute address-space cap per dimension equal to parent VMS + 64 MiB. CPU time is checked after blocks; actual execution can overshoot, and discarded block work remains in measured elapsed time. RSS is whole-process peak including imported runtime, inherited data, training, tuning, and inference, not isolated working memory. Output cap 4096 unique solutions (never binding). One training step may overshoot. Optimizer initialization and dataset generation outside training timer. Clock timings vary by machine and load. Results are not a general claim about neural models or all constraint problems.

fpn_v04_results.json contains raw per-problem and worker data. CSV files are subsets of the same data. The summary script computes paired t intervals across 10 seeds and asserts counts and process caps. The separate post-hoc classical diagnostic optimizes meet-in-the-middle by sorting both halves and searches sorted target differences; tests same 160 32-variable problems and counts solutions only when the complete verification finishes under 10 or 50 ms. It uses the same absolute memory cap, but runs in one process, not seed-isolated. Do not mix its results with the original preregistered-style main comparison. All results and timings measured, not simulated.
