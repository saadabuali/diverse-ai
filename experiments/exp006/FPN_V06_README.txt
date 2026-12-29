Experiment 006: Adaptive Floating Neural Dynamics
Run on Linux or WSL with Python, PyTorch CPU, NumPy, SciPy.
  pip install torch numpy scipy
  python fpn_v06_experiment.py --dims 32 16 24
  python fpn_v06_summary.py

The included raw results were actually generated with the command above on a
single thread of an AMD EPYC 9V74 CPU. 10 seeds, 480 distinct test instances,
12 methods, 5760 evaluations, 90 training runs. CPU timings and time-limited
training steps vary between executions. All phase schedules share one trained
phase checkpoint per dimension and seed. The original V05 solve() source is
reused by dynamic_solve, with only branch ranking and telemetry substituted;
keep the included V05 source unchanged for reproduction.

Four branches per feedback round. Fixed sigma=1, eta=.5, reward EMA=.2, initial
EMA=.25. Reward is clipped new verified solutions per completed branch.
IID/static/structured share a standard Gaussian marginal (structured uses a
randomly shifted golden-ratio sequence through the inverse normal CDF).
Adaptive samples the same iid innovations and changes their mean after each
completed batch using a score-function update; this is discrete feedback, not
an SDE integrator. Phase is reset for each problem. No test tuning.

Common 250ms training budget (one optimizer step can overrun), 10ms inference
budget (block boundary checks and late commits rejected), 64MiB address-space
allowance above inherited process VmSize. Eval methods run in separate forked
workers, with shuffled method order. RSS includes runtime and inherited data,
not solely model allocations. Model loading, tuning, and data preparation are
outside the timed inference/training loops. Fixed and classical methods can
rank once; all dynamic arms rerank every four branches including static/zero
controls. The extra redundant reranking is controlled within phase variants.
Confidence intervals are paired t intervals across 10 seeds, unadjusted.
All exact solution counts are used only for labels, validation, and evaluation;
search rewards use only newly verified returned solutions. All methods use the
same V05 exact completion engine except the standalone classical solvers.
The benchmark is reused from earlier experiments, not a new held-out family.
