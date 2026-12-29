Experiment 008: Shared Basis Computation Network
CPU-only; tested with Python 3.13, PyTorch 2.10.0+cpu, NumPy 2.3.5, Intel Xeon Platinum 8573C, single thread.
Reproduce:
  pip install torch numpy pandas scipy
  python scn_v08_experiment.py --out . --seeds 10 --train-ms 800 --steps 300
  python scn_v08_summary.py
The default run recreates the CSV. The delivered run was executed in several sequential seed ranges using --start, --seeds, and --task. Training and inference time results will vary by CPU and runtime. Fixed-step non-timing results are deterministic for the same software and CPU settings (not guaranteed across platforms).

Benchmark: 12 real input features, exactly 8 distinct 12-bit correct answers, 1536 training and 256 held-out inputs per seed/task. Factorial teacher flips three disjoint groups of 4 bits. Entangled teacher has 8 independent output maps over shared nonlinear teacher features; examples with duplicate outputs are rejected. Teacher mode labels are shuffled independently. A different teacher and data set per seed and task. Both tasks and all controls were chosen before the first runs. Uniform mixture likelihood, Adam 0.003, batch 64. No validation hyperparameter search.

All three models have 2832 trainable parameters; cached inference uses identical RNG and verification code, caches all 8 probability vectors and uses 32-candidate blocks. Training time includes forward/backward/update, excludes model creation and optimizer construction. Inference timing includes network, probability cache, sampling, exact target membership and prospective update, excludes RNG construction and final metric reporting; last block is discarded if late. A block or a training step can overrun. True answer sets are available to the evaluator only. 9 timed replicates per budget, reported means per seed; fixed-32 timings are medians of 7 replicates. Memory is estimated peak incremental PyTorch CPU allocation from profiler events, fixed 32 draws, not whole-process RAM or a hard memory cap. SCN expansion ablation reconstructs dense mode weights from learned basis weights once per batch; it could also be precomputed offline.

Statistical summaries are unadjusted paired t intervals over 10 seed-level differences. Time-matched and fixed-step regimes are distinct training runs; do not conflate them. The tasks are synthetic, factorial structure intentionally favors compositional inductive bias, and no real-world or novelty claim is proven. Raw results include every run, not merely favorable ones.
