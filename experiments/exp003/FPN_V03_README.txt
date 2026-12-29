FPN V0.3 — Factored Floating Connections
Python 3 + CPU PyTorch + NumPy. Install: pip install torch numpy
Run from this directory: python fpn_v03_experiment.py
Analyze: python fpn_v03_summary.py
The included V0.2 results JSON is used only for the historical reproducibility check.
Training is unchanged from V0.2 (entropy coefficient 0.25); legacy and cached implementations share the same trained weights. Four neural architectures, two training regimes, ten seeds, nine inference methods. CPU inference deadlines include RNG, preparation, candidate generation, precomputed mask lookup and deduplication, but exclude final reporting and allow one discarded block to overrun. Baseline timing sets the budget per seed. Seven randomized-order deadline repeats per method. Exact enumeration is a separate diagnostic that calculates valid assignments directly from the input weights and target; it returns a complete boolean solution mask. Memory is PyTorch-tracked peak extra allocations for one seed, not process RSS or training memory. No continuous-time dynamics are implemented.
Results will vary in time-budgeted regimes with hardware and timing. Fixed-step results are deterministic given comparable PyTorch behavior.
