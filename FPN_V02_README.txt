FPN experiment 002 — Phase specialization learning

Install: python -m pip install torch numpy
Run: python fpn_v02_experiment.py --seeds 10 --steps 200
Summarize: python fpn_v02_summary.py

The runner imports the unchanged architecture, dataset, verifier and evaluation functions
from floating_phase_experiment.py. Lambda=0.25 was selected before the run; entropy
is summed over eight binary outputs then averaged across cases and configurations.
All four neural architectures use both losses; 10 paired seeds, 200 steps and a
separate approximately matched-training-CPU-time regime. Each seed has one shared
inference CPU-time budget for all variants in both regimes. Training CPU budgets
may overrun by one optimizer step; inference may compute one discarded block.
CPU timings vary by machine/run; fixed-step quality metrics are deterministic on
this environment. The memory profiler records tracked tensor allocations only,
for one seed; training memory and total process RAM were not measured.

Files: fpn_v02_results.csv/json are all 170 rows (160 model fits, 10 uniform
random references); fpn_v02_summary.json/log contain means and paired approximate
95% t intervals, fpn_v02_run.log is the execution log, and floating_phase_results.json
is the original V0.1 result file used for the deterministic replication check.
All ten original seeds and all seven non-timing metrics per architecture match.
Uniform random is an equal-attempt reference only, not a time-matched comparison.
The paired confidence intervals reflect seed variability on a fixed dataset and
are unadjusted for multiple comparisons. No new held-out dataset was tested.
