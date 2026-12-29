Experiment 011: Shared Reasoning Factorization, 2026-12-28
CPU: AMD EPYC 9V74, PyTorch 2.10.0+cpu, one thread per worker.

Screening: nine methods, 3 tasks, seeds 30-32, 81 completed runs. Due to incremental file export truncation, the screen_results_from_logs.csv is reconstructed from all 81 console records (coverage rounded to 2 decimals). Full unrounded screening metrics are not claimed. Selection: highest average 8ms coverage orth_reg; compact7 selected for compression. All nine methods retained for independent validation.
Validation: nine methods x three tasks x ten fresh seeds (100-109), 270 runs. All metrics are from complete fresh CSV records. Primary metric mean exact distinct valid coverage in a batch of 256 problems, with 8 ms CPU allowance and 800 ms training allowance. Secondary 32 attempts and 2 ms. All methods share cached probability sampling, verifier, Adam lr=.003, batch 64. Each seed/task has a distinct teacher, with 1536 training examples and 256 held-out examples, 8 distinct shuffled 12-bit correct outputs. Same teacher used for train/test within a seed. Interaction teacher uses fixed Walsh basis with input-dependent interaction strengths (not a neutral test of all possible bases). Mechanism controls start from the same effective function and encoder; their parameter counts are 2776 vs 2832. Dense_matched has 2832 with different encoder dimensions. Compact7 has 1361 vs compact_dense 1347. Original direct MLP has a narrow decoder bottleneck. Latent MLP omitted in this round, having been a weak baseline in prior experiments. Expanded deployment model bytes assume only fused weights retained; expansion is performed once before timing. Rank-three expanded SCN has 17184 bytes vs 11328 training parameter bytes, so it is not a strict deployment memory match. Rank-seven expansion reduces model weights from 11328 to 11104 bytes. Inference memory counts profiler-tracked dynamic tensor allocations, not RAM or training memory. No hard memory cap. CPU deadline check at block boundaries, late blocks discarded. Reported averages include overrun time; no strict time guarantee. Timing depends on hardware and scheduling. Confidence intervals are paired t intervals over 10 seed-level means, unadjusted for multiple comparisons. The additional half-budget diagnostic was decided after main validation and uses the same 10 seeds. No real-world generalization or scientific novelty established.

Reproduce (Python 3, torch numpy pandas scipy; CPU only):
for task in factorial entangled interaction; do python experiment.py --task "$task" --seeds 30,31,32 --out screen_$task.csv > screen_$task.log; done
python screen_parse.py
python experiment.py --task factorial --seeds 100,101,102,103,104 --profile --out val_factorial_a.csv
python experiment.py --task factorial --seeds 105,106,107,108,109 --profile --out val_factorial_b.csv
python experiment.py --task entangled --seeds 100,101,102,103,104,105,106,107,108,109 --profile --out val_entangled.csv
python experiment.py --task interaction --seeds 100,101,102,103,104,105,106,107,108,109 --profile --out val_interaction.csv
python summarize.py
for task in factorial entangled interaction; do python half_budget.py --task "$task" --out half_$task.csv > half_$task.log; done
python summarize_half.py

We ran four validation workers concurrently; timings can differ if reproduced serially. All calculations used original truth targets and exact bitwise match. Actual measurements only, no extrapolated results.
