Experiment 014 — dense-space optimization, CPU-only
Dependencies: Python 3, PyTorch (tested 2.10.0+cpu), numpy, pandas, scipy.
All four tasks and streaming decoding are inherited from Experiment 013. 8 valid 12-bit outputs per input; 1536 train, 256 test; batch 64. The routes task is simulated. Screen seeds 601–603; validation seeds 611–620. All models share a batch RNG schedule for a given seed. Compact dense optimizers start from the same effective model as shallow SCN. Full-size controls use their prior dense architecture. Screened learning rates are embedded in experiment14.py (suffix in thousandths). Full controls use the selected compact RMSprop and Adam rates, not a separate full-size tuning sweep.
Primary compact budget: 400 ms training process CPU time and 4 ms inference process CPU time per 256-input batch. Full controls: 800/8 ms. Both inference budgets evaluated on every model; 32/256 fixed attempts measured too. Three repetitions per decoding setting. Optimizer creation/warmup, data preparation, and factor expansion are outside timed budgets. Training can overrun by one step and late inference blocks are discarded. Timing was variable; largest actual training run 592.0 ms against 400 ms for a compact model. Maximum mean elapsed inference (three repeats) 14.64 ms against 4 ms and 40.23 ms against 8 ms. Fixed-attempt coverage helps distinguish timing effects. No hard memory cap, no total process RAM measurement. State byte counts include tensors, not Python overhead. Training step memory measured on a representative seed/task, inference memory on first validation seed per task, profiler-based additional tensor high-water estimates. Intervals unadjusted, paired over ten seeds averaging all four tasks.

Reproduce (run commands from this folder):
for task in factorial entangled interaction routes; do
 python experiment14.py --task "$task" --seeds 601,602,603 --out "screen_$task.csv" > "screen_$task.log" 2>&1 &
done
wait
for task in factorial entangled interaction routes; do
 python experiment14.py --task "$task" --seeds 611,612,613,614,615,616,617,618,619,620 --models rms6,scn6,adafactor30,tangent12,adam12,factrms12,adamw12,sgd100,full_rms6,full_adam12 --profile --out "val_$task.csv" > "val_$task.log" 2>&1 &
done
wait
python summarize14.py
python profile_training.py

Actual screening was interrupted by a runtime limit; factorial and routes seed 603 were rerun, and finish_*.csv supersede any incomplete records from original screen. screen.csv is the 216-record cleaned screening set. The validation contains 400 unique records, all completed. Timing-dependent results will vary with machine and load. Code for all dependencies inherited from Experiment 013 is included.
