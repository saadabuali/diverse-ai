Experiment 015 — Constraint-aware joint decoding
Python 3, torch 2.10.0+cpu, sklearn 1.8.0, numpy, pandas, scipy. CPU only, one torch thread per process; five task processes concurrently in screen/validation. 135 screening and 400 main validation neural training runs; 288 and 610 evaluation records respectively (including 3 and 10 lookup records). Additional diagnostic training and timing runs are separate. Screen seeds 701–703. Fresh validation seeds 711–720. Synthetic teachers differ by seed except the fixed route terrain. Digits uses random splits of the same public 1797-image sklearn dataset (not independent populations), 1257 training images, 540 held-out. Context = digit class one-hot + two visible thresholded pixels; outputs = binarized central 3x4 patch. Test contexts have >=2 distinct held-out patterns and occur in train. References may overlap train patterns; all test image rows disjoint within a split. Coverage is macro-average across contexts and then tasks and seeds. Empirical references do not exhaust valid completions. Lookup uses only training patterns, ranked by frequency; table construction not timed, stored bytes count output ID tensor payload only, not dictionary/keys. Lookup has no learned weights. Route classical solver has known cost function. 
Compact models trained for 250 ms process CPU; full-size 500 ms. Approximate deadlines, late blocks excluded from coverage but charged in actual elapsed time. Model initialization, optimizer construction, warmups, data prep and SCN expansion outside timed budgets. Fixed 32/256 candidates also evaluated. No hard memory cap. Inference peak additional tensor allocations profiled on one validation seed per task for fixed 32 candidates, not full process RAM. Optimizer state payload only. Training scratch memory not profiled. Confidence intervals unadjusted, paired across ten seeds averaging tasks equally. Some model sizes differ; densewide 1404 parameters, pair input 1367, triple 1391, same-width dense 1295. All tested joint models start with the same unary network as same-width dense, zero couplings. Full-size baselines used learning rates inherited from 014, not independently tuned on new task.
Screen used original grouped decoder; two task-seed files were interrupted and rerun (finish_*.csv supersede original partials). Validation uses equivalent XOR implementation for pair tables, and skips an unused table in independent-bit decoder. Verified all 24 local permutations, 30 paired coverage/accuracy checks, and zero-coupling loss equivalence. Diagnostic compares both implementations on identical weights, 10 repeats per task/model, single process. Gray search is a heuristic over five local rank bits, not exhaustive or globally probability sorted.

Reproduce from package directory (results paths may overwrite supplied CSVs):
for task in factorial entangled interaction routes digits; do
 python screen_original.py --task "$task" --seeds 701,702,703 --out "screen_$task.csv" > "screen_$task.log" 2>&1 &
done
wait
# Remove finish_*.csv after a complete screen rerun; these are recovery records from actual run.
for task in factorial entangled interaction routes digits; do
 python experiment15.py --task "$task" --seeds 711,712,713,714,715,716,717,718,719,720 --models dense_rms,densewide_rms,dense_ada,scn,pair_input_rms,triple_static_rms,full_adam,full_rms --validation --profile --out "val_$task.csv" > "val_$task.log" 2>&1 &
done
wait
python summarize15.py
python verify15.py
python diagnostics.py
Timing-based results depend on machine and load. See val_results.csv and paired.csv for all measurements.
