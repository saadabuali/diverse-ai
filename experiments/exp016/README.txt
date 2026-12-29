Experiment 016: Diversity-Preserving Mode Distillation
Python 3, PyTorch 2.10.0+cpu, scikit-learn 1.8.0, numpy, pandas, scipy.

Reproduce:
  pip install torch numpy pandas scipy scikit-learn
  python experiment16.py --stage screen --out screen.csv
  for task in factorial entangled interaction routes digits; do
    python experiment16.py --stage validation --winner mode50 --task "$task" --out "val_$task.csv"
  done
  python summarize16.py

Screen seeds 801-803; validation seeds 901-910. 5 tasks reuse Experiment 015 data generator. Each full-size teacher trained for ~500 CPU ms using RMSprop (.006), each compact student ~250 ms; direct_total and full_total use measured teacher training + target generation + 250 ms. All neural models use identical streaming bit decoder from Experiment 015. Screening primary metric: coverage at 256 candidates, averaged equally over tasks and seeds. Mode50 selected on screening only. CPU timing is process time. Training time includes optimizer construction, excludes model construction and dataset creation. Inference includes generating and matching candidates against reference answer IDs. Late inference blocks discarded, so actual elapsed time can exceed deadline. Fixed-candidate tests do not impose a time deadline. No external solver used to generate neural test-time candidates.

Marginal method averages teacher mode probabilities and matches average student probabilities. Sampled method stores one independently sampled binary answer per teacher mode per training input and matches teacher samples using the ordinary mixture NLL; fixed samples are reused. Mode method matches teacher/student head indices through soft Bernoulli cross-entropy, plus supervised mixture NLL. Head labels are internal to teacher, not ground-truth labels. Both teacher probability and sample caches are generated for every task/seed; target timing includes both. Cache_bytes in CSV is the individual target tensor size, not total resident cache; both are retained during this implementation, so double that field for combined payload. No hard memory limit. Optimizer state counts tensors; profiling measures peak additional inference tensor allocations for one seed per task, not process RSS. Digits references are held-out empirical completions, not exhaustive valid answers. Lookup construction is not timed; it only serves as a reference baseline. Synthetic task ground truth is eight distinct target answers. Paired t intervals use seed-level means over 5 tasks, unadjusted for multiple comparisons.

Screen interrupted after 13 of 15 task-seed groups were committed. Last two groups (803 routes and digits) were rerun; screen_all.csv is complete. Screening and validation run concurrently by task for some groups. Compare measurements within this round; runtime can vary. Screen_all.csv has 93 rows (90 students, 3 lookup); validation.csv has 360 rows (350 neural, 10 lookup). Teacher training is shared among students experimentally but each distilled row is charged full teacher training and cache generation to estimate stand-alone cost.
