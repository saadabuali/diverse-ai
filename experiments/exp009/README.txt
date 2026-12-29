Experiment 009: Elastic Shared Basis Network
Python 3 / PyTorch 2.10 CPU / NumPy / pandas / SciPy. The main experiment uses original Experiment 008 data generation and cached baselines.

Reproduce sequentially (timings will differ by hardware):
  python -m pip install torch numpy pandas scipy
  python scn_v09_experiment.py --out .
  python scn_v09_summary.py --out . --previous scn_v08_results.csv
  python scn_v09_skip_test.py

Original recorded main run used two concurrent single-thread processes, one per task, in separate directories:
  mkdir factorial entangled
  python scn_v09_experiment.py --task factorial --out factorial
  python scn_v09_experiment.py --task entangled --out entangled
  python scn_v09_summary.py --out . --previous scn_v08_results.csv
Separate expanded-SCN check:
  python scn_v09_expanded_check.py --task factorial --out factorial
  python scn_v09_expanded_check.py --task entangled --out entangled

160 main training runs, 280 evaluation records (ablations reuse the elastic weights). A separate expanded-SCN check adds 20 training runs and 40 paired execution records. Both test families use ten seeds. Primary coverage is mean distinct correct outputs / 8. Time-limited trials use nine sampling seeds per model; fixed-attempt trials use a common seed. CPU-time deadlines are blockwise, with late blocks discarded; overhead of late computations is present in elapsed time. No hard memory ceiling; peak tensor allocation estimate is not process RSS. Training computes both routes; only inference skips unused projections. The gate penalty .05, rank choices and widths were fixed prior to the run. The wider maximum rank required narrower hidden features and removal of the basis bias to fit 2,832 parameters, so architectural comparisons do not isolate rank alone. Forced ranks are inference ablations, not independently trained fixed-rank networks. Two processes ran concurrently (one CPU thread each); timings can be affected by shared hardware. Experiment 008 fixed-step baseline coverage/accuracy and deterministic coverage reproduced exactly in all 60 checks. The 2 ms budget is especially sensitive to the 32-attempt block size.
An initial run was terminated after detecting incremental output CSV corruption caused by concurrent file snapshotting. All reported main results come from the complete clean rerun in a temporary directory. No damaged records are included.
