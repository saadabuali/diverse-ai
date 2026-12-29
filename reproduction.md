# Reproduction guide

## Environment

The historical code uses CPU PyTorch, NumPy, pandas, SciPy and (from E015) scikit-learn. The pinned `requirements.txt` records versions tested in the packaging environment; older experiments were run on different CPUs/runtime versions. The earlier subset-sum experiments (E004–007) use Linux process forking, `/proc` and `RLIMIT_AS`; use Linux or WSL, not native Windows. Those runs may take substantial time. Check each archived README for hardware, budgets, and exact commands. Do not expect historical deadline-limited results to match bit-for-bit.

Install the dependencies per the root README. `python -m pytest -q` tests the cleaned reference implementation; `python scripts/audit_results.py` validates the archived tables without training. `python scripts/make_charts.py` creates publication figures from the historical CSVs.

## Quick historical reproduction

Each experiment includes a local copy of the necessary prior scripts. Run one snapshot per process because archived files can configure PyTorch threading globally. Some archival programs write files next to the script or overwrite CSVs, so use the provided wrapper, which first copies the whole experiment into `local-runs/`.

```bash
# One seed, quick E012 neural comparison, smaller CPU allowance
python scripts/rerun.py 12 -- --task factorial --seeds 401 --models dense_matched,fused_orthinit --decoders stream --out smoke.csv --ms 100
# Public-data E016, one held-out split
python scripts/rerun.py 16 -- --stage validation --winner mode50 --task digits --seeds 901 --out smoke.csv
```

The first command is a smoke test, not the original 800 ms protocol. Both commands print their output directory. `local-runs/` is excluded from Git. For a full reproduction, copy the entire snapshot once to a scratch directory, run its original instructions there, and aggregate its output tables there. Do not run each task into a separate wrapper copy if you want to use the original aggregation script.

## Archive index

| Experiment | Main script | Original run instructions |
|---|---|---|
| 001 | `floating_phase_experiment.py` | [Added notes](../experiments/exp001/README.md) |
| 002 | `fpn_v02_experiment.py` | [Original README](../experiments/exp002/FPN_V02_README.txt) |
| 003 | `fpn_v03_experiment.py` | [Original README](../experiments/exp003/FPN_V03_README.txt) |
| 004 | `fpn_v04_experiment.py` | [Original README](../experiments/exp004/FPN_V04_README.txt) |
| 005 | `fpn_v05_experiment.py` | [Original README](../experiments/exp005/FPN_V05_README.txt) |
| 006 | `fpn_v06_experiment.py` | [Original README](../experiments/exp006/FPN_V06_README.txt) |
| 007 | `rsn_v07_experiment.py` | [Original README](../experiments/exp007/RSN_V07_README.txt) |
| 008 | `scn_v08_experiment.py` | [Original README](../experiments/exp008/scn_v08_README.txt) |
| 009 | `scn_v09_experiment.py` | [Original README](../experiments/exp009/README.txt) |
| 010 | `scn_v10_experiment.py` | [Original README](../experiments/exp010/README.txt) |
| 011 | `experiment.py` | [Original README](../experiments/exp011/README.txt) |
| 012 | `experiment.py` | [Original README](../experiments/exp012/README.txt) |
| 013 | `experiment13.py` | [Original README](../experiments/exp013/README.txt) |
| 014 | `experiment14.py` | [Original README](../experiments/exp014/README.txt) |
| 015 | `experiment15.py` | [Original README](../experiments/exp015/README.txt) |
| 016 | `experiment16.py` | [Original README](../experiments/exp016/README.txt) |

For CLI help, e.g. `python scripts/rerun.py 12 -- --help`. Original summary scripts may require specific file names and all expected seeds, and shell loops require Bash. Some E013 launchers assume Linux CPU affinity and at least four available cores. Use serial commands if needed and record the scheduling difference.

## Full example: E012

```bash
# Bash, from repository root, after installing dependencies
mkdir -p local-runs
cp -r experiments/exp012 local-runs/full-exp012
cd local-runs/full-exp012
for t in factorial entangled interaction routes; do
  python experiment.py --task "$t" --seeds 401,402,403,404,405,406,407,408,409,410 --models dense_same,dense_matched,learned7,orth_reg,compact7,compact_dense,fused7,fused_orthinit,compact_orthinit --profile --out "val_$t.csv" > "val_$t.log" 2>&1
done
python verify.py > verification.json
python summarize.py > summary.txt
```

This reruns the main validation; screening and half-budget commands appear in the original README. The original used concurrent tasks rather than this serial example. This can alter CPU throughput. Report actual elapsed time, not merely the intended deadline. Do not replace original measurements with the rerun without documenting the change.

## How to assess independent replication

Retain fresh test seeds and strong dense controls. Record CPU/OS/Python/PyTorch versions, training steps, actual process CPU, number of attempts, measured tensor memory, and all failed/late blocks. Freeze selection before validation; report both fixed-attempt and fixed-budget metrics. Include all results, including negatives. Distinguish profiler peaks, model weight bytes and optimizer-state bytes. For a paper-quality result use more independent task families, stronger baselines, an independent replication and multiple-comparison-aware statistics.
