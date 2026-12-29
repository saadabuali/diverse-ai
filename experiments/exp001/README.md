# Experiment 001 — Floating Phase Networks

This is the first historical snapshot, recovered from the original archive. It tests a shared random rotation of hidden activation pairs against deterministic, noisy, latent and uniform controls on small subset-sum instances.

From a scratch copy of this directory:

```bash
python floating_phase_experiment.py --out floating_phase_results.json --seeds 10 --steps 200
python floating_phase_diagnostics.py
```

The principal historical CSV, JSON and log are included. CPU-budget comparisons depend on runtime and the fixed benchmark; the perturbation diagnostic is post hoc. The initial approach did not establish an advantage over optimized noisy baselines. Do not interpret it as a continuous-time implementation or evidence of general-purpose superiority.
