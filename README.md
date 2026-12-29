# DiverseAI

**Efficient generation of multiple correct solutions with small neural networks**

An independent, AI-assisted experimental research project exploring how a neural network can discover more distinct reference answers under constraints on model size, CPU time and memory. It contains 16 research iterations, including negative results, a small runnable reference implementation, and reproducible analysis of archived measurements.

> **Research status:** experimental, not a general-purpose AI system or a proven novel architecture. The results below come from different controlled comparisons; no single model has achieved every efficiency target. The strongest full-size conventional models still outperform compact variants at half the computation in the tested settings.

## Highlights

| Controlled comparison | Candidate | Baseline | Result |
|---|---:|---:|---:|
| E012 orthogonal SCN vs parameter-matched dense, both streaming (8 ms inference allowance) | 90.89% | 86.77% | +4.12 percentage points coverage |
| E012 streaming vs IID random, same SCN | 90.89% | 69.90% | +30.03% relative coverage |
| E012 streaming vs IID, actual inference CPU time | 5.09 ms | 8.32 ms | −38.83% CPU time |
| E012 streaming vs IID, additional inference tensor peak (32 attempts) | 405,508 B | 487,424 B | −16.81% tensor memory |
| E012 compact vs full-size parameter-matched dense | 1,361 | 2,832 | −51.94% trainable parameters (not equal coverage) |
| E012 compact SCN vs similarly sized dense, both streaming | 82.51% | 70.86% | +11.64 pp coverage |
| E014 Adafactor vs Adam, same dense model | 964 B | 10,376 B | −90.71% optimizer tensor state (existing optimizer) |
| E016 mode vs marginal distillation (256 candidates) | 81.80% | 77.29% | +4.52 pp coverage |
| E016 mode distillation vs direct compact training, total CPU matched | 81.80% | 86.29% | **−4.49 pp coverage** |

Sources: [audited headline metrics](results/headline_metrics.csv), [main table inventory](results/inventory.csv), and the original [experiments](experiments/). These are macro-average solution-coverage percentages, not classification accuracy. The E012 full-size comparison has a paired 95% t interval of +3.33 to +4.91 pp over ten fresh seeds; intervals are unadjusted. Timing is approximate and system-specific. Memory numbers measure tensor payloads, not total process RAM.

![Experiment 012: coverage across four tasks](docs/figures/coverage_by_task.png)

![Experiment 012: decoder comparison](docs/figures/decoder_coverage.png)

![Experiment 012: decoder resource measurements](docs/figures/decoder_resources.png)

## Run a live demo

Use Python 3.11–3.13 (the release was tested with Python 3.13), Git and a CPU. No GPU, network service, model checkpoint or API key is needed after installing dependencies. Linux or WSL is required for some early historical experiments; the demo is ordinary Python/PyTorch.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python demo.py --task factorial --steps 300
```

For a CPU-only PyTorch wheel, install it first using the official CPU index:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Try `python demo.py --task entangled --size full --steps 300` or add `--json` for machine-readable output. The demo trains an orthogonally initialized shared-basis model (SCN) and a dense model on the same train split, then evaluates both random and streaming decoding at exactly 256 candidates per held-out context. It uses equal steps, **not** equal CPU time; results are live single-seed measurements, not a replication of the historical tables. [Example actual demo output](results/demo_smoke.json).

### Check the measurements and regenerate the charts

```bash
python -m pytest -q
python scripts/audit_results.py
python scripts/make_charts.py
```

The audit checks the 16 principal CSV tables (23,040 evaluation rows, including repeated inference/ablation rows, not 23,040 training runs), ten seeds per table, unique row keys, coverage bounds, the later validation grids, and the restored E015 aggregate against original task-level CSVs. It recalculates all headline metrics and confidence intervals. Historical code also passes syntax compilation. This is data integrity/aggregation verification, **not independent reproduction of all training runs**. See [release validation](docs/validation.md).

## How the model works

A shared encoder produces features `h(x)`. The network predicts a common basis `b0(x)` and seven learned basis directions. Eight output modes are linear combinations of those basis directions:

$$\ell_k(x)=b_0(x)+\sum_{j=1}^{7}c_{kj}b_j(x).$$

A Walsh–Hadamard initialization changes the basis coordinates without changing the initial effective logits. After training, factorized weights are expanded once into a dense decoder for inference. Seven basis directions plus a common component can span all eight modes: the full-rank factorization changes the optimization parameterization, not necessarily representational capacity.

The streaming decoder starts from the thresholded most probable output of each mode, selects its five least-confident bits and enumerates their 32 subsets in Gray-code order. Consecutive proposals within a mode differ by one bit. It is a heuristic, not exact probability ranking. Different modes can generate the same candidate, and only distinct reference matches count. The reference sets are used for evaluation, not to choose the candidate sequence.

See [mathematical notes](docs/mathematics.md) and [benchmark definitions](docs/benchmarks.md).

## Experiment history

| Experiment | Research question | Outcome |
|---|---|---|
| [001](experiments/exp001/) | Floating-phase links | Did not beat noisy baselines |
| [002](experiments/exp002/) | Entropy-based specialization | Partial improvement; no efficiency win |
| [003](experiments/exp003/) | Factored rotation computation | Verified speedup for the phase implementation |
| [004](experiments/exp004/) | Larger subset-sum instances | Classical search wins |
| [005](experiments/exp005/) | Learned constraint-guided search | No advantage over strongest classical controls |
| [006](experiments/exp006/) | Adaptive phase feedback | No consistent benefit |
| [007](experiments/exp007/) | Residual exploration memory | Fixed non-repeating search stronger |
| [008](experiments/exp008/) | Shared solution basis | Compositional advantage, entangled weakness |
| [009](experiments/exp009/) | Elastic basis selection | Expanded rank helps; gate collapses |
| [010](experiments/exp010/) | Progressive basis training | Extra supervision too costly; fixed rank 7 promising |
| [011](experiments/exp011/) | Learned vs fixed factorization | Stronger dense control narrows the lead |
| [012](experiments/exp012/) | Orthogonal initialization and streaming decoding | Strongest controlled positive result |
| [013](experiments/exp013/) | Compact architecture tuning | Beats compact controls; not full-size at half budget |
| [014](experiments/exp014/) | Dense-space preconditioning | Custom method loses; established low-memory optimizers useful |
| [015](experiments/exp015/) | Joint output distributions | Joint models lose; XOR optimization verified; public digits added |
| [016](experiments/exp016/) | Diversity-preserving distillation | Better than tested KD controls; loses at equal total training CPU |

![Experiment 016: matched teacher cost comparison](docs/figures/distillation.png)

## Repository layout

```text
src/diverse_ai/   Cleaned model, decoding and benchmark reference code
experiments/      16 self-contained historical snapshots, including raw CSV/JSON,
                  source, local dependencies, logs and original instructions
results/          Recomputed headline metrics, hashes, audit and demo evidence
scripts/          Recalculate results, figures and safe historical reruns
docs/             Mathematics, benchmarks, limitations, reproduction and figures
tests/            Numerical and behavioral tests
demo.py           Train and evaluate two models locally
.github/          Continuous integration workflow (not yet run on GitHub)
```

Historical dependencies are deliberately duplicated inside the snapshots so older code can run without importing newer, changed implementations. Run archival scripts in isolated directories; some overwrite their output files. [Full reproduction guide](docs/reproduction.md).

## Limitations and research integrity

- The four late synthetic benchmarks have 12 binary output bits, not open-ended reasoning. The earlier subset-sum task is distinct. The public digits task uses binarized image patches and empirical held-out answers, not exhaustive semantic correctness.
- CPU time is process CPU time on the recorded runtime. Training and inference checks are block/step-based, can overrun, and exclude some setup costs. The classical route solver knows the generating cost function and achieves 100% coverage. Do not claim neural superiority over it.
- Comparisons use measured model parameter counts, deployed tensor bytes, and estimated profiler allocation peaks; these are not full-system RAM, energy or FLOP measurements. Teacher computation and target caches are accounted for in E016.
- Baseline tuning and architectures evolved; cross-experiment absolute timings are not directly comparable. E011 demonstrates why strong controls matter. Selected settings may benefit from screening. Intervals are unadjusted for multiple comparisons.
- This project was developed with extensive OpenAI ChatGPT assistance for research ideation, mathematics, code generation, execution, analysis and documentation. The historical experiments were executed in an AI-assisted environment. A repository maintainer should personally review, rerun and understand the code before representing the work in an application or publication. No claim of independent authorship, peer review or novelty is made.
- No license has been selected by the owner. Public visibility alone does not grant an open-source license. See [release notes](docs/validation.md) before publishing.

## References and next steps

See [references](docs/references.md) for prior work and the public dataset. Next research milestone: compare probability-guided decoding with strong exact and heuristic enumerators on larger, genuinely constrained outputs, and validate efficiency using fixed compute and independent data. This is a proposed direction, not a measured result.
