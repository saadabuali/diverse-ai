# Benchmarks and evaluation

| Family | Experiments | Inputs and reference answers |
|---|---|---|
| Subset sum | 001–007 | Integer weights/target; all matching binary subsets, exact enumeration or meet-in-the-middle. 8 variables initially; 16/24/32 later. Distinct exact assignments. |
| Compositional (`factorial`) | 008–016 | 12 Gaussian features; random nonlinear teacher creates base 12-bit vector and all 8 combinations of three disjoint four-bit flips. Designed to favor compositional structure. |
| Entangled | 008–016 | 12 Gaussian features; eight independently generated teacher maps over shared nonlinear features. Reject examples with duplicate outputs. |
| Interactions | 011–016 | Fixed Walsh-basis teacher with input-dependent amplitudes, eight distinct binary references. May favor orthogonal structures. |
| Routes | 012–016 | Simulated 7×7 monotone grid; 12 toll features, 924 possible 12-step routes. Eight cheapest paths by exact cost; classical solver knows cost function. Not real traffic. |
| Digits | 015–016 | scikit-learn `load_digits`: 1,797 recorded 8×8 handwritten images. Threshold pixels at 8. Input is class one-hot + two visible pixels; predict binary central 3×4 patch. Split 1,257 train/540 test images; contexts must occur in train and have at least two distinct held-out patterns. |

Five families are retained in the final experimental rounds; subset-sum is historical. Synthetic conditional tasks usually use 1,536 training and 256 held-out examples per seed. Route geometry is fixed across seeds; toll inputs vary. Digits splits reuse the same public dataset and are not independent datasets. Training and test image rows are disjoint per split, but reference patterns can overlap. The lookup baseline retrieves training-only patterns by context frequency. No private images or downloaded datasets are shipped; scikit-learn provides the public dataset locally. See E015 `experiment15.py` for exact pixel coordinates and splits.

## Comparability

- Training CPU allowances and candidate block sizes changed over the project. Compare models **within the same experiment** and budget/decoder regime. Fixed-attempt metrics are not matched-compute results.
- Timing uses process CPU and includes candidate verification in later rounds. Some early solver tests use process address-space caps, while late tensor profilers do not enforce a hard cap. Check each original README for the exact timing boundary.
- Exact classical algorithms can be much stronger when constraints/costs are known. E012's route baseline achieves all 8 references by evaluating known costs. It is not a comparable learned model, but is the better practical algorithm on that task.
- The reference generator is part of benchmark creation and scoring. Neural candidate sequences never receive the test reference IDs as model input. Evaluators use reference IDs only to calculate coverage and accuracy. For digits, valid unobserved completions may be scored as misses.
