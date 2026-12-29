# Mathematical notes

## 1. Problem and metric

For an input $x$, let $S(x)$ be its finite reference set of binary outputs and $A(x)$ the sequence of candidates produced by a model. Distinct coverage is

$$C(x)=\frac{|S(x)\cap \operatorname{set}(A(x))|}{|S(x)|}.$$

Report the macro mean across contexts, then across tasks and seeds when paired. Repeated valid samples do not increase coverage; accuracy instead counts valid attempts divided by all attempts. The early subset-sum rounds use variable-cardinality exact sets and may report fractional coverage (0–1); later rounds report percentages (0–100). Do not combine them into a single accuracy score. Digits uses held-out empirical references rather than an exhaustive set.

## 2. Mixture model

Eight equally weighted modes each predict 12 Bernoulli logits. For a binary answer $y$ and mode $k$,

$$\log p(y\mid x,k)=y^T\ell_k(x)-\sum_d\operatorname{softplus}(\ell_{kd}(x)).$$

Marginalize the unobserved mode with a stable log-sum-exp:

$$\mathcal L=-\mathbb E_{x,y}\left[\operatorname{logsumexp}_k\log p(y\mid x,k)-\log 8\right].$$

Target ordering is shuffled; there is no ground-truth mapping to mode indices. This is a likelihood objective, not a guarantee that each head discovers a distinct solution.

## 3. Shared basis and effective weights

For encoder width $H$ and rank $R$, let $b_j=W_j h+a_j$. Then

$$\ell_k=b_0+\sum_{j=1}^R c_{kj}b_j,$$
$$W_k^{\mathrm{eff}}=W_0+\sum_j c_{kj}W_j,\qquad a_k^{\mathrm{eff}}=a_0+\sum_j c_{kj}a_j.$$

The decoder has $(R+1)D(H+1)+KR$ trainable parameters (with biases), not counting the encoder. For $D=12,K=8,R=7$, rank-seven weights can span the entire mode dimension. With full encoder widths 27/19 and the first encoder bias omitted, there are 2,832 trainable parameters. The compact 16/9 encoder gives 1,361. The expanded snapshots contain 2,776 and 1,305 FP32 values respectively (11,104 and 5,220 bytes). Expansion time is excluded from historical inference timings. The clean implementation copies the encoder into a separate immutable inference snapshot; historical archives retain their original code.

## 4. Orthogonal initialization

Let $H_8$ be the unnormalized Walsh–Hadamard matrix with entries $(-1)^{\operatorname{popcount}(i\mathbin{\&}j)}$. Its first column is one; its columns are orthogonal and $H_8^TH_8=8I$. Stack the original effective weights and biases along modes, and re-express them with $H_8^{-1}=H_8^T/8$. Use the remaining seven columns as initial learned codes. The new basis reconstructs the same effective weights. The codes subsequently train freely. This is a change of parameter coordinates, not additional representational power. Tests check initial-logit equality and expanded-logit equality within floating point tolerance.

## 5. Streaming Gray-code decoder

For each mode, start with bit $1[\ell_d>0]$. The cost of flipping one bit relative to the mode MAP answer is $|\ell_d|$. Select the five smallest costs; represent their flips with integer masks. For $r=1,\dots,31$, the transition from Gray code $g(r-1)$ to $g(r)=r\oplus(r\gg1)$ toggles bit $\operatorname{ctz}(r)$. XOR that corresponding output mask with the previous candidate. Each mode emits 32 distinct candidates, giving up to 256 proposals for eight modes. This searches the same restricted subcube as the structured bank, but without materializing all candidates. It does **not** sort globally by likelihood, guarantee unique candidates across modes, or cover all $2^{12}$ outputs. Verification is a separate operation; the search does not look at reference matches.

## 6. Other tested mechanisms

- E001–003: shared random phase rotates pairs of hidden coordinates. The identity $WR(\theta)h=Wh\cos\theta+WJh\sin\theta$ enables reuse, but no superior diversity was established.
- E009: conditional ranks 3/7 with cost penalty. Nearly every gate selected rank seven. E010 supervises ranks 1/3/7 simultaneously; intermediate quality improved at equal steps, not conclusively at equal CPU.
- E014: a factorized matrix $W=AB$ updated by gradient descent has first-order effective change $\Delta W\approx-\eta(AA^TG+GB^TB)$, where $G=\nabla_W\mathcal L$. The custom dense tangent approximation is not identical and lost to RMSprop. Adafactor and RMSprop are existing optimizers, not inventions.
- E015: local groups add interactions $\sum_{a<b}J_{ab}y_ay_b$ to unary logits and compute a local partition function. Two-bit rank permutations are affine over GF(2); XOR masks eliminate repeated lookups. Exact local distributions do not imply global optimality. Pair/triple models lost overall.
- E016: mode KD uses soft Bernoulli cross-entropy between corresponding teacher/student logits and probabilities, mixed with supervised mixture NLL. Indices are directly matched, not permutation-invariant. It beats the tested KD alternatives but loses to direct training after charging teacher CPU.

## 7. Statistical reporting

For paired seed-level coverage differences $d_s$, the archived analysis reports $\bar d\pm t_{0.975,n-1}s_d/\sqrt n$ (usually ten seeds). Tasks are averaged equally inside each seed; no multiplicity correction. These intervals describe variability over the particular seed/task generation, not all possible datasets or real-world models. Screening results are kept separate from fresh-seed validation; some later diagnostics reuse seeds.
