# RACOS and SRACOS

This document describes the **RACOS** (Randomized Coordinate Shrinking) and **SRACOS** (Sequential RACOS) algorithms as implemented in [ZOOpt](https://github.com/eyounx/ZOOpt) (`zoopt/algos/opt_algorithms/racos/`), with reference to the underlying papers, then compares them to this repository’s C++ reimplementation (`owc`).

**Primary references**

- Yu, Qian, and Hu. *Derivative-free optimization via classification* (RACOS).
- Hu, Qian, and Yu. *Sequential classification-based optimization for direct policy search* (AAAI’17, SRACOS).
- ZOOpt sources: `racos.py`, `sracos.py`, `racos_common.py`, `racos_classification.py`.

---

## 1. Background

Derivative-free (zeroth-order) optimization minimizes a black-box objective \(f: \mathcal{X} \rightarrow \mathbb{R}\) using only function evaluations. Many successful methods are **model-based**: they maintain a sampling distribution (the “model”), draw candidates from it, evaluate them, and update the model so that later samples concentrate on promising regions.

**Classification-based optimization** uses a particular model: a binary classifier that labels points as “good” (+) or “bad” (−). Sampling then focuses on the positive region \(D_h = \{ x \in \mathcal{X} \mid h(x) = +1 \}\).

RACOS / SRACOS instantiate this idea with a deliberately simple classifier: an **axis-aligned box** that covers a randomly chosen positive example and excludes all current negative examples. New candidates are drawn:

- with probability \(\lambda\) (ZOOpt / OWC default **0.99**) uniformly from the learned box (after “uncertain bits” resampling; see below);
- with probability \(1-\lambda\) uniformly from the full search space \(\mathcal{X}\) (exploration).

This yields a theoretically grounded, scalable alternative to evolutionary and Bayesian methods on continuous, discrete, and mixed spaces.

```mermaid
flowchart LR
  sample[Sample from model] --> eval[Evaluate f]
  eval --> update[Update classifier / population]
  update --> sample
```

---

## 2. Shared building blocks

Both RACOS and SRACOS share population management, the mixed axis-aligned classifier, ε-greedy sampling, and distinctness checks. In ZOOpt these live in `RacosCommon` and `RacosClassification`; in OWC they live in `RacosCommon`, `CandidateSampler`, and `AxisAlignedClassifier`.

### 2.1 Population and parameters

| Symbol / name | Typical default | Meaning |
|---------------|-----------------|---------|
| `budget` \(N\) | user-set | Total objective evaluations |
| `train_size` \(r\) | 20 | Size of the maintained training set |
| `positive_size` \(k\) | 1 | Size of the positive (good) set \(B^+\) |
| `negative_size` \(m\) | \(r - k\) (e.g. 19) | Size of the negative set \(B^-\) |
| `probability` \(\lambda\) | 0.99 | P(sample from classifier region) |
| `uncertain_bits` \(u\) | auto | Number of free coordinates when sampling from the box |

**Selection.** Sort the working set by ascending objective value. Keep the best `train_size` points. Split them into:

- \(B^+\): the first `positive_size` points (best-so-far elites);
- \(B^-\): the remaining points in that window.

### 2.2 Mixed classification (axis-aligned shrink)

The classifier learns a hypothesis \(h\) as an axis-aligned rectangle (product of per-coordinate intervals) that separates one positive **anchor** from all negatives.

**Fit procedure** (`mixed_classification` / `AxisAlignedClassifier::fit`):

1. Reset the sample region to the full search-space bounds on every coordinate.
2. Choose a random positive solution as the **anchor** \(x^+\).
3. Work on a working copy of the negative list with soft length `len_negative`.
4. Maintain:
   - `remain_index_set`: axes still eligible for cutting;
   - `index_set`: axes eligible to become **uncertain bits** (may shrink for discrete axes).
5. While `len_negative > 0` and `remain_index_set` is non-empty:
   - Pick a random axis \(k\) from `remain_index_set`.
   - Apply a type-dependent cut (below).
6. From the remaining `index_set`, randomly choose \(\min(u, |\text{index_set}|)\) **uncertain** coordinates.

**Continuous axis.** Pick a random remaining negative \(x^-\). Let \(a = x^+_k\), \(b = x^-_k\).

- If \(a < b\): draw threshold \(r \sim U(a, b)\); set region upper bound to \(\min(\text{hi}_k, r)\); drop negatives with \(x_k \ge r\).
- Else: draw \(r \sim U(b, a)\); set region lower bound to \(\max(\text{lo}_k, r)\); drop negatives with \(x_k \le r\).

The axis **stays** in `remain_index_set` (it may be cut again).

**Ordered (integer) axis.** Same geometry with integer thresholds:

- If \(a < b\): \(r \in [a, b)\) (NumPy `randint(a, b)`);
- Else: \(r \in [b, a]\) (`randint(b, a+1)`).

Shrink bounds and delete excluded negatives as in the continuous case. Axis stays reusable.

**Discrete (unordered / categorical) axis.** Delete every negative whose coordinate \(k\) differs from \(x^+_k\). Remove \(k\) from `remain_index_set`. If any negative was deleted, also remove \(k\) from `index_set` (that coordinate is fixed to the positive value and should not be an uncertain bit), unless `index_set` would become empty—in which case \(k\) is put back so sampling still has at least one free bit.

**Sampling from the classifier.** Start from a copy of the anchor. For each uncertain index \(i\), redraw \(x_i\) uniformly inside the shrunk interval (continuous: real uniform; ordered/discrete: integer uniform inclusive). All other coordinates remain equal to the anchor. The result lies in an axis-aligned “slab” that is much smaller than \(\mathcal{X}\) when classification succeeded, yet still explores a few free dimensions.

### 2.3 Distinct sampling

Before accepting a candidate, both algorithms require it to be **distinct** from a pool of already considered solutions (typically \(B^+ \cup B^- \) plus newly accepted samples in the current batch). Equality is exact vector equality.

- Retry until distinct, or give up after `max_distinct_retries` (ZOOpt / OWC: **100**).
- On fully discrete spaces, every 10 retries check whether the (shrunk) space cardinality is already \(\le\) the number of retained samples; if so, stop early (space exhausted).

### 2.4 Automatic uncertain bits

If the user does not set `uncertain_bits`, ZOOpt / OWC use the same heuristic:

| Space | Dimension size | Uncertain bits |
|-------|----------------|----------------|
| Continuous or mixed | \(\le 100\) | 1 |
| | \(\le 1000\) | 2 |
| | \(> 1000\) | 3 |
| Fully discrete | \(\le 10\) | 1 |
| | \(\le 50\) | 2 |
| | \(\le 100\) | 3 |
| | \(\le 1000\) | 4 |
| | \(> 1000\) | 5 |

---

## 3. RACOS (batch mode)

RACOS updates the classifier only after evaluating a **batch** of new solutions. Within one iteration, \(B^+\) and \(B^-\) are fixed, so every classifier trained in that batch is drawn from the same population (and therefore from similar sampling regions). That redundancy is the main motivation for SRACOS.

```mermaid
flowchart TD
  init[Uniform sample train_size] --> sel[Selection B+ B-]
  sel --> batch[Sample negative_size candidates]
  batch --> eval[Evaluate each]
  eval --> merge[Append to data]
  merge --> sel2[Selection again]
  sel2 --> stop{Budget / terminal?}
  stop -->|no| batch
  stop -->|yes| best[Return best]
```

### 3.1 Pseudocode (ZOOpt-aligned)

```
Input: f, Dimension X, budget N, train_size r, positive_size k,
       probability λ, uncertain_bits u

m ← r − k                                    # negative_size
Initialize data ← r distinct uniform samples from X; evaluate each
Selection(data) → (B+, B−); best ← B+[0]
T ← ⌊N / m⌋                                  # number of batch iterations

for t = 1 … T:
  sampled ← B+ ∪ B−
  j ← 0
  while j < m:
    with probability λ:
      h ← MixedClassification(B+, B−, u)
      x ← DistinctSampleFrom(h, avoid=sampled)
    else:
      x ← DistinctSampleFrom(X, avoid=sampled)
    if x is not usable / not distinct: skip and retry   # see §5 for ZOOpt vs OWC
    y ← f(x)
    append (x, y) to data and to sampled
    j ← j + 1
  Selection(data) → (B+, B−); best ← B+[0]
  optionally stop on terminal_value / time_budget
return best
```

### 3.2 Notes

- After selection, `|data| = r`. Each iteration appends \(m\) new evaluations, then selection truncates back to the best \(r\). Net evaluations per iteration: \(m\); total ≈ \(T \cdot m \le N\) (plus the initial \(r\)).
- The paper’s Algorithm 1 phrases the batch as size \(m\) with \(B_t\) starting from \(B^+\) then unioning \(m\) samples; ZOOpt keeps the full training window of size \(r = k + m\) then adds \(m\)—same structure when \(k =\) `positive_size`.
- Stopping: ZOOpt also supports time budgets, intermediate logging, and pluggable stopping criteria; the algorithmic core is the loop above.

---

## 4. SRACOS (sequential mode)

SRACOS forms each training batch by **reusing historical samples** and updates \(B^+\) / \(B^-\) after **every** evaluation. That matches sequential evaluation settings (e.g. direct policy search on a single environment) and removes batch-mode redundancy.

```mermaid
flowchart TD
  init[Uniform sample train_size] --> sel[Selection B+ B-]
  sel --> one[Sample one candidate]
  one --> eval[Evaluate]
  eval --> wr["Replace into B+ with WR"]
  wr --> neg["Replace displaced into B- with WR/RR/LM"]
  neg --> stop{Budget / terminal?}
  stop -->|no| one
  stop -->|yes| best[Return B+ best]
```

### 4.1 Pseudocode (ZOOpt-aligned)

```
Input: same as RACOS, plus Replace strategy for B−
       (WR | RR | LM); B+ always uses WR

Initialize data ← r distinct uniform samples; evaluate; Selection → (B+, B−)
best ← B+[0]
for t = r+1 … N:                              # N − r sequential steps
  sampled ← B+ ∪ B−
  with probability λ:
    h ← MixedClassification(B+, B−, u)
    x ← DistinctSampleFrom(h, avoid=sampled)
  else:
    x ← DistinctSampleFrom(X, avoid=sampled)
  if not distinct: retry (abort after 100 consecutive failures)
  y ← f(x)
  (x', B+) ← Replace((x, y), B+, strategy=WR)   # positive: sorted insert, drop worst
  (_,   B−) ← Replace(x', B−, strategy ∈ {WR, RR, LM})
  best ← B+[0]
  optionally stop on terminal_value / time_budget
return best
```

### 4.2 Replace strategies

After a new point is evaluated:

1. **Positive set (always WR).** Insert the new point into \(B^+\) in sorted order by objective; pop the worst. The displaced tuple \((x', y')\) is handed to the negative update. This guarantees \(B^+\) always holds the best \(k\) solutions among those currently retained.
2. **Negative set (configurable):**
   - **WR (Worst Replace):** replace the worst negative only if the incoming point is better (smaller \(f\)); otherwise discard the incoming point.
   - **RR (Random Replace):** replace a uniformly random member of \(B^-\).
   - **LM (Largest Margin):** among points in \(B^-\), replace the one with largest Euclidean distance to the best point currently in that set (ZOOpt uses \(\min\) by value inside \(B^-\) as the reference).

Empirically (AAAI’17), the choice of negative strategy has little effect on convergence rate; WR is the usual default.

### 4.3 Why sequential can help

Batch RACOS keeps sampling from a fixed \((B^+, B^-)\) even after several poor samples have already revealed that the current box is unhelpful. SRACOS updates the training distribution after each query. Under the paper’s analysis, sequential mode can improve the \((\epsilon,\delta)\)-query complexity when the training-distribution shift reduces KL divergence to the uniform baseline enough to offset a possible increase in classification error—matching the intuition that historical reuse spreads training data while still tracking good regions quickly.

---

## 5. Fidelity comparison: OWC vs ZOOpt

**Verdict:** OWC’s default `AxisAlignedClassifier` + `RacosOptimizer` / `SRacosOptimizer` are a **faithful reimplementation** of ZOOpt RACOS / SRACOS. Differences are mostly robustness, seeding, and API surface—not a different algorithm.

### 5.1 What matches

| Component | Evidence |
|-----------|----------|
| Batch RACOS loop | `budget / negative_size` iterations; sample `negative_size` per iteration; `selection()` after the batch |
| SRACOS loop | `budget - train_size` single-sample updates; WR on positives; configurable WR/RR/LM on negatives |
| ε-greedy sampling | Probability `λ` classifier vs `1−λ` uniform (`CandidateSampler`) |
| Mixed shrink | Continuous / Ordered / Discrete rules mirror `RacosClassification.mixed_classification`, including NumPy-compatible integer ranges |
| Uncertain-bit sampling | Anchor copy + redraw uncertain indices inside shrunk bounds |
| Distinctness | Exact equality; 100-retry cap; discrete cardinality early stop |
| Defaults | `train_size=20`, `positive_size=1`, `probability=0.99`, same `choose_uncertain_bits` schedule |
| Terminal value | Early return when `best ≤ terminal_value` |

OWC’s pluggable `IClassifier` is an extension; unset classifier falls back to `AxisAlignedClassifier`, which is the ZOOpt mixed classifier.

### 5.2 Intentional / minor differences

| Topic | ZOOpt | OWC |
|-------|-------|-----|
| Classifier vs population | Constructs `RacosClassification` with live `_negative_data`; shrink **reorders** that list in place via swaps | Copies negatives before shrinking — population order preserved |
| RACOS non-distinct skip | `while j < m` can retry indefinitely on repeated collisions | Caps consecutive skips with `max_distinct_retries`, then breaks the batch |
| Empty `remain_index_set` | Logs `ERROR: sampled two same solutions…` | Silently breaks the shrink loop, then still selects uncertain bits |
| Init samples / time budget / intermediate logs | Supported | Not in core optimizers |
| SSRACOS / ASRacos / Tune suggest–complete API | Present in ZOOpt | Out of scope |
| RNG | Global `np.random` | Seeded `owc::Rng` |

### 5.3 Mapping of key files

| Role | ZOOpt | OWC |
|------|-------|-----|
| Shared population / selection / distinct sample | `racos_common.py` | `racos_common.cpp` |
| Batch RACOS | `racos.py` | `racos_optimizer.cpp` |
| Sequential SRACOS | `sracos.py` | `sracos_optimizer.cpp` |
| Classifier | `racos_classification.py` | `axis_aligned.cpp` |
| ε-greedy sample | inline in racos/sracos | `candidate_sampler.cpp` |
| Replace strategies | `SRacos.replace` / `strategy_*` | `replace_strategy.cpp` |

---

## 6. Original weaknesses and improvement opportunities

These are limitations of the paper / ZOOpt design (and sometimes of exact-equality sampling in general). Several are already mitigated in OWC; others remain open extensions.

1. **Classifier mutates negative list order (ZOOpt).** In-place swaps during classification permute \(B^-\). That can subtly affect RR’s random indexing and makes debugging harder. OWC already copies negatives before fitting.

2. **Axis-aligned rectangle only.** The hypothesis class cannot represent rotated or strongly correlated “good” regions. Richer classifiers (kernel, tree, neural) are the natural extension; OWC’s `IClassifier` plug-in is the intended hook.

3. **Degenerate cuts.** When the anchor and the chosen negative share the same value on axis \(k\), the continuous/ordered threshold interval collapses to a point. Preferring axes (or negatives) with a clear gap would avoid wasted cuts.

4. **Exact-equality distinctness on floats.** Floating-point duplicates are rare, but near-duplicates waste evaluations and can stall discrete-like quantized spaces. A tolerance or quantized hash would be more robust.

5. **LM distance is unnormalized Euclidean.** Coordinates with different scales or mixed continuous/categorical types dominate the margin. Scale-aware or type-aware distances would better match the “largest margin” intent.

6. **Fixed uncertain-bits heuristic.** Small fixed \(u\) (often 1) under-explores in mid-to-high dimensions. Adaptive or scheduled \(u\) (related to ZOOpt’s high-dimensional / ASRacos line of work) is a known research direction.

7. **Batch RACOS redundancy.** Sampling many points from an unchanged \((B^+, B^-)\) can waste budget on a bad region. Prefer SRACOS for sequential evaluation; that is the paper’s primary fix.

8. **No noise handling in base RACOS/SRACOS.** Noisy objectives need resampling or value suppression (ZOOpt’s SSRACOS). OWC does not yet implement a noise-handling variant.

9. **Infinite retry risk in ZOOpt RACOS.** On crowded discrete spaces, the batch loop may skip forever when every classifier draw collides. OWC’s streak break is a practical improvement.

10. **Global RNG (ZOOpt).** Non-seeded `np.random` complicates reproducibility and parallel experiments. OWC’s seeded `Rng` is preferable for scientific use.

---

## 7. Suggested reading order in this repo

1. [`include/owc/parameter.hpp`](../include/owc/parameter.hpp) — knobs and defaults.
2. [`src/owc/classifier/axis_aligned.cpp`](../src/owc/classifier/axis_aligned.cpp) — mixed classification.
3. [`src/owc/racos/racos_optimizer.cpp`](../src/owc/racos/racos_optimizer.cpp) — batch RACOS.
4. [`src/owc/racos/sracos_optimizer.cpp`](../src/owc/racos/sracos_optimizer.cpp) — sequential SRACOS.
5. [`src/owc/racos/replace_strategy.cpp`](../src/owc/racos/replace_strategy.cpp) — WR / RR / LM.
6. [`examples/compare_suite.py`](../examples/compare_suite.py) — side-by-side settings vs ZOOpt.
