---
name: kaggle-retrieval-reranking
description: Use when building or improving retrieve-and-rerank or top-K ranking pipelines on Kaggle (MRR@K, MAP@K, NDCG@K, Recall@K) — candidate-ceiling decomposition, small-group z-score saturation, antisymmetric pairwise rank-1 challengers, soft-margin fusion, protecting meta-ranker and admission contracts, and source-held-out retrieval validation.
---

# Kaggle Retrieval & Reranking

Evidence-backed lessons from [Enveda CASMI-26](references/enveda-casmi26.md)
(Silver, #175 / 7,425, Private MRR@25 `0.392`, Public `#2,004` at `0.531`) and
general top-$K$ ranking competitions. Pair with `kaggle-competition-playbook`
for CV/LB discipline and `kaggle-code-competitions` for offline inference.

## 1. Decompose the metric ceiling before building another reranker

Factor top-$K$ ranking metrics into candidate reach and conditional ordering:

$$\mathrm{MRR}@K = \mathrm{Recall}@K \cdot \mathbb{E}\!\left[\frac{1}{r} \;\middle|\; r \le K\right], \qquad 1 - \mathrm{MRR}@K = \underbrace{1 - \mathrm{Recall}@K}_{\text{absent from final }K} + \underbrace{\mathrm{Recall}@K - \mathrm{MRR}@K}_{\text{ordering error}}.$$

- **Measure where error lives first.** On CASMI-26's 482-query natural-product
  replay (`ur_v2`), `Prob5050` scored `0.4337` with `Recall@25 = 294/482 = 0.6100`
  and conditional MRR `0.7110`: **68.9%** of the remaining gap to `1.0` came from
  answers absent from the final 25 (upstream retrieval or truncation), vs. **31.1%**
  from ordering retrieved candidates. An oracle fixed-pool reranker capped at `0.6100`.
- **Check duplicate and invalid-entry semantics in the official scorer.** CASMI-26's
  scorer preserved duplicate canonical identities and invalid nonempty entries in
  their original slots (`[A, A, B]` scored `1/3`, not `1/2`). Post-rerank canonical
  deduplication with auxiliary-pool refill is a free structural lever whenever the
  scorer charges slots for duplicates.
- **Respect rank-1 concentration.** Under MRR, moving the truth from rank 2 to 1
  gains `+0.500`; inserting eight previously missing answers at rank 16 earns the
  same `+0.500` *only* if none of the insertions pushes an existing hit down.

## 2. Defeat small-group $z$-score saturation

Within-group standardization (`ddof=1`) is common for fusing heterogeneous ranker
signals inside candidate groups (e.g. same molecular formula, same query cluster).
**Watch its two-candidate failure mode:** for any two distinct finite scores
$x_1 \ne x_2$, sample SD is $|x_1 - x_2|/\sqrt{2}$, so

$$Z_1 = +\frac{1}{\sqrt{2}} \approx +0.7071, \qquad Z_2 = -\frac{1}{\sqrt{2}} \approx -0.7071,$$

**identically whether $|x_1 - x_2| = 0.001$ (noise) or $0.200$ (strong match).**

Two orthogonal mechanisms overcame this in CASMI-26, each reaching our best
displayed Private MRR@25 (`0.392`, `+0.010` vs. `Prob5050` `0.382`):

### Option A: Antisymmetric pairwise rank-1 challenger

Train a compact linear/shallow pairwise model $\Delta_{ij} = -\Delta_{ji}$ over
**raw** (pre-standardization) signal gaps for candidates sharing the incumbent's
group (e.g. same formula):

- Build strictly **odd** features $\phi(j, i) = -\phi(i, j)$ combining linear
  scaled gaps $g_{ij}$, bounded gaps $u_{ij} = \tanh(g_{ij})$, even pair-strength
  interactions $u_{ij} \odot a_{ij}$, and context/modality indicators (no intercept).
- Train with a hybrid hard-negative listwise (`logsumexp`) + calibrated pairwise
  (`softplus`) loss grouped by entity/scaffold (`GroupKFold`).
- At inference, add an explicit incoming-rank prior $\log(r_j / r_i)$ and any
  high-precision auxiliary margins; promote $k = \arg\max_i \min_{j \ne i} D_{ij}$
  to rank 1 **only if** it beats *every* same-group rival by a clear margin
  ($\min_{j \ne k} D_{kj} \ge \tau$) and all coverage guards pass. Otherwise abstain.
- **Evidence (CASMI-26):** 24-weight `Probe G` (ref `59809108`, selected) tied
  `Prob5050` at `0.531` Public yet gained **`+0.010` Private (`0.382 → 0.392`)**
  and beat temperature rescaling `Probe B` (`0.380`, ref `59778657`) by `+0.012`
  Private.

### Option B: Soft-margin standardization for direct channels

When fusing an additional continuous scorer inside small groups, add a variance floor
$\tau^2$ to the sample variance:

$$Z_i^{\mathrm{soft}}(x; \tau) = \frac{x_i - \bar{x}_C}{\sqrt{s_C^2 + \tau^2}}.$$

For a two-candidate group with gap $d = x_1 - x_2$, $Z_1^{\mathrm{soft}} = d / \sqrt{2d^2 + 4\tau^2}$.
With $\tau = 0.05$, a `0.001` noise gap shrinks **70×** (`0.7071 → 0.0100`), while
a `0.200` confident gap retains **94%** weight (`0.6667`).

- **Evidence (CASMI-26):** At fixed neural cutoff `0.960` (`0.386` Private, ref
  `59853657`), adding a flat `soft_margin` forward-spectrum channel gained a further
  **`+0.005` Private** with production `Fwd14` (`0.391`, ref `59853663`) and
  **`+0.006` Private** with `F0_IsoFT` (`0.392`, ref `59853669`, though both scorer
  and weight $\beta$ changed) despite Public losses (`−0.004`, `−0.006`).

## 3. Protect upstream contracts (two fatal traps)

1. **Never drop-in overwrite an input of a frozen meta-ranker.** Swapping a
   newly fine-tuned scorer into an existing feature slot of a trained meta-ranker
   without retraining shifts its input distribution. In CASMI-26 (`Trap #9`),
   swapping fine-tuned `Fwd14-IsoFT` into frozen `A2_3P4M` caused `0:4` rank-1
   demotions locally; keeping `A2_3P4M` inputs frozen and injecting `F0_IsoFT`
   through a separate `soft_margin` channel turned it into `+0.006` Private over
   `cut96`.
2. **Never overwrite upstream admission scores with reranking scores.** When
   reranking an auxiliary/virtual candidate pool that feeds a gated merger
   (`s_cand > z_tower + margin`), store the revised ranking score in a separate
   field (`sn`) and permute the original admission scores (`s`) untouched alongside
   their candidates. Overwriting `s` in CASMI-26 inflated weak candidates past
   rank-1 admission gates and crashed local `val121` by `−0.0248`. Also verify exact
   pre-sort ordering parity before merging (sorting by raw `s` when the pool was
   already ordered by `sn` caused silent parity skips).

## 4. Respect group structure — beware global tail reshuffling

When earlier retrieval stages calibrate which *group* (class, formula, cluster)
belongs at each slot, reordering ranks `2..K` **across groups** can overfit local
replay panels and hurt both leaderboards:

- **Evidence (CASMI-26, `Trap #10`):** Three global cross-formula Product-of-Experts
  tail probes (`A` ref `59778586`, `D` ref `59778379`, `C` ref `59778495`) delivered
  our largest local gains (`+0.0168` to `+0.0300` pooled MRR across 603 queries) yet
  lost **`−0.006` Public and `−0.001` to `−0.003` Private** — even in `Probe A`,
  where rank 1 was held completely frozen.
- Prefer strictly **within-group** swaps (or promoting a single same-group challenger
  while preserving the relative order of all remaining candidates).

## 5. Handle missing modalities and set-level meta-ranking cleanly

- **Separate missingness from poor fit.** If a scorer only covers a subset of inputs
  (e.g. protonated spectra only: `GLACIER` lacked coverage on 34/400 visible CASMI-26
  molecules), never impute a low similarity score. Gate coverage explicitly (e.g.
  boost complementary neural weights only when both fragment models fail coverage
  across the query, and pass explicit missingness flags).
- **Zero-init residual set rankers with `[ABSENT]` tokens.** When learning a
  set-transformer meta-ranker over candidate lists, initialize its residual gate at
  zero over a strong fixed base consensus so training begins at a sane baseline and
  only learns contextual cross-candidate corrections where supported; add a learned
  `[ABSENT]` token to model empty-pool probability without contaminating candidate
  probabilities.
- **Audit neural trigger cutoffs.** High-confidence retrieval cutoffs can leave
  harder Private queries under-scored: raising CASMI-26's library-similarity cutoff
  from `0.825` to `0.960` alone added **`+0.004` Private** (`0.382 → 0.386`, ref
  `59853657`, `0.000` Public delta).

## 6. Validate candidate rescue without library leakage

- **Do not evaluate retrieval rescue on a 100%-recall panel.** A panel where every
  query already contains the truth measures *damage* from bad insertions, never
  *recovery* of missing answers (CASMI-26's 121-query `val121` had 100% recall).
- **Hold out an entire source library and audit concentration.** In CASMI-26's
  exploratory depth-300 PubChem rescue (`PC300`), 83/124 misses were reachable in
  deeper lists, yet **19 of 20** local recoveries came from just two familiar source
  libraries (removing both cut the rank-3 gain to `+0.00289` on 98 queries).
- **Trace the exact dropout funnel** for every miss: outside initial mass/filter
  window, absent from the indexed database, or present in the index but truncated
  beyond rank $K$. Each failure requires a different fix.
