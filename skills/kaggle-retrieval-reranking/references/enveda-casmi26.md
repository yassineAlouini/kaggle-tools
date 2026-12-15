# Enveda CASMI-26 Case Study: Retrieval, Reranking & Controlled Final-Week Ablations

Recorded 2026-12-15 from team `Yassine Alouini` (`team_id: 17205333`) in
[Enveda CASMI 2026 — Molecule Identification from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
([Official Leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)).

- **Official standing:** **#175 / 7,425** (Top 2.36%, Silver Medal), **Private MRR@25 = `0.392`** (Public `#2,004` at `0.531`, **`+1,829`** shakeup climb).
- **Medal thresholds (7,425 teams):** Gold `#24` (displayed `0.433`), Silver `#371` (displayed `0.382`, rank range `#334–372`), Bronze `#742` (displayed `0.374`).
- **Selected Final-2 entries (verified in Kaggle UI):** **Astra G** (`ref 59809108`, `0.531` Public / **`0.392` Private**) and **Astra B** (`ref 59778657`, `0.531` Public / `0.380` Private). Four submissions across 151 scored runs achieved `0.392` Private (G, `VT2 + G`, `cut96 + F0_IsoFT`, and multi-component Dec 12 `PyScript V4ENT`).
- **Source code & full writeup:** [enveda-casmi26/WRITEUP.md](https://github.com/yassineAlouini/enveda-casmi26/blob/master/WRITEUP.md).

## 1. Controlled Final-Week Ablation Ledger (Off Byte-Identical `Prob5050`)

Local replay panels held candidate lists fixed across `482` natural-product queries (`ur_v2`) and `121` filtered timsTOF queries (`val121`, `603` pooled). A dash indicates a Stage-1/multi-component run without a directly comparable fixed-list replay.

| Submission | Ref | Isolated Mechanism | `ur_v2` Δ | Pooled `603` Δ | Public LB (Δ) | Private LB (Δ vs Base) | Marginal Δ vs Parent |
|---|---:|---|---:|---:|---:|---:|---:|
| `Prob5050` (Base) | `59625154` | `0.5*p5 + 0.5*p4` within-formula, `cut=0.825` | `0.00000` | `0.0000` | `0.531` (`0.000`) | `0.382` (`0.000`) | Reference |
| **`Astra G` (Selected)** | `59809108` | 24-wt antisymmetric same-formula R1 duel | `+0.00992` | `+0.0137` | `0.531` (`0.000`) | **`0.392` (`+0.010`)** | **`+0.010` vs Base** |
| `Astra B` (Selected) | `59778657` | Same-formula `ICE/GL` softmax temp (`T=0.12`) | `+0.00687` | `+0.0101` | `0.531` (`0.000`) | `0.380` (`−0.002`) | `−0.002` vs Base |
| `Probe A` (Trap #10) | `59778586` | Rank 1 frozen + global cross-formula PoE tail | `+0.01911` | `+0.0168` | `0.525` (`−0.006`) | `0.381` (`−0.001`) | `−0.001` vs Base |
| `Probe D` (Trap #10) | `59778379` | Agreement R1 + global PoE tail ranks 2–25 | `+0.02326` | `+0.0243` | `0.525` (`−0.006`) | `0.381` (`−0.001`) | `−0.001` vs Base |
| `Probe C` (Trap #10) | `59778495` | Adaptive H3+H4 + global PoE tail | `+0.02699` | `+0.0300` | `0.525` (`−0.006`) | `0.379` (`−0.003`) | `−0.003` vs Base |
| `VT Bugfix v2` (`0.825`) | `59834371` | Admission-score-preserving VT rerank (`sn` vs `s`) | — | — | `0.531` (`0.000`) | `0.382` (`0.000`) | `0.000` vs Base |
| `cut = 0.960` Control | `59853657` | Raise neural request cutoff `0.825 → 0.960` | `+0.00173` | `+0.0034` | `0.531` (`0.000`) | **`0.386` (`+0.004`)** | **`+0.004` vs Base** |
| `cut96 + ProdFwd14` | `59853663` | Direct flat `soft_margin(ProdFwd14, τ=0.05, β=0.50)` | `+0.00701` | `+0.0121` | `0.527` (`−0.004`) | **`0.391` (`+0.009`)** | **`+0.005` vs `cut96`** |
| `cut96 + F0_IsoFT` | `59853669` | Direct flat `soft_margin(F0_IsoFT, τ=0.05, β=0.65)` | `+0.01186` | `+0.0176` | `0.525` (`−0.006`) | **`0.392` (`+0.010`)** | **`+0.006` vs `cut96`** |
| `VT2 + G` (Mount-Safe) | `59874554` | Mount-priority VT2 C27 + `Probe G` C28 (`0.825`) | — | — | `0.531` (`0.000`) | **`0.392` (`+0.010`)** | `0.000` vs `G` |
| *`PyScript V4ENT`* | *`59729578`* | *Dec 12 multi-component stack (uncontrolled)* | — | — | *`0.509` (`−0.022`)* | ***`0.392` (`+0.010`)*** | *Confounded* |

## 2. Attribution Limits & Key Quantitative Takeaways

1. **`VT2` vs. `Probe G` factorial check:** At 3-decimal Private precision, `Prob5050 = 0.382`, `VT2 = 0.382`, `G = 0.392`, and mount-safe `VT2 + G = 0.392`. The `+0.010` Private gain was already present in standalone `G`; `VT2`'s incremental Private effect was unresolved at 3 decimals (and Slot 5 also added the competition-slug mount priority fix).
2. **`ProdFwd14` vs. `F0_IsoFT` confound:** Relative to `cut96` (`0.386`), both direct channels clearly helped (`+0.005` and `+0.006` Private despite `−0.004` and `−0.006` Public), but comparing `0.391` vs `0.392` does not isolate fine-tuning because weight $\beta$ (`0.50 → 0.65`), fold count, and similarity weighting all changed.
3. **`Logit5050` vs. `Prob5050` confound:** `Logit5050` (`0.527` Pub / `0.381` Priv) used neural weight `0.65` while `Prob5050` (`0.531` Pub / `0.382` Priv) used `0.50`, so probability normalization alone was not isolated.
4. **Selection-sensitive CV–LB correlation:** Across `Prob5050`, `G`, and the three `cut96` variants ($N=5$), `ur_v2` Pearson $r$ vs. Private was `+0.948`. Adding `Probe B` lowered it to `+0.664`. Including global-tail `Probes A, D, C` flipped it to **`−0.385`** ($N=9$; pooled `603`-query $r = -0.208$). All eight variants improved locally while only four improved privately.
5. **Leaderboard range restriction & paired SE:** Across all `151` scored runs, Public–Private Pearson $r = 0.970$; for `Pub >= 0.500` ($N=75$), $r = 0.653$; for `Pub >= 0.520` ($N=38$), $r = 0.274$. Six runs tied at `0.531` Public spanned `0.380–0.392` Private. With ~125 Public / ~275 Private molecules and `Probe G` vs `Prob5050` paired per-molecule SD `0.0879` on `ur_v2`, illustrative paired SEs were `0.0079` (Public) and `0.0053` (Private), making a `+0.010` gain easy to hide behind a Public tie.
6. **Private Top-500 shakeup (subgroup stat only):** `244/500 (48.8%)` of Private Top-500 teams came from outside Public Top 500 and `130/500 (26.0%)` from outside Public Top 2,000; score Pearson $r = -0.034$, rank Spearman $\rho = +0.010$ within the Top-500 subgroup.
