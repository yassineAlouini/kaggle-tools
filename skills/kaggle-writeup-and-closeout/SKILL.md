---
name: kaggle-writeup-and-closeout
description: Use when writing a final Kaggle solution WRITEUP.md with publication-grade figures, running an adversarial peer review on results and math, or closing out a completed competition repository (disabling timers/schedules, cleaning data caches, verifying links and tests).
---

# Kaggle Solution Writeup & Competition Closeout

Standards distilled from the RSNA Knee 2026 reviews and the Enveda CASMI-26
post-mortem (`#175 / 7,425`, Silver). Pair with `kaggle-leaderboard-analysis`
(`kt leaderboard-plot`, `kt competition-progress`) for board visualizations and
`kaggle_tools.tracking.Ledger` for verified submission histories.

## 1. Audit every equation and claim against the submitted code

Before publishing a writeup, decompress and inspect the **exact submitted notebook**
(not an earlier draft script) for every mathematical statement:

- **Official scorer vs. post-processing:** Distinguish what the competition scorer
  enforces from what your notebook cleans up (e.g. CASMI-26's official scorer kept
  duplicate predictions in rank slots, while Cell 29 `dedup_refill()` removed them).
- **Exact implementation details:** Verify 0-based vs. 1-based indexing, `ddof=0`
  (population) vs. `ddof=1` (sample) standard deviation, additive $\varepsilon$ vs.
  zero-guard branches, clipping bounds, inclusive (`>=`) vs. strict (`>`) cutoffs,
  query-level vs. group-level coverage flags, and fallback branches.
- **Exact training vs. inference split:** State clearly if cross-validation used
  $K$ folds while production deployed a $(K+1)$-th full-data refit, and report both
  the metric that improved and any OOF metric that traded off (CASMI-26 `Probe G`:
  OOF pairwise log loss improved `0.04051 → 0.03557` while strict all-peer win rate
  dipped `89.49% → 89.35%`).

## 2. Attribution discipline and statistical honesty

- **Selected vs. retrospective runs:** Always separate the official Final-2 selected
  submissions (verified from the Kaggle UI — the submission API export omits
  selection flags) from higher-scoring unselected or retrospective runs.
- **Immediate parent controls:** Attribute stacked or follow-up experiments against
  their immediate parent control, not only the root baseline (e.g. CASMI-26 direct
  forward channels added `+0.005` and `+0.006` Private over the `cut=0.960` control,
  which itself added `+0.004` over `Prob5050` — not `+0.009`/`+0.010` solely from
  the forward channel).
- **Disclose confounds explicitly:** Whenever two variables changed together (such
  as fusion space + weight in `Logit5050` vs. `Prob5050`, or scorer + $\beta$ in
  `ProdFwd14` vs. `F0_IsoFT`), state that the comparison does not isolate either factor.
- **Show sensitivity checks on CV–LB correlations:** Never publish a small-$N$
  subset correlation without checking what happens when excluded/failed probes are
  added back. In CASMI-26, `ur_v2` vs. Private Pearson $r$ dropped from `+0.948`
  ($N=5$) to `+0.664` (`+Probe B`) to `−0.385` across all 9 final-week probes.
- **Qualify restricted-range subgroup statistics:** Metrics computed over the
  Private Top 500 (e.g. score $r = -0.034$, rank $\rho = +0.010$) describe Top-500
  mobility and must not be extrapolated to the full leaderboard. Similarly, distinguish
  range-restricted high-tier correlations from full-history correlations.
- **Honest reproducibility scope:** State clearly what the repository reproduces
  offline (code, notebook hashes, validation summaries, tests) versus what requires
  external competition/third-party dataset mounts, private checkpoints, or archived
  leaderboard exports. Credit upstream public notebooks and libraries explicitly.

## 3. Publication-grade figures and regression tests

- **No hardcoded local paths in plotting scripts:** Accept leaderboard and
  submission exports via CLI arguments (`--subs-json`, `--shakeup-csv`) or build
  validation figures offline from tracked summary CSVs (`--validation-only`).
- **Visually inspect every rendered PNG** before committing:
  - No clipped observations (verify axis limits against `min`/`max` of plotted data).
  - Zoom rectangles match exact zoom-panel viewports.
  - Diverging colormaps for signed rank/score changes are zero-centered
    (`TwoSlopeNorm(vcenter=0)`), with rank axes starting at `1` (never `0`).
  - Overlapping exact ties carry explicit multiplicity labels (`×2`) so hidden
    runs aren't miscounted.
  - Legends never overlap bars or annotations; stated `N` matches plotted points
    (don't label `public > 0.05` as "all non-zero").
- **Add a data-integrity test for published tables:** Mirror CASMI-26's
  `tests/test_final_validation.py` — assert every number published in `WRITEUP.md`
  matches the tracked validation CSV and `submissions.jsonl` ledger, and run an
  automated checker confirming 100% of relative Markdown links resolve on disk.
- **Run an independent adversarial review before publishing:** Ask a second model
  (e.g. Codex CLI) to verify math against submitted code, recompute leaderboard
  stats from raw exports, inspect every PNG, and flag overclaimed attributions.

## 4. Competition closeout hygiene sweep

Run this sweep before pushing the final wrap-up commit and archiving the session:

```bash
# 1. Check for uncommitted edits (including from parallel agent/Codex sessions)
git status -sb

# 2. Check for active competition systemd user timers or dashboard services
systemctl --user list-units --all | grep -iE "<comp_slug>|trackio|spectra"

# 3. Check Dagu jobs & lingering schedules (NEVER restart dagu.service while jobs run!)
dagu ps
grep -rn "^schedule:" ~/.config/dagu/dags/*<comp_slug>* 2>/dev/null

# 4. Check cloud/Colab runtimes and disk usage
colab list 2>/dev/null || true
du -sh . && df -h /
```

1. **Stop and disable** competition-specific `systemd --user` timers and UI services
   (`systemctl --user disable --now ...`).
2. **Comment out** every remaining `schedule:` line in `~/.config/dagu/dags/*<comp_slug>*`
   without restarting `dagu.service` (restarting kills running jobs from other
   competitions).
3. **Clean local storage safely:** Once final models/datasets are archived privately
   on Kaggle, delete git-ignored `data/`, `ext/`, `artifacts/`, untracked `runs/`
   checkpoints, and dead-end scratch scripts (CASMI-26 freed ~350 GB while retaining
   100% of git-tracked files).
4. **Final verification gate:** Run `pytest` (including writeup table checks) +
   relative Markdown link checks, confirm zero leaked `/home/...` scratch paths in
   tracked scripts/docs, commit and push cleanly to `origin/master`, and terminate
   any lingering idle subagents.
