# The FIX segmentation (new in 1.9, optional)

`--segmentation fix` on `run.py segment` or `run.py all` re-fits the breath/pause segmentation so that fast breathing
is no longer merged two breaths at a time. **It is off by default.** Without the flag every output is the same as in
1.8, and the paper's results use the default.

```bash
python run.py all --exp "<experiment_dir>" --segmentation fix --out outputs_fix
```

Use a separate `--out` folder for FIX runs, so default and FIX results never mix.

## What it changes

The default segmentation fits each episode in 8 s blocks with fixed limits. FIX keeps the same episodes, the same
breathing voxel and the same conditioned signal, and re-runs the fit of every block with four changes. T is the block's
own breathing period (the strongest frequency of the block between 48 and 360 per minute):

| setting | default | FIX | why |
|---|---|---|---|
| breath-motion length | 0.20–0.35 s | 0.6 T to 0.9 T, kept within 0.12–0.20 s (shortest) and 0.21–0.35 s (longest) | a breath cycle shorter than 0.20 s cannot fit, so two breaths were fused into one cycle |
| cost of a new breath (`c_seg`) | 0.5 | 0.25 | a small second breath is then counted as a breath, not hidden in the pause |
| longest pause | 2.5 s | 1.6 T (at least 0.30 s) | a pause can no longer hold a whole extra breath; a real long pause ends the clean run instead |
| fastest block rate searched | — | 360 per minute | where the heart (~400–460 per minute) dominates the signal, it would otherwise be fitted as breathing |

Below ~155 breaths per minute the breath limits equal the default ones; at 300 per minute and faster they equal the
fast bounds (0.12–0.21 s) that `--breath-bounds auto` uses for fast breathers.

How a run proceeds:
1. The recording is segmented exactly as by default, including the fast-breather check (`--breath-bounds`).
2. Each episode's `segments` are re-fitted with FIX from the stored breathing signal (npz `raw`). The default
   segmentation is kept in `outputs/segments/default_dp/`.
3. The breath check runs again on the FIX segments. Every later step reads the FIX segments.

In `outputs/segments/<rec>.json`, a FIX substrate has `"segmentation": "fix"`, the settings (`segmentation_params`),
the breath check of the FIX segments (`breath_check`) and that of the default ones (`breath_check_default_dp`).
`breath_bounds_s` still gives the bounds that found the episodes. Only the npz `segments` array differs from the
default; `trace`, `raw` and the episode list are the same.

An existing default substrate can be converted without the raw data (then re-run the metric steps on it):

```bash
python engine/segfix.py outputs/segments/<rec>
```

`run.py segment / all --segmentation fix --skip-existing` does the same for a recording already segmented by default.

## What it does to the results

**Breathing against whole-body plethysmography** (WBP; 13 held-out paired sessions, scored as in the paper):

| | default | FIX |
|---|---|---|
| matched breaths | 16,679 | 17,064 |
| breath duration, limits of agreement | −93 to +106 ms | −74 to +74 ms |
| breaths within 10 % of WBP | 80.0 % | 87.3 % |
| merged / split breaths (share of pairs) | 2.4 % / 0.8 % | 0.8 % / 1.6 % |
| 4 s breathing-rate windows within 10 % | 85.1 % | 93.4 % |
| window limits of agreement | −56 to +38 /min | −34 to +30 /min |
| clean breathing | 117.8 min | 113.5 min (−3.6 %) |

- Every one of the 13 sessions improves on both measures. Merges above 300 breaths/min drop from 74 % to 23 % of pairs.
- **These settings were chosen by looking at these 13 sessions, so the table shows what the fix can do, not a blind
  validation.** Two checks the choice did not see: on B16, windows within 10 % go from 89.8 % to 96.9 %; B17 (a fast
  breather) at the default bounds goes from 5 % to 92 % (8 weeks) and from 47 % to 93 % (7 weeks), without the
  per-recording fast-bounds switch.
- In the home cage, against breathing derived from implanted ECG (9 sessions), windows within 10 % go from 96.9 % to
  97.5 %, with 1 % less usable time. This check shaped the 360 per minute ceiling, so it is not untouched either.

**Heart rate** (checked 2026-12-06; `hr`, `b2b` and `rate` run unchanged on the FIX segments):
- Against implanted ECG (8 sessions) FIX is no more accurate and covers less: the rate level has 127.4 instead of
  136.3 minutes with a value (93.8 % → 94.3 % within 5 %); the beat level is unchanged (66.7 min, 97 % within 5 %).
- In the Mecp2 cohort (41 recordings at 8 weeks or older), null mice lose 8 % of their clean breathing and of their
  rate-level time, and wild-type mice are unchanged. Where both have a value, they agree (97.7 % within 5 %). The
  genotype heart-rate comparison is null either way.
- FIX helps where the default segmentation halves breathing in part of a recording. In Match1Mouse1, the default
  heart rate (574 bpm) was a breathing harmonic in those stretches; with FIX it is 469 bpm.

## Caveats

- **A mouse breathing faster than 360 per minute is halved by FIX** (Animal_B_13, ~400 per minute, lost a third of its
  clean breathing). The breath check after FIX flags it, and QC says *REVIEW*. Use the default segmentation for it
  (`outputs/segments/default_dp/`).
- FIX ends clean runs at long pauses. Slow, irregular breathers (the null mice) therefore have less clean breathing,
  and every per-clean-minute number moves with it.
- **Not checked under FIX:** the breathing phenotype numbers (Stettner metrics, `ttot_cv`, pause distribution) and the
  apnea rule. The apnea step re-fits its multi-voxel and witness signals with the default fit; FIX changes only the
  chosen-voxel pauses it starts from and the clean-breathing minutes it divides by. The apnea rule was validated
  against WBP on the default segmentation (`APNEA.md`).
- To report results from FIX, run every recording with it. Do not mix default and FIX outputs in one analysis.

`engine/segfix.py` is the research code's `methods.FIX` (2026-11-28) ported with the same constants and arithmetic.
On the 62 home-cage and ECG recordings of the heart-rate check and the 18 WBP sessions, it gives the research FIX
segmentation exactly (4,234 episodes, every segment equal).
