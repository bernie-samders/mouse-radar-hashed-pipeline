# Locked release: mouse_radar_pipeline v1.9.0

This release fixes the code of the breathing, apnea and heart-rate pipeline used for our paper, so that anyone can check
they have exactly that code, byte for byte. Locked on 2026-12-08.

## What changed since v1.8.0

v1.8.0 was locked on 2026-11-24, with lock digest
`daf7174b1e01f19f320694c454eaf0efeefdd6edb6f3480941df6ac1daa78baa`.
v1.9.0 adds an **optional segmentation fix** (`--segmentation fix` on `run.py segment` / `all`, `SEGFIX.md`):
the same episodes and voxels, with each episode's breath/pause fit re-run using breath bounds and a pause ceiling set
from each 8 s block's own breathing rate. It removes most breath merges in fast breathing.
- **Without the flag, every output is the same as in v1.8.0.** The default segmentation, breathing metrics,
  apnea, `hr`, `b2b` and `rate` run the same code; the paper's results use the defaults.
- The fix (`engine/segfix.py`) is the research code's `methods.FIX` ported with the same constants and arithmetic. Its
  settings were chosen on the 13 held-out WBP sessions, so its WBP scores are not a blind validation (`SEGFIX.md`).
- Compared with v1.8.0, the package files that differ are:

  - `README.md` (changed)
  - `SEGFIX.md` (added)
  - `engine/segfix.py` (added)
  - `engine/segmentation.py` (changed)
  - `pipelines/qc.py` (changed)
  - `run.py` (changed)

**What this lock date means.** The fix's settings were chosen on 2026-11-27/28 and checked on heart rate on
2026-12-06; this release packages that code. The lock fixes it from 2026-12-08 on. It is not a registration made before
those results were seen.

## What is locked

Every file listed in `MANIFEST.sha256`, byte for byte:
- the pipeline code and its documentation;
- this file and the license;
- the environment the release was run in (`requirements-lock.txt`).

The **lock digest** is the SHA-256 of `MANIFEST.sha256`. It is published with the archived release (Zenodo record,
Software Heritage) and in the paper. It can't be written inside the release, since it is computed from it.

## How to verify a copy

```bash
python verify_lock.py                       # re-hashes every file, prints the lock digest
python verify_lock.py <published digest>    # also compares it with the published one
```

You can also check the files with standard tools: `sha256sum -c MANIFEST.sha256` on Linux, or `shasum -a 256 -c
MANIFEST.sha256` on macOS. Then `sha256sum MANIFEST.sha256` gives the lock digest.

`.gitattributes` (`* -text`) makes git check the files out exactly as stored on every OS. Without it, a Windows checkout
with `core.autocrlf=true` rewrites line endings and every hash changes.

## Checks built into the pipeline

The heart-rate method, the beat-to-beat tracker and the rate tracker are byte-identical copies of the validated research
files. The pipeline checks their SHA-256 on every run (`FROZEN_SHA256` in `pipelines/hr.py`, `pipelines/b2b.py` and
`pipelines/hr_curve.py`), and every heart-rate output records the result (`frozen_code_ok`).

| frozen component | SHA-256 |
|---|---|
| `engine/b2b_beats.py` | `a3ffffc38659b2e6c6672b4eac2a1ae4e0e75251cc968e3e072d4a53406d2960` |
| `engine/hr_final_pipeline.py` | `ff87ce110acf85e43da484c0f6768d41342cd0009886d831d3905a3dea97fdb0` |
| `engine/pll_tracker/beams.py` | `cd2d190d49f05d33fab350dcfd5e31ee33a9ee1b55514652782a425ac9b02e26` |
| `engine/pll_tracker/beamx.py` | `02d33b783037273e00c7fa7ada8a9fc541a96a5fa05fe59401d21535cd8e1ab8` |
| `engine/pll_tracker/pf.py` | `6539457d7cc8a4d153c20f4b4899426d6d1f5d354c3864aef5f27f4c9bb2f6a8` |
| `engine/pll_tracker/pll.py` | `ed0c1e99c8372961ca9dbc8d672936f462150cd71d7a29d742f830599f474ff6` |
| `engine/pll_tracker/pll_variants.py` | `f4557ee80312e7a835fd82d1164bbc63678d2733a55851856fb083271b37be59` |
| `engine/pll_tracker/variants.py` | `ec120946ca3de567e7417fd574423b064c95f21e5879c4fd75ba36512d5e40da` |

## Environment

`requirements-lock.txt` lists the environment the release was run in.
- Other numpy / scipy / numba versions have not been tested. Last-digit floating-point differences could move a
  beat-to-beat result near its abstain threshold, and the rate tracker's particle filter can amplify them.
- The paper's results use the defaults (`python run.py all --exp <recording folder>`).

## Provenance

The code was exported from commit `974a54a12836a53333f0ccdf04a16c6b54cd5c5f` of the authors' development repository. In that repository the
package tree is `eda3026314041aba15ba384ac8e50aad1df64708`. The exported bytes are the git blobs, not a working-tree copy.
