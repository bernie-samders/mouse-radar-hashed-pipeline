r"""segfix.py -- the FIX segmentation (new in 1.9, opt-in: run.py segment / all --segmentation fix; see SEGFIX.md).

FIX re-fits each episode's breath/pause DP with four changes, each set per 8 s block from T = 1 / the block's spectral
peak (Hann periodogram of the DP input, 48-360 /min):
  breath-motion bounds  [clip(0.6 T, 0.12, 0.20), clip(0.90 T, max(0.21, lo + 0.04), 0.35)]  (default: 0.20-0.35 s fixed)
  c_seg                 0.25   (default 0.5; a small second breath costs less as a new breath than inside the pause)
  pause ceiling bmaxP   max(1.6 T, 0.30 s)   (default 2.5 s; a pause cannot hold a whole extra breath)
  block-rate ceiling    360 /min   (a block peak on the heart, ~400-460 /min, would set fast bounds and fit heartbeats)
Episodes, chosen voxels, conditioning and every other substrate array stay the default segmentation's: only `segments`
changes. The DP input is cond_decimate(npz `raw`), the stored chosen-cell magnitude, so FIX can be applied to any
existing substrate without the raw cube.

Ported from the research code (output/paper_figs/wbp_validation/segfix/methods.py, methods.FIX =
"adapt0.6-0.90+cseg0.25+pcap1.6+cap360", 2026-11-28): same constants and arithmetic. The settings were chosen on the 13
held-out WBP sessions, so the WBP scores in SEGFIX.md show what the fix can do; they are not a blind validation.

    python segfix.py <segments_dir>/<rec>      # re-segment an existing substrate in place (default one -> default_dp/)
"""
from __future__ import annotations
import os, sys, json, shutil
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import conditioning as CD

NAME = "fix"
BAND_LO_BPM = 48.0              # block-period search band floor (breath_check.BAND_BPM)
CAP_BPM = 360.0                 # block-period search ceiling: fastest breathing seen in these mice ~320 /min (B17, ng511)
ADAPT = (0.6, 0.90)             # breath-motion bounds as fractions of T
B_FLOOR, B_SPLIT, B_CEIL = 0.12, 0.21, 0.35   # = the fast bounds' floor, their ceiling, the default ceiling (s)
B_DEFAULT_MIN = 0.20            # the default floor: slow breathing gets the default bounds
B_GAP = 0.04                    # bmaxB >= bminB + 0.04 s
C_SEG = 0.25
PCAP = 1.6                      # pause ceiling in units of T
PMIN_S = 0.30                   # ... never below 0.30 s
NFFT = 4096
DEFAULT_DP_DIR = "default_dp"   # where the default segmentation is kept, next to the FIX one
PARAMS = dict(name=NAME, block_s=8.0, block_rate_band_bpm=[BAND_LO_BPM, CAP_BPM], breath_bounds_T=list(ADAPT),
              breath_min_s=[B_FLOOR, B_DEFAULT_MIN], breath_max_s=[B_SPLIT, B_CEIL], c_seg=C_SEG,
              pause_ceiling_T=PCAP, pause_ceiling_min_s=PMIN_S, research_name="adapt0.6-0.90+cseg0.25+pcap1.6+cap360")


def block_T(x, fs, hi=CAP_BPM):
    """Breathing period (s) of one 8 s DP block: 60 / the Hann-periodogram peak in [48, hi] /min."""
    x = (np.asarray(x, float) - np.mean(x)) * np.hanning(len(x))
    F = np.abs(np.fft.rfft(x, NFFT)) ** 2
    f = np.fft.rfftfreq(NFFT, 1 / fs) * 60
    b = (f >= BAND_LO_BPM) & (f <= hi)
    return 60.0 / f[b][np.argmax(F[b])]


def fix_kw(x, fs):
    """segment_two knobs for one 8 s block x at fs (segmentation._episode_segments calls this per block)."""
    kw = dict(CD.SEG_KW)
    kw["c_seg"] = C_SEG
    T = block_T(x, fs, CAP_BPM)
    lo = float(np.clip(ADAPT[0] * T, B_FLOOR, B_DEFAULT_MIN))
    kw["bminB_s"] = lo
    kw["bmaxB_s"] = float(np.clip(ADAPT[1] * T, max(B_SPLIT, lo + B_GAP), B_CEIL))
    kw["bmaxP_s"] = float(max(PCAP * T, PMIN_S))
    return kw


def fix_segments(js, z):
    """FIX `segments` (object array, one [n_seg, 5] float32 per episode) for a substrate's json dict + npz arrays."""
    import segmentation as SEG
    fs = float(js["fs"])
    segs = np.empty(len(js["episodes"]), dtype=object)
    for ep, e in enumerate(js["episodes"]):
        xd, fs125 = CD.cond_decimate(np.asarray(z["raw"][ep], np.float64), fs)
        segs[ep] = SEG._episode_segments(xd, fs125, float(e["t0"]), kw=fix_kw)
    return segs


def resegment(seg_dir, rec, log=print):
    """Replace <seg_dir>/<rec>'s `segments` with FIX. The default substrate moves to <seg_dir>/default_dp/; the json gains
    `segmentation`, `segmentation_params` and the breath check of the FIX segments (`breath_check`; the default one is
    kept as `breath_check_default_dp`). Returns the new json dict."""
    import breath_check as BC
    base = os.path.join(seg_dir, rec)
    js = json.load(open(base + ".json", encoding="utf-8"))
    if js.get("segmentation") == NAME:
        log(f"[segfix] {rec}: already the FIX segmentation")
        return js
    with np.load(base + ".npz", allow_pickle=True) as zz:
        z = {k: zz[k] for k in zz.files}
    segs = fix_segments(js, z)
    keep = os.path.join(seg_dir, DEFAULT_DP_DIR); os.makedirs(keep, exist_ok=True)
    for ext in (".json", ".npz"):
        shutil.copyfile(base + ext, os.path.join(keep, rec + ext))
    z["segments"] = segs
    np.savez_compressed(base + ".npz", **z)
    prev = js.pop("breath_check", None)
    js["segmentation"] = NAME
    js["segmentation_params"] = PARAMS
    if prev is not None:
        js["breath_check_default_dp"] = prev
    json.dump(js, open(base + ".json", "w"), indent=1, default=float)
    n0 = sum(len(s) for s in np.load(os.path.join(keep, rec + ".npz"), allow_pickle=True)["segments"])
    log(f"[segfix] {rec}: {len(segs)} episodes re-segmented with FIX ({n0} -> {sum(len(s) for s in segs)} breath/pause "
        f"segments); the default segmentation is kept in {DEFAULT_DP_DIR}/")
    try:
        chk = BC.rate_ratio(base)
    except Exception as e:                                    # advisory, as in run.py's check
        log(f"[segfix] {rec}: breath check skipped ({type(e).__name__}: {e})")
        return js
    rnd = lambda v, n=1: round(float(v), n) if np.isfinite(v) else None
    js["breath_check"] = dict(ratio=rnd(chk["ratio"], 3), spec_bpm=rnd(chk["spec_bpm"]), dp_bpm=rnd(chk["dp_bpm"]),
                              n_runs=chk["n_runs"], halved=BC.is_halved(chk),
                              resegmented=bool((prev or {}).get("resegmented")))
    json.dump(js, open(base + ".json", "w"), indent=1, default=float)
    msg = (f"[segfix] {rec}: spectral {chk['spec_bpm']:.0f}/min vs FIX segmenter {chk['dp_bpm']:.0f}/min over "
           f"{chk['n_runs']} clean runs -> ratio {chk['ratio']:.2f}")
    if BC.is_halved(chk):
        msg += (" -> WARNING: FIX HALVED this recording (breathing faster than its 360/min block-rate ceiling?). Use "
                "the default segmentation for it (SEGFIX.md)")
    log(msg)
    return js


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for base in argv:
        base = base[:-5] if base.endswith(".json") else base[:-4] if base.endswith(".npz") else base
        resegment(os.path.dirname(os.path.abspath(base)), os.path.basename(base), log=lambda *a: print(*a, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
