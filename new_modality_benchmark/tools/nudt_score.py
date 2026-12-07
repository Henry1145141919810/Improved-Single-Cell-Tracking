"""NUDT-MIRSDT scorer: line-by-line numpy port of DTUM ShootingRules.forward + writeNUDTMIRSDT_ROC pooling.

GT = masks_centroid (TestSetLoader default fullSupervision=False). Output maps are binary PNGs (non-zero = detection),
one per frame, at <pred_dir>/Sequence<N>/<00001..00100>.png, same shape as the image. A missing file = empty output.
Pixel count per frame = m * n (actual frame size), as in train.py validation.

License: the scoring rule follows DTUM's ShootingRules.py
(github.com/TinaLRJ/Multi-frame-infrared-small-target-detection-DTUM), which has no upstream license, so this file is
not covered by the repository's MIT grant.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import measure

LOW_SNR3 = [47, 56, 59, 76, 92, 101, 105, 119]
HIGH_SNR3 = [85, 86, 87, 88, 89, 90, 91, 93, 94, 95, 96, 97]
TEST_ALL = LOW_SNR3 + HIGH_SNR3


def shooting_rules(output_one, target_one, detect_th=0.5):
    output_one = output_one.astype(np.float64).copy()
    output_one[np.where(output_one < detect_th)] = 0
    output_one[np.where(output_one >= detect_th)] = 1
    labelimage = measure.label(target_one, connectivity=2)
    props = measure.regionprops(labelimage, intensity_image=target_one, cache=True)
    tgt_num = len(props)
    true_num = 0
    loc1, loc2 = 1, 4
    box2_map = np.ones(output_one.shape)
    for i_tgt in range(len(props)):
        true_flag = 0
        for i_pixel in props[i_tgt].coords:
            box2_map[i_pixel[0] - loc2:i_pixel[0] + loc2 + 1, i_pixel[1] - loc2:i_pixel[1] + loc2 + 1] = 0
            tgt_area = output_one[i_pixel[0] - loc1:i_pixel[0] + loc1 + 1, i_pixel[1] - loc1:i_pixel[1] + loc1 + 1]
            if tgt_area.sum() >= 1:
                true_flag = 1
        if true_flag == 1:
            true_num += 1
    false_num = int(np.count_nonzero(output_one * box2_map))
    return false_num, true_num, tgt_num


def load_gt(data_root, seq, i):
    p = Path(data_root) / f"Sequence{seq}" / "masks_centroid" / f"{i:05d}.png"
    return np.array(Image.open(p), dtype=np.float32) / 255.0


def load_pred(pred_dir, seq, i, shape):
    p = Path(pred_dir) / f"Sequence{seq}" / f"{i:05d}.png"
    if not p.exists():
        return np.zeros(shape, np.float32)
    a = np.array(Image.open(p))
    if a.ndim == 3:
        a = a[..., 0]
    if a.shape != shape:
        raise ValueError(f"shape mismatch {p}: {a.shape} vs {shape}")
    return (a > 0).astype(np.float32)


def score_sequences(data_root, pred_dir, seqs, frames=100):
    per = {}
    for s in seqs:
        f_ = t_ = g_ = px = 0
        for i in range(1, frames + 1):
            gt = load_gt(data_root, s, i)
            pr = load_pred(pred_dir, s, i, gt.shape) if pred_dir is not None else np.zeros(gt.shape, np.float32)
            a, b, c = shooting_rules(pr, gt, 0.5)
            f_ += a; t_ += b; g_ += c; px += gt.shape[0] * gt.shape[1]
        per[s] = dict(false_px=f_, true=t_, targets=g_, pixels=px)
    return per


def pool(per, seqs):
    f_ = sum(per[s]["false_px"] for s in seqs)
    t_ = sum(per[s]["true"] for s in seqs)
    g_ = sum(per[s]["targets"] for s in seqs)
    px = sum(per[s]["pixels"] for s in seqs)
    return dict(Pd_x1e2=100.0 * t_ / g_ if g_ else float("nan"), Fa_x1e5=1e5 * f_ / px, true=t_, targets=g_,
                false_px=f_, pixels=px, n_seq=len(seqs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred", default=None)
    ap.add_argument("--seqs", default="test", help="'test' or comma-separated sequence numbers")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seqs = TEST_ALL if a.seqs == "test" else [int(x) for x in a.seqs.split(",")]
    per = score_sequences(a.data, a.pred, seqs)
    res = {"per_sequence": per, "all": pool(per, seqs)}
    if a.seqs == "test":
        res["snr_le3"] = pool(per, LOW_SNR3)
        res["snr_gt3"] = pool(per, HIGH_SNR3)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_sequence"}, indent=1))


if __name__ == "__main__":
    main()
