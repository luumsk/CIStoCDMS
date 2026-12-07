"""Make the MRI image of the README teaser: a real periventricular lesion missed by segmentation.

MSLesSeg test scan P2_T4 has three periventricular lesions (reference lesions 7, 8 and 16 of the
6-connected labelling, within 3 mm of the lateral ventricles). All twenty segmentation models of
the small-lesion study (four losses x five folds) miss lesion 8 and find the other two, so the
periventricular indicator stays correct
(SmallLesionMRI/results/periventricular/pv_lesions.csv, d_mm = 3).

Writes, next to this script:
  mri_case.png  FLAIR slice through the missed lesion, cropped to the brain
  mri_pv.tex    position and radius of the missed lesion in the crop, as TikZ macros

Usage: python make_mri_slice.py <nnUNet_raw/Dataset333_MSLesSeg> <DiceCE fold_0 prediction dir>
"""
import os
import sys

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

CASE, LESION, PAD = "P2_T4", 8, 3  # case, missed reference lesion, margin around the brain (mm)
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    raw, pred_dir = sys.argv[1], sys.argv[2]
    flair = nib.load(f"{raw}/imagesTs/{CASE}_0003.nii.gz").get_fdata()
    gt = nib.load(f"{raw}/labelsTs/{CASE}.nii.gz").get_fdata() > 0.5
    pred = nib.load(f"{pred_dir}/{CASE}.nii.gz").get_fdata() > 0
    lab, _ = ndi.label(gt, structure=ndi.generate_binary_structure(3, 1))
    les = lab == LESION
    assert not (pred & les).any(), "lesion is detected in this prediction"
    xs, ys, zs = np.nonzero(les)
    z = int(np.round(zs.mean()))

    s = flair[:, :, z]
    brain = s > 0
    lo, hi = np.percentile(s[brain], [1, 99.7])
    g = np.clip((s - lo) / (hi - lo), 0, 1)
    # crop to the brain, anterior up
    g, m = np.rot90(g), np.rot90(les[:, :, z])
    rows, cols = np.nonzero(np.rot90(brain))
    r0, r1, c0, c1 = rows.min() - PAD, rows.max() + PAD + 1, cols.min() - PAD, cols.max() + PAD + 1
    g, m = g[r0:r1, c0:c1], m[r0:r1, c0:c1]
    h, w = g.shape

    im = Image.fromarray((np.stack([g] * 3, -1) * 255).astype(np.uint8))
    im.resize((w * 8, h * 8), Image.LANCZOS).save(os.path.join(HERE, "mri_case.png"))

    rr, cc2 = np.nonzero(m)
    rad = max(rr.max() - rr.min(), cc2.max() - cc2.min()) / 2 + 4
    lines = [f"% {CASE} FLAIR slice {z}, crop {w}x{h} mm; missed reference lesion {LESION} ({les.sum()} voxels)",
             f"\\def\\mriAspect{{{h / w:.4f}}}",
             f"\\def\\pvMiss{{{cc2.mean() / w:.4f}/{1 - rr.mean() / h:.4f}/{rad / w:.4f}}}"]
    with open(os.path.join(HERE, "mri_pv.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
