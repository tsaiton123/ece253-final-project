# ACDC night data for ECE 253

Official source: https://acdc.vision.ee.ethz.ch/download

Project location: `data/external/acdc/`.

## Selected presentation example

The user selected `GOPR0351_frame_000233_rgb_anon.png` from `night/train`.
The original image is located at
`rgb_anon/night/train/GOPR0351/GOPR0351_frame_000233_rgb_anon.png`.
Matching GT paths and source-file SHA-256 hashes are recorded in
`demo_selection.json`. The `GOPR0351` sequence directory is preserved.

This directory contains the requested `gt_trainval.zip` and its matching
anonymized RGB package, `rgb_anon_trainvaltest.zip`. The complete ZIP files retain
all official conditions and splits. The working directories extract only the
original **night/train (400 images)** and **night/val (106 images)** data.

## Files

- `archives/`: original download packages. A `.part` suffix means incomplete.
- `downloads.json`: successful download receipts, sizes, official MD5 results,
  and locally calculated SHA-256 checksums. Written when both packages pass.
- `gt_trainval.zip.receipt.json` and `rgb_anon_trainvaltest.zip.receipt.json`:
  individual verified-package receipts.
- `rgb_anon/night/{train,val}/`: extracted original RGB images.
- `gt/night/{train,val}/`: semantic labels and invalid-region masks.
- `night_trainval_manifest.json`: image-to-GT pairs. The `status` field must be
  `ready` before downstream processing; `awaiting_rgb` means RGB is incomplete.
- `official/`: unchanged README and license files from the downloaded archives.

## Interpretation

`*_gt_labelTrainIds.png` stores semantic class IDs, not RGB colors or instances.
`*_gt_labelIds.png` uses Cityscapes label IDs. `*_gt_labelColor.png` is for viewing.
`*_gt_invIds.png` marks uncertain visual regions; it is distinct from unlabeled
semantic pixels and should not automatically be used as an evaluation-ignore mask.

GT is semantic segmentation ground truth, not a corrected-exposure target image.
Keep the ACDC train and validation splits separate. Quantitative results on this
dataset require an explicit semantic evaluation policy and cannot directly reuse
the project's instance-mask AP evaluator. No model inference or exposure correction
has been performed as part of downloading these files.

Use is subject to the official ACDC license. Cite the dataset in presentations:
https://acdc.vision.ee.ethz.ch/citation
