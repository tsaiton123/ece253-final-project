# Exposure-slot + SAM 3 two-image demo

Executed [notebook 08](../../notebooks/08_exposure_slot_demo.ipynb) with the official frozen **MSEC 2-level** checkpoint on macOS / Apple MPS / float32. Run ID: `20261123T042119_636109Z` (2026-11-22 Pacific time).

The four branches are **Original / A: gamma + highlights / B: local base/detail / Exposure-slot**. A/B reuse gamma 0.85, highlight strength 1 and knee 0.75; B uses guided radius 16 and regularization 0.001. Nothing was selected by downstream accuracy or tuned to these two results.

## Results

| Input | Native resolution | Exposure-slot enhancement time |
|---|---|---:|
| Self-collected `video03_candidates__000025.png` | 720 × 1280 | 0.209 s |
| ACDC night/train `GOPR0351_frame_000233_rgb_anon.png` | 1920 × 1080 | 0.600 s |

Times are single synchronized observations, including tensor transfer/output processing and excluding checkpoint loading, image I/O and plotting. Model loading took 1.242 s. CPU A/B and GPU Exposure-slot timings are not a controlled speed benchmark; warmup and backend caching affect these numbers.

- [Self-collected comparison PNG](figures/self_collected_comparison.png)
- [ACDC comparison PNG](figures/acdc_comparison.png)
- [Tabular diagnostics](summary.csv)
- [Full provenance and checks](summary.json)

The notebook embeds JPEG previews. Full native branch PNGs and float32 Exposure-slot arrays are local under `outputs/yun_tong/exposure_slot/20261123T042119_636109Z/images/`; they are not replaced by the scaled display grids. All eight PNG hashes are recorded in `summary.json`.

Visual inspection of this saved run shows changed brightness/contrast in the self-collected scene and a visible reduction of the warm yellow cast in the ACDC example. These are qualitative observations, not evidence of better segmentation or recovered saturated detail. There is no clean paired RGB target, so no PSNR/SSIM is reported. The historical SAM stage records predicted masks and GT; the separate semantic stage below computes IoU/mIoU from those masks. Mean encoded luma in the enhancement CSV describes brightness only.

## Reproduce

From the repository root, activate the existing project inference environment:

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -r requirements-exposure-slot.txt
python scripts/setup_exposure_slot.py
jupyter lab yun_tong/notebooks/08_exposure_slot_demo.ipynb
```

Use the **Python (SAM 3 demos)** kernel. `RUN_INFERENCE=True` executes a fresh enhancement run; `RUN_SAM3=True` executes all 32 prompt calls on those exact PNGs. Both default to `False`, reusing saved results after hash checks. `RUN_METRICS=True` (default) derives semantic targets and scores saved masks on CPU. Set all three switches to `False` to view the complete notebook without model weights, raw masks or GT files. Fresh SAM inference needs the local native PNGs and GT, plus the same verified SAM checkpoint used in notebook 06 (`SAM3_MODEL_DIR`, repo `models/sam3`, or the existing neighboring `sam3-baseline/models/sam3`). `DEVICE="auto"` chooses MPS, CUDA or CPU in that order. An explicitly requested unavailable device fails. Exposure-slot preserves the native grid without resizing or tiling; SAM retains its standard processor resizing. No random-weight substitute or CPU fallback follows a device error.

The input paths and SHA-256 hashes are pinned in [the demo config](../../configs/exposure_slot_demo.json). The self-collected image comes from the released 57-image package, with a fallback to the original local annotation-package image. It is the retained 25-second frame, not the earlier 27-second pilot image. The ACDC example is the previous midterm image, not the full ACDC dataset or a held-out evaluation sample.

The setup script verifies these official assets:

- [Source repository](https://github.com/kdhRick2222/Exposure-slot), revision `a9e711e1592110a6adef8ef02bdfbacac8ce3e82`; source files are stored unmodified under ignored `data/external/exposure_slot/source/`.
- `models/exposure_slot/MSEC_level2.pth`, SHA-256 `d4d675353301072b274247a53524c6c9df1612724ed475a1b96fab62940f6072`; downloaded through the authors' checkpoint link. The official ZIP can also be supplied via `--checkpoint-archive`.
- Added dependencies: `einops==0.8.1`, `scipy==1.15.3`. Existing PyTorch/NumPy versions were retained and are recorded in the summary.

## Validation and next step

The checkpoint loaded strictly: **2,014,119 parameters, zero trainable**. The real-checkpoint 33 × 49 synthetic test exercised padding/cropping, with CPU/MPS maximum absolute difference **3.58e-7** and repeated-call difference **0**. Both real inputs and all outputs retained their native dimensions; input hashes stayed unchanged. The enhancement stage completed all seven original code cells without errors; the appended SAM stage has its own prediction and figure verification.

NumPy 2.2.6 emitted `matmul` RuntimeWarnings in the existing classical luma calculation. They are retained in the JSON, with validation warnings separated from branch warnings. On both full images, an independent scalar-channel calculation matched the luma result exactly; all saved outputs were finite and bounded. Exposure-slot emitted none of these warnings. Values outside `[0,1]` from its raw neural prediction were clamped according to the recorded output policy; the raw ranges and clipped fractions are in each row's diagnostics.

Ten adapter/classical tests passed, covering native-grid RGB handling, padding, input immutability, invalid inputs, changed/missing checkpoint rejection, PNG encoding and the existing A/B reference checks. The model/backend check is separate from these unit tests and uses the downloaded real weights.

Next: extend the now-tested Exposure-slot + SAM pipeline to the shared benchmark, reuse identical inputs/prompts/thresholds/scoring rules, and measure per-class semantic IoU and pooled mIoU on both ACDC and self-collected data, following the 2026-11-23 decision in [the evaluation plan](../../../evaluation/semantic_evaluation_plan.json). All 57 self-collected semantic targets have been derived; independent annotation review remains pending. Add shared `tree` prompt/evaluator support before reporting a five-class average. Keep this demo separate from held-out performance claims.

## Added SAM 3 stage

[Notebook 08](../../notebooks/08_exposure_slot_demo.ipynb) now follows notebook 06 and mutual/01: **2 images × 4 branches × 4 prompts = 32 fresh SAM 3 calls**, with candidate threshold 0.01, displayed-score threshold 0.50, binary-mask threshold 0.50, FP32, eager attention and no extra NMS. No Original prediction cache is substituted. SAM uses its standard processor resizing and returns masks on each input's native grid.

- [Self-collected GT + SAM comparison](sam3/figures/self_collected__all_classes.png)
- [ACDC GT + SAM comparison](sam3/figures/acdc__all_classes.png)
- [Per-prompt counts and timings](sam3/counts.csv)
- [SAM provenance and verification](sam3/summary.json)

The five comparison panels are **GT / Original + SAM / A + SAM / B + SAM / Exposure-slot + SAM**. The same colors represent the same classes. Eight additional per-prompt PNG/JPEG grids include boxes, panel-local IDs and confidence values. The notebook displays self-collected traffic lights and ACDC buildings as fixed inspection examples; `display_prompt(frame_id, prompt)` displays the others. Overlap is flattened only for visualization; NPZ instance masks remain separate.

GT for the self-collected image comes from the current 57-image release: 0 car, 3 building, 6 traffic-light and 4 sign polygons. The 3 tree polygons are intentionally omitted to keep the previous four-class baseline fixed. ACDC GT uses verified semantic `labelTrainIds`/`labelIds` mappings, with traffic-sign GT versus the broader prompt `sign`. GT is never passed to SAM.

Mask counts and confidence values are not accuracy scores. The semantic stage below merges same-class masks and explicitly resolves or ignores ambiguous cross-class GT overlaps before scoring; original annotations remain unchanged. The original qualitative figures retain their historical no-metrics captions. Use the new semantic figures for scores. Instance AP is optional secondary analysis.

The completed SAM run is `20261123T043253_788059Z` on MPS. All **13 code cells in that notebook version** completed without errors, **32 raw prediction files** passed native-grid/hash/category checks, and **11 SAM/GT/adapter regression tests** passed. The 32 measured prompt times sum to **123.98 s** (excluding file I/O/rendering); model loading took **24.20 s**.

### Observations from the recorded run

- **Self-collected car:** Original/A/B display 0 masks; Exposure-slot displays 1 at confidence **0.581**. Visual inspection places this mask on the dashboard/interior, which is not annotated as a car in this image. Treat it as an apparent false detection relative to the supplied GT, not an improvement from enhancement. Inspect `display_prompt("self_collected", "car")` for its mask and box.
- **Self-collected traffic light:** displayed counts are **2 / 2 / 2 / 3**, while GT has 6 polygons. Overlapping/fragmented detections prevent interpreting the count change as recall without mask matching.
- **ACDC car:** displayed counts are **4 / 5 / 5 / 6**. These counts alone cannot distinguish newly detected cars from extra fragments or false detections.
- **ACDC building:** all four branches display 2 masks, yet Exposure-slot changes their spatial coverage and fragmentation. Equal mask counts do not mean equal segmentation quality.

These observations motivate quantitative scoring on a fixed dataset; they are not an AP or mIoU conclusion.

## Semantic IoU from saved predictions

Executed on CPU on 2026-11-23; run `20261123T184012_985787Z`. The existing 32 raw SAM files were reused, with **zero new enhancement or SAM calls**. All **18 code cells** in the extended notebook completed without errors. Scores describe one self-collected development image and one ACDC training image separately.

| Image | Original mIoU | A mIoU | B mIoU | Exposure-slot mIoU |
|---|---:|---:|---:|---:|
| Self-collected | 50.22% (3) | 50.24% (3) | 50.47% (3) | 38.08% (4) |
| ACDC night/train | 63.24% (3) | 62.99% (3) | 63.17% (3) | 64.02% (3) |

Parentheses show the number of classes with nonzero union included in that mean. Zero union is N/A; an absent GT class with predicted pixels has IoU 0 and is included. In the self-collected image, car is absent: Original/A/B predict none, while Exposure-slot predicts **294,554 car pixels**, all false positives against the supplied annotations. Its mean therefore includes car as a fourth class. The lower total does not mean every other class deteriorated: its building/light/sign IoUs are **83.63 / 19.27 / 49.42%**, compared with **83.52 / 18.04 / 49.10%** for Original. Do not hide the different mean denominators when presenting these single-image scores.

In ACDC, traffic light has zero union in every branch. Exposure-slot raises car IoU from **87.24 to 88.26%** and sign from **32.69 to 45.94%**, while building drops from **69.79 to 57.84%**. Its net mIoU change is **+0.77 percentage points**. This example does not establish a dataset-level improvement.

- [Per-branch score table](semantic/summary.csv) and [per-class IoU / TP / FP / FN](semantic/per_class.csv)
- [Self-collected scored comparison](semantic/figures/self_collected_semantic_comparison.png)
- [ACDC scored comparison](semantic/figures/acdc_semantic_comparison.png)
- [Scoring provenance and confusion matrices](semantic/summary.json)
- [57-image GT conversion audit](semantic/gt_conversion.json) and [compact overlap audit](semantic/gt_conversion.csv)

**GT conversion:** same-class polygons are unioned on the native grid. A unique foreground category (car, traffic light or sign) takes precedence over building/tree. Multiple foreground categories, or building/tree overlap without foreground, become ignore 255. This rule is independent of model predictions and annotation order. The selected self-collected image has 8,188 raw cross-class overlap pixels: 2,256 are resolved to foreground and **5,932 (0.644% of the image)** are ignored. All 57 images have five-class derived maps; 262,212 of 52,531,200 total pixels are ignored. Original COCO and review files are unchanged. Review remains pending, so self-collected scores are **provisional against the supplied polygon coverage**, including visible-region light polygons; no human approval or full-housing quality claim is implied.

For this four-class demo, tree participates in GT conflict resolution, then unambiguous tree pixels become valid other/background. No tree inference or IoU is claimed. In ACDC only labelTrainIds 255 is ignored; other semantic classes remain valid other pixels, and vegetation is not relabeled as tree. The broad `sign` prompt differs from ACDC traffic-sign GT.

**Prediction and aggregation:** use score >= 0.50 and the saved binary-mask threshold 0.50. Same-class regions are unioned; cross-class conflicts use the highest covering instance confidence, with later equal scores winning in fixed prediction order. Other/background stays in the confusion matrix but outside the target-class mean. Future dataset scores must pool confusion counts within each dataset/split before averaging class IoUs, rather than averaging these single-image mIoUs. Road and helicopter groups remain separate.

The scorer verified hashes for all 32 raw prediction files and unchanged source/config/GT files. All 8 merged maps and scores exactly matched the existing ACDC implementation; TP/FP/FN also passed independent Boolean checks. Eighteen semantic/ACDC/historical-metric tests passed. The two scored targets, eight prediction label maps and comparison images are retained under `semantic/`. All 57 five-class GT label PNGs are local under `outputs/yun_tong/exposure_slot_semantic/20261123T184012_985787Z/targets/self_collected57/` (0 = other, 1–5 = project classes, 255 = ignore).

To recompute scores from the existing local masks without loading either model:

```bash
python -m yun_tong.slot_semantic_demo
```
