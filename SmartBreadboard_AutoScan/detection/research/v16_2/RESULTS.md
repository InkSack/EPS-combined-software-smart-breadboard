# V16.2 development and evaluation — 8 December 2026

## Test protocol and actual results

The supplied phone photograph is a **development case**, including hand-reviewed
body boxes and shadow/board negative proposals; it is not an independent
accuracy benchmark. The old application's screenshot has 15 visible numbered
regions. We did not rerun its ONNX inference here. The measured new registered
path, on the supplied 576 × 1024 image, returned exactly 7 body regions,
all overlapping one of 7 hand-reviewed boxes with IoU ≥ 0.30. There were 5
clear visual-family matches (2 LEDs, 2 electrolytic capacitors, 1 resistor)
and 2 unspecified dipped components (amber review). No exact capacitance,
resistance, polarity or part number is inferred from these labels.

| Image | Profile | Results | Status |
|---|---|---|---|
| User phone image | 63 columns | 7 bodies, 5 labelled, 2 review | Development |
| Blue board: board_03 | 17 columns | 5 resistors, 5 matching annotated bodies | Development added after initial failure |
| Empty board_04 | 30 columns | 0 regions | Development |
| Empty board_08 | 63 columns | 0 regions | Development |
| Empty board_16 | 30 inferred columns | 1 uncertain false region, no accepted label | Previous holdout |
| Crowded board_18 | ambiguous | automatic grid declined; legacy visual fallback not run in this test | Previous holdout |

See replay.json and *_result.jpg. Profile evidence on the supplied photo:
565/630 terminal aperture candidate matches, median residual 0.0514 pitch,
4 rail rows with 174/200 rail candidate matches. Residual measures model fit,
not ground-truth coordinate accuracy. Main overlay circles actual candidate
centroids; unobserved positions are not painted as observations. Automatic
numbering is provisional until checked against the printed board. The new scan
took 6.04 s on the development CPU (does not include capture, USB transfer or
GUI). The blue-board replay took 4.61 s. These timings are not guarantees on
Windows or 5 MP photos.

## Training and data audit

Three new bundled model artifacts are used at inference. No user training.

- component_context_v162.npz: 5,544 training views across 20 appearance families
  plus explicit background negatives; 3,492 original training entries before
  derivative augmentations. 28 newly curated, previously unused real component
  crops from MMEWaste, plus existing prior-version photo sources/crops,
  synthetic mounted views, prior real empty-board negatives, lighting/blur/angle
  augmentation. Source sessions may overlap; these numbers are not independent
  physical specimens. See component_training_manifest.csv, component_training.json,
  component_training_features.npz and new_photo_crops/manifest.json.
- scene_rank_v162.npz: 301 contextual proposals (76 positive body proposals),
  from four real development source groups and 31 usable simulated training
  scene groups. The phone photograph plus five photometric derivatives count
  as one source group. 48 new simulated scenes attempted; unused scenes yielded
  no qualifying labelled proposals. 12 reserved seeds supplied 21 usable test
  proposals, 10 positives; proposal gate retained 9/10. This is conditional
  on the given geometric fixture and proposal generation, not whole-image recall.
- pin_rank_v162.json: fitted on 30,775 endpoint feature rows, including 2,823
  newly extracted candidates from 24 new synthetic curved/cluttered/occluded
  lead scenes, with the previous ranker as a veto. Not real-world calibrated.

The held-out **crop** evaluation for the new appearance model has 251 real crop
views: 181 positives and 70 background. 177/181 positive crops passed the body
gate, 61/70 backgrounds were rejected; top-1 family matched 128/181, and among
104 accepted positive crop labels, 103 matched. These scores are conditional
on isolated/proposed crop input and a conservative score floor; they are not
whole-board accuracy. 521 total reserved crop views include synthetic views.
Previous data-library splits were retained; some physical specimens or
capture sessions across different libraries may overlap, so these figures
are preliminary. The contextual model separately includes the user's photo.

## Pin regression and limits

16 new procedural scenes with separate seeds from the training data:
12 visible-lead scenes and 4 fully hidden-lead scenes. The updated dual ranker
returned an exact complete set on 9/12 visible scenes; all five Strong proposals
were exact in this small test. None of four fully hidden scenes produced a
complete proposal. The prior ranker evaluated using the same updated tracer
also obtained 9/12, five strong exact, zero hidden sets. Thus the new ranker
does not demonstrate higher accuracy on this small test; the expanded search
and original-resolution refinement improve coverage of possible paths, not
guaranteed correctness. Bent/cluttered failures remain. See pin_synthetic_replay.json.

Phone replay from actual detected bodies: all five labelled packages produced
review candidates, including the overhanging LED; two unknown packages remained
unresolved. No strong insertion claim. The exact insertion coordinates were
not independently measured and the visual estimates must be reviewed. The
phone_pin_provisional.json and .jpg contain provisional research numbering;
the research runner sets a convention for evaluating the mapper, not a user
confirmation of the printed labels. At 11–12.5 pixels per pitch near the bodies,
a nominal 0.5-mm lead occupies ~2–2.5 source pixels. No algorithm can reconstruct
occluded or missing detail with guaranteed correctness.

## Primary research and photo sources

- Akyon et al., Slicing Aided Hyper Inference and Fine-Tuning for Small Object
  Detection, https://arxiv.org/abs/2202.06934 — motivates preserving native
  small-object detail; previous fallback already uses overlapping slices.
- ElectroCom61 dataset paper, https://pmc.ncbi.nlm.nih.gov/articles/PMC11847280/
  — diverse electronics package appearances and background/lighting variation;
  existing project dataset references and training code retained.
- Ma & Jiang, MMEWaste, https://doi.org/10.5281/zenodo.17239217 — new curated
  crops from previously acquired source files, CC BY 4.0; crop/source attribution
  in new_photo_crops/manifest.json. Crops are derivative sample images, not
  new independent specimens. No additional raw dataset download in this version.
- Shemet, Automated Identification of Errors in Breadboarded Circuits, MIT UAP,
  https://web.mit.edu/sqshemet/Public/uap/report.pdf — grid structure, foreground
  segmentation and occlusion/lighting problems specific to breadboards.
- OpenCV segmentation/morphology documentation,
  https://docs.opencv.org/4.x/d2/dbd/tutorial_distance_transform.html
  — structural segmentation and separating touching foreground regions.
- Real source photograph attributions in research/v11_photos/manifest.json and
  the prior package reference/data manifests. User-supplied phone image is
  included solely as the project's development replay, not a public dataset.

Training scripts are provided for reproducibility on a suitable environment
with scikit-learn installed. Runtime does not need scikit-learn or model training.
The old firmware and ONNX models are unchanged. Windows camera and legacy
neural inference were not tested on physical hardware here. 
