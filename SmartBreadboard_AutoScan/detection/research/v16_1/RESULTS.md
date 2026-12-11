# V16.1 pin-tracing development and evaluation

## Learning dataset
The fitted JSON ranker was trained on 320 procedurally generated scenes
(seeds 14000–14319); 27,952 potential lead-to-hole paths, including 1,065
positive examples of visible true insertions. 18 numeric features. Hidden
endpoints are deliberately labelled non-visible, and plausible neighbours
and distractors are weighted more heavily than distant negatives.
Classes include axial resistors/diodes/fuses, radial LED/capacitor-like
packages, three-lead bodies and horizontal DIP packages. The synthetic
renderings vary placement, bend shape, hole shape, contrast, colour, scale,
rotation, projective distortion, spurious wires, missing leads and occlusions.
This is supervised synthetic endpoint learning, not a trained segmentation
network or a 27,952-image real-photo dataset.

The older V16 mapper is preserved verbatim in pin_mapping_v16_reference.py.
These comparisons hold the component boxes and numbered lattice constant;
they isolate the endpoint mapper rather than measuring complete recognition,
grid fitting, autofocus, or physical electrical accuracy. An exact set
means all proposed hole IDs match the rendered true set, irrespective of
order. A strong-but-incorrect set is a particularly important failure metric.
An unresolved or partial result is not marked correct simply for abstaining.
The generated held-out scenes use independent seeds, but remain in the same
family as the learning generator. Legacy comparisons include previously seen
development seeds and are regression checks. Approximate manual labels on
two existing real photographs were used during refinement, so these photos
are exploratory development examples, not an independent validation set.
No real images were used to fit the statistical model weights.

## Final measured results

| Dataset | V16 exact component hole sets | V16.1 exact sets | V16 strong correct / wrong | V16.1 strong correct / wrong |
|---|---:|---:|---:|---:|
| Difficult independent-seed synthetic (96) | 12/96 | 53/96 | 5/0 | 18/1 |
| Original synthetic regression (64) | 44/64 | 46/64 | 25/0 | 16/0 |
| Exploratory real-photo component boxes (17) | 2/17 | 9/17 | 2/1 | 1/0 |

The real-photo comparison uses approximate manually read tips: 16 of the 17
components had every annotated tip within half a fitted pitch of a site.
Among those 16 usable landmarks, V16 matched 2 and V16.1 matched 9 exact
component sets. The comparison is not an independent real-world accuracy
measurement: the photos were inspected during development and both algorithms
were given body boxes. It does not measure the quality of the component
detector or live OV5640 stream.

On the 96 held-out generated scenes (seeds 24000–24095), the old mapper
matched 61 of 482 true hole instances and proposed 112 hole instances;
the new mapper matched 286 of 482 and proposed 311. Exact results by
family: axial 4/24 -> 11/24, radial 5/24 -> 13/24, three-pin 2/24 -> 15/24,
DIP 1/24 -> 14/24. All 12 completely hidden scenes lacked a correct complete
proposal, as expected from the absence of sufficient visual information.
The single incorrect strong result was a radial LED with a registration
error (seed 24081): two true holes D13/D14, proposal C15/D14. It remains
documented in heldout_comparison.json rather than being discarded.
On the original regression the new mapper made fewer strong calls but
slightly improved exact-set accuracy; not every metric improved (correct
pin instances 238 -> 237 out of 286).

Runtime in the shared development environment, median per generated body
including mapper construction: old 0.23 s, new 0.87 s on the 96 difficult
scenes. These numbers are not a Windows performance guarantee; many bodies,
large images and different hardware can require longer.

Optional earlier-frame regression (16 distinct rendered sequences, seeds
27000–27015): single-shot exact 13/16; paired exact 13/16, with one earlier
frame rejected by alignment checks. Among the 15 accepted pairs one
previously incorrect mapping was corrected, with no originally correct
mapping becoming wrong. This is a limited synthetic check, not proof
that a previous capture will always improve real results. See
earlier_regression.json and check_earlier.py.

**81 automated tests passed**, including the inherited regression suite,
learned model loading, basic package placement, high-resolution source
refinement, hidden-lead guard, previous-frame alignment/rejection, collision
handling and JSON output. Prior neural model assets and camera firmware
are byte-for-byte identical (see unchanged_v16_assets.sha256).
No actual device stream or neural inference was executed in this environment;
model integration and full Windows GUI operation require an on-device test.

The recorded demo is a selected successful generated bent-lead layout,
not an additional test sample. Earlier development JSON results and first
ranker artifacts in this directory document iterations only; the runtime
uses models/pin_rank_v16_1.json, not those earlier research models.

## Reproducibility
From the package root, with numpy/Pillow/OpenCV/scipy/scikit-learn available:
```
python research/v16_1/train_pin_rank.py --count 320 --seed 14000
python research/v16_1/evaluate_pins.py --count 96 --seed 24000 --out heldout.json
python research/v16_1/evaluate_pins.py --legacy --count 64 --seed 6400 --out legacy.json
python research/v16_1/evaluate_pins.py --photos --out photo_comparison.json
python -m unittest discover -s tests -p "test*.py"
```
The training file contains all feature vectors, labels and sample weights.
The JSON manifest records the scene-by-scene counts. Scores are heuristic
rankings and uncalibrated statistical scores, not real-world probabilities.

## Research basis and limitations
- C. Steger, *An Unbiased Detector of Curvilinear Structures*, IEEE TPAMI
  (1998), DOI https://doi.org/10.1109/34.659930.
  Thin metal leads need centreline evidence rather than the boundary of
  a thresholded blob.
- A. F. Frangi et al., *Multiscale vessel enhancement filtering* (1998),
  DOI https://doi.org/10.1007/BFb0056195. Hessian eigenstructure can highlight
  elongated intensity ridges at multiple scales. Inspiration, not a verbatim
  implementation or validation on breadboards.
- E. N. Mortensen and W. A. Barrett, *Intelligent scissors for image composition*
  (1995), DOI https://doi.org/10.1145/218380.218442. Image-cost path optimisation
  is more suitable than drawing straight lines between nearby detections.
- OpenCV, image-processing ridge detection and geometric transforms:
  https://docs.opencv.org/4.x/d4/d36/classcv_1_1ximgproc_1_1RidgeDetectionFilter.html
  and https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html.
  Projective correction helps locate registered sites; it does not eliminate
  3D parallax of parts above the board.
- OpenCV ECC registration: https://docs.opencv.org/4.x/dc/d6b/group__video__track.html.
  Optional earlier-frame comparison uses small-motion registration guards.
- Vishay axial resistor and Kingbright through-hole LED mechanical drawings
  illustrate sub-millimetre leads and nominal pitch. A nominal 0.5 mm lead
  is approximately one fifth of a 2.54 mm hole pitch; lead dimensions vary
  by part. Geometry is a soft prior and must not replace observed evidence.
- Texas Instruments package drawings identify repeated DIP pin rows and pitch:
  https://www.ti.com/packaging/docs/searchtipackages.tsp.
- CircuitSense explores physical hole occupancy sensing, a different sensing
  modality: camera appearance cannot establish electrical continuity or
  reveal all leads hidden by opaque bodies. A verified circuit requires
  additional observations or electrical measurement.

Real-photo and annotation source details are in the existing photo manifests
and real_endpoint_annotations.json. Existing model files and licenses are
retained; the endpoint ranker is newly generated within this project.
