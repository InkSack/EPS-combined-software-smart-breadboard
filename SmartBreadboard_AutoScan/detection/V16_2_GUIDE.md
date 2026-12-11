# V16.2 — Scene-aware recognition and shared breadboard geometry

## Why the previous output was cluttered

The supplied 576 × 1024 phone image has seven visible package bodies. Its board
is a 63-column full-length board. In V16.1 the generic overlay and numbered
registration were independent; a 30-column template could alias alternate
columns on the long strip. Further, a model trained on isolated components did
not reliably reject shadows, rails, text and pieces of reflective packages.

## What is genuinely new

- A full-grid profile fit is required before scene-aware inference. The
  independent aperture match denominator includes all observed candidate
  centres, not just the desired template. The selected grid is shared by
  detector and mapping windows. Auto profile suggestion compares 17, 30 and
  63-column layouts; custom boards may need named anchors.
- The rectified board plane is sampled at a consistent scale. Neighbouring
  columns at the same grid phase provide a robust substrate colour/light
  model; actual observed aperture disks are removed from the proposal mask,
  not the predicted holes. The colour/contrast and morphology stages propose
  both light-on-dark and dark-on-light packages. Adjacent reflective fragments
  can be considered jointly; ranked non-overlap selection removes duplicates.
- Two offline ExtraTrees appearance heads were fitted on real crops,
  augmented real crops, simulated mounted components, and board structure.
  A separate contextual proposal gate and class head were fitted on actual
  hard negatives plus simulated mounted scenes. Both rectified and original
  crops contribute. This is supervised machine learning, not a newly trained
  YOLO network. The legacy model assets are retained as the unregistered
  fallback and for single-part mode. The new registered path does not need
  to execute ONNX inference.
- Score floor is a visual/model vote threshold, **not calibrated probability**.
  Unspecified dipped bodies and weak alternatives remain for review. More
  processing cannot make hidden or optically unresolved information visible.
- Pin mapping uses the same original source coordinates, original-pixel
  refinement, a wider dynamic-programming corridor, longer candidate paths,
  overhanging package support, and an additional refitted endpoint ranker.
  The old ranker is a conservative cross-check. The extra-long paths are
  review-only. Pin assignment retains package constraints and collision
  checks. No jumper-wire tracking or electrical continuity proof is claimed.
- Prior firmware is unchanged. Recognition is PC-side, camera capture and
  live preview run on the XIAO / host as before. The legacy deep scan option
  applies only to the fallback. The main registered scan is bounded.

## Working with uncertainty

Grid observations and extrapolated sites are separate. Confirm numbering against
the printed board before exporting labelled coordinates. If a component has no
accepted family, select its known package before pin analysis; do not assign
pins from the shape alone. If an insertion is covered, take a second view or
an earlier snapshot from the same fixed camera and use the earlier-photo tool.
An earlier photo is optional and not a prerequisite for component detection.
For actual circuit validation use electrical measurements.

## Camera

No changes to firmware are required if V16.1 already runs. Use the XIAO
OV5640 with 5 MP JPEG snapshots, continuous AF, and preferably a bright diffuse
light source. Avoid hard cast shadows, motion blur and wide framing. A nominal
0.5 mm lead has diameter ~2.36 pixels at 12 pixels per 2.54 mm pitch; enlarging
an image creates no detail. For more reliable insertion estimation, aim for
at least 25–30 acquired pixels/pitch across the actual working section (a
practical engineering target, not a guaranteed accuracy threshold).
For a full 63-column board fill the long frame dimension with the board.

See [research/v16_2/RESULTS.md](research/v16_2/RESULTS.md) for reproducible
results and source provenance. The architecture remains experimental, not a
production-grade inspection or schematic extraction system.
