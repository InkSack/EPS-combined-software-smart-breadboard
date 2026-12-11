# EPS Smart Breadboard V16.1 — Adaptive pin tracing
8 December 2026 • Full standalone package

## What's changed, and what's preserved

V16.1 replaces the original spatial pin estimator with a local, multi-stage
image-analysis pipeline and a newly fitted statistical endpoint ranker.
Existing V16 component classification models, component library, USB camera
protocol, autofocus controls, mirroring correction, preview, detector
and grid registration are retained. No neural component detector was retrained
for this release. The new machine-learning model is a small logistic ranker
trained on procedurally generated pin/lead images with exact endpoint labels;
it is included as JSON and loaded automatically. It is not a deep neural model
and its scores are not calibrated real-world probabilities.

## Operating workflow

Follow V16_1_START_HERE.txt. Use the original, sharp snapshot (not a preview
screenshot). Confirm the board's printed numbering before mapping. A wrong
grid fit yields wrong hole addresses even if the lead trace is correct.

The component detector supplies body boxes. The mapper recovers tight body
boundaries when contrast allows; incorrect classification, a missed body,
or a box containing unrelated objects still requires correction. A package
override is available for axial two-lead, radial two-lead, radial three-lead
and DIP bodies. Unknown packages and independent loose/jumper wires are
not automatically mapped by the component lead algorithm.

For the offline grid-only demo, open START_GRID.bat, open the photo named in
demo/V16_1_demo_README.txt, choose the indicated profile, fit and confirm the
grid, then select Map component pins and add the body region. If automatic
registration is not successful, use the named anchors. The demonstration
files also contain the known rendering grid and exact lead placements so that
the mapper can be tested independently of registration.

## Processing and evidence

1. Rectify the breadboard plane using the fitted 2.54 mm lattice. Correct small
   local registration shifts. Estimate background texture and typical aperture
   appearance using nearby repeated rows and columns; no empty board required.
2. Refine component-body contours and determine package axis/caps. Restrict
   search to physically compatible nearby hole locations. Avoid other bodies.
3. Compute multi-scale ridge/valley responses and two-sided intensity profile
   differences. Correct responses for texture repeating with hole pitch, and
   suppress dark apertures as lead-line evidence. Retain both dark and specular
   bright lead possibilities. This is inspired by ridge/curvilinear detection,
   not an implementation of the exact Steger or Frangi papers.
4. Solve a dynamic-programming corridor search for multiple bends. Reward
   sustained centreline contrast, proximity to plausible endcaps/edges,
   coherent path direction and evidence close to the aperture; penalise
   continuation across a candidate hole, paths crossing other bodies, long
   gaps, and repeating board texture. The search is bounded, not unrestricted
   tracing of a wire anywhere on the board.
5. Compare candidate apertures with nearby registered apertures using local
   patch alignment and robust contrast/appearance features. An unusual hole
   is weak corroborating evidence, not proof of occupancy.
6. Combine an 18-feature learned score with physical features and geometry.
   For high-resolution captures, re-evaluate leading path candidates on the
   original image pixels, rather than relying only on the rectification.
   Rank multiple compatible pin sets and expose alternatives, partial evidence,
   and geometry-only candidates. DIP package hypotheses require repeated
   rows of supported pins; a geometrically estimated site isn't automatically
   treated as a visible insertion.
7. Consider colliding component proposals jointly using a bounded beam search.
   A physical socket is not silently assigned to multiple components.
   Any assignment changed by conflict resolution requires review.
8. Label strong proposals only when the trace support, endpoint features,
   margin, geometry and resolution satisfy conservative requirements. A rank
   score is not an accuracy percentage; rescoring an ambiguous image does not
   create information absent from it.

### Optional temporal evidence

Use Save full photo on the last board state. After inserting the part without
moving the board/camera, capture a new photo, map it, and Load earlier photo
in the pin workbench. Analyse all components again. A small-motion,
correlation-checked ECC registration and local aperture changes then contribute
to ranking. The earlier photo must have the same dimensions/orientation.
A substantially different frame is rejected; clear the earlier photo if needed.
No earlier image is mandatory and nothing is stored automatically for training.

### Camera and image quality

- Keep the working firmware and camera controls. Use OV5640 autofocus and
  wait for focus to settle before the full-resolution capture.
- Set the board on a non-reflective surface, light it diffusely from opposing
  sides, and mount the camera near perpendicular to the board. Minimise shadows,
  metal reflections, motion, and lens distortion; use the existing lens
  calibration if available.
- Local source resolution is displayed. A 0.5 mm lead at 2.54 mm hole pitch
  spans only about 0.197 times the pixels per pitch; at 15 px/pitch that is
  about 3 pixels. Aim for 30–40+ actual pixels per pitch (6–8 px per 0.5 mm lead).
  Digital enlargement does not improve acquired resolution. Use the original
  high-resolution picture or inspect a smaller board section.
- A raised body creates perspective/parallax. The pin can go into an adjacent
  row even when the body's projection appears perfectly aligned. The mapper
  guards against some such ambiguous hypotheses. If a pin is hidden, use
  the earlier snapshot, a second close view for manual inspection, or electrical
  continuity measurement on a suitably unpowered circuit. V16.1 does not
  automatically fuse opposite camera angles, prove electrical contact, assign
  polarity, or generate a verified circuit schematic.

## Research and reproducibility

See research/v16_1/RESULTS.md for measured comparisons and source links.
The included generator produces varied lead curves, perspectives, position
errors, shadows, wire distractors, obscuration, low contrast, misleading
adjacent apertures and multiple package families. The training feature array,
exact labels/weights, seed manifest, trainer and model JSON are included.
The V16 reference mapper is retained only for reproducible comparisons.

The desktop application does not train on your photos automatically for pin
mapping. The existing detector's tag-memory feature remains separate. The
ranker loads locally with NumPy; sklearn is only needed to reproduce training.
Evaluation of the pin mapper does not require the ONNX inference engine.
The camera and detector integration were preserved; no physical hardware
test or fresh neural inference was performed for this release.
