# EPS Smart Breadboard V16 — Component-to-hole mapping
**8 December 2026 | Standalone extension of V15**

## Scope
V16 connects the existing component detection regions to V15's projective
numbered grid. It runs on the PC using a frozen ESP32 camera capture or imported
photo. It does not require an empty-board baseline or manual ML training.
The camera firmware, previous classifier/model weights, visual library,
recognition-memory logic, live preview, autofocus and mirror correction are
retained. No new neural model was trained in V16. V16 changes the spatial
reasoning stage, using package geometry and visual lead evidence. It is not
a wire-tracing, polarity, IC pin numbering or verified circuit/netlist tool.

## How to run
1. Extract the complete package. Launch START_Windows.bat.
2. Capture & Scan (or import and analyse a photo). Keep the full-resolution
   picture; avoid shadows, reflections and motion. V16 cannot invent detail
   missing from the camera image.
3. Click **V16 Grid & pins**. Choose the correct terminal profile, run automatic
   registration and check numbering. Flip or use named anchors as needed.
   Confirm the actual row/column orientation before mapping pins.
4. Click **Map component pins**. The imported body regions are scanned in one
   background task. Inspect each component with mouse-wheel zoom and right drag.
   Tight body boxes should exclude leads and jumper wires. You can add a missed
   body, edit one, remove an incorrect region or set the package override.
5. Use **Analyse all components** after changing regions or packages. Click
   **Select holes manually** to enter a manual selection, click again to finish;
   alternatively choose **Use proposal for review** only if you checked it.
   Manual selection need not imply complete pins or electrical continuity.
6. Export JSON & PNG. Exports contain the grid, hypotheses, evidence paths,
   scores, alternatives, provisional rails and any explicitly reviewed locations.
   All numbering is relative to the confirmed board profile on this same image.
   Nothing is sent to the camera or automatically stored in recognition memory.

The standalone START_GRID.bat opens just the numbered-grid and pin workbench
without camera or neural inference. Use it for the synthetic demonstration
or an imported image with manual body regions. If lens calibration is enabled
the distorted detector boxes are intentionally discarded, and bodies should
be selected on the corrected image to prevent coordinate mismatch.

## What the algorithm does
- Registers the terminal lattice in the V15 projective coordinate system. Uses
  observed apertures and estimated locations; coordinates are not themselves
  evidence of insertion or electrical contact.
- Rectifies a frozen image to 24 samples per pitch. Requires at least 10 actual
  acquired pixels per pitch. Interpolation cannot recover missed optical detail.
- Refines broad body proposals using local background colour contrast,
  morphological opening/closing and oriented bounds. If a plausible tight body
  cannot be extracted, it retains the original body region.
- Searches nearby registered hole centres. Candidate paths avoid other bodies,
  skip aperture centres, and sample both sides of the possible metal lead.
  Bright and dark ridges are considered, along with straight and mildly bent
  paths. It compares near-body support, near-hole support and continuation
  beyond a hole. Continued ridges are penalised: a wire crossing a hole is
  not evidence that it ends there.
- Ranks complete pin arrangements, not independent nearest-hole guesses:
  axial pairs require opposing ends; radial packages use close-spaced pairs
  or triples; DIP proposals require two repeated rows at plausible separation,
  supporting leads on both sides, and end-pin evidence. Spacing is a prior, not
  a fixed guarantee. Unknown and variable-pin-count packages need manual review.
- Strong proposals require separated alternatives and supporting lead evidence
  at every proposed pin; ambiguous hypotheses are marked for review. Repeated
  geometry may suggest a concealed DIP pin, explicitly marked geometry only.
  If no complete hypothesis exists, a few plausible geometry-only arrangements
  may be listed, separate from proposals. Conflicting strong claims at a site are
  downgraded. Provisional rail candidates cannot qualify as strong.
- Rank scores are **not calibrated probabilities**. Repeated processing does not
  manufacture information. A completely hidden insertion hole may be impossible
  to distinguish from a neighbouring hole in one top-down image.

## Package handling and limitations

| Package family | Examples | Automatic reasoning |
|---|---|---|
| Axial 2 | axial resistor, diode, fuse | opposed lead paths |
| Radial 2 | LED, radial capacitor, thermistor, photoresistor, inductor, buzzer | compact two-pin arrangement |
| Radial 3 | TO-92, TO-220, potentiometer | compact three-pin arrangement |
| DIP | DIP IC, IC socket, DIP switch | two rows, repeated pitch, candidate count |
| Manual | unknown, resistor network, button, bridge, pin header, crystal, display, rocker | user selection; use a supported override only if the physical package matches |

Classes do not uniquely specify package. Axial inductors, RGB LEDs, side-view
parts, atypical DIP widths, multi-pin modules and unusually bent leads may need
manual classification/selection. Vertical packages can project their bodies over
several rows. A board rotated away from its registered horizontal terminal axes
is handled through rectification; a DIP mounted nonstandard perpendicular to
terminal rows may be unresolved. Jumper wires may distract lead estimation:
complete jumper tracking is the next version, not a V16 capability.
Power rail IDs are provisional, split rails and continuity are not determined.
Even correct hole assignments do not prove electrical contact.
For a crowded board, use incremental build snapshots (before/after each
insertion), oblique second views, or electrical sensing in a future version.
V16 has no multi-view fusion or automatic connection learning.

## Research
Physical package references underpin constraints, not training examples.
- Vishay, MRS16/MRS25 axial leaded resistor data sheet:
  https://www.vishay.com/docs/28724/mrs16m25.pdf
  Body diameter and length differ; lead bends change mounted pin spans.
- Kingbright WP7113ID5V LED example:
  https://www.kingbrightusa.com/images/catalog/spec/wp7113id5v.pdf
  Typical radial two-lead pitch is 2.54 mm in this particular part.
- Texas Instruments PDIP package drawings:
  https://www.ti.com/packaging/docs/searchtipackages.tsp?packageName=DIP
  https://www.ti.com/lit/ml/mpdi008/mpdi008.pdf
  Repeated 2.54 mm leads and common row spans; varying count and package size.
- OpenCV image processing documentation:
  https://docs.opencv.org/4.x/
  Perspective transformation, morphology and image sampling; V16 implements
  its own ridge/path scoring rather than relying on a single line detector.
- Existing photo library and attribution: research/v11_photos/manifest.json,
  research/V14_photo_library/manifest.json and prior model notices.

## Verification
See research/v16/RESULTS.md and the original JSON logs, including failures.
The V16 synthetic renderer has varying position, pitch, colour, rotation,
projective warp, noise, blur, bends, hidden/missing leads, nearby distractions
and loose detector boxes. It provides known homography/body boxes and exact
pin coordinates to isolate the pin mapping stage; this is not end-to-end
camera testing or a representative statistical accuracy estimate. Development
sets were used for tuning; final 128 distinct seeds were run afterward.
Four attributed actual photographs were replayed via V15 grid registration.
Only two produced usable grids; body boxes were previously hand-annotated.
The real-photo study is exploratory, not a validation accuracy percentage.
No ESP32 hardware, Windows UI, or live neural-model inference was tested here.

## Demo
The included demo/V16_axial_demo.png is synthetic (seed 3200, 17 columns).
Its annotations and independent exact synthetic grid are in
demo/V16_axial_demo_truth.json. In START_GRID, open the photo, select 17 columns,
fit, verify the displayed orientation (A1 at top-left in the synthetic plane),
confirm numbering, select Map component pins, and drag a tight box over the
resistor BODY. Set label Resistor and Analyse all components. Compare the
overlay and exported coordinates with the truth. If automatic grid fitting
fails, use named anchors or the corner points in the truth JSON. This is an
illustration, not a camera test.
