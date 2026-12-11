# EPS Smart Breadboard — V6 calibration and data acquisition kit
7 December 2026 | Group 1

**Calibration/research kit, not a new trained recognition model.** It analyses saved V6 outputs and prepares real camera calibration and data collection. The camera itself has not been calibrated because its actual images and measurements are not yet available.

## What to send first
A useful first batch is roughly 30 photographs: one unedited full-size XIAO camera image of an empty board with a ruler, some empty and wire-only examples, several sorted groups of actual components, and 10 populated arrangements. Then build toward the 80-shot structured pilot (capture_checklist.csv).
- Actual ESP32-S3 Sense camera sensor model, snapshot resolution and JPEG quality if known; board dimensions and number of rows. Use the intended physical stand at its intended height; images must be sharp at that distance.
- Camera height (lens to hole plane) in millimetres, actual breadboard width and length, known spacing between hole centres (measure 10 pitches if unsure), and separate setup photo showing mount and ruler. Provide power-rail break arrangement.
- Full-resolution original JPEGs/PNGs, not screenshots or recompressed images. Diffuse light, board visible, no digital zoom. No people, student names, computer screens or identifying details.
- Record known part identity, subtype and approximate count per image. I can label bounding boxes; exact part numbers/known values help with lookalikes. Keep circuit unpowered while arranging parts.
- 80-shot pilot: 15 lens images (12 fit/3 check), 10 no-body negatives, 15 reference-family images, 30 mixed images (15 arrangements, two per arrangement), and 10 fresh final-test layouts. Keep final test untouched until parameters and model are frozen. These are initial data, not a guarantee of 90%.

## Optional local calibration tools
You can send the unedited images and measurements instead of running these.
1. Open/print checkerboard_A4.svg at actual size. Measure the 100 mm line and square width. Keep flat. Take varied tilts and positions using the intended camera, same resolution/focus, even lighting.
2. Put 12 fit photos and at least 3 independent check photos in separate folders. In an existing Python/OpenCV environment, run:
   python calibrate_lens.py 01_lens_fit --check-folder 02_lens_check --square-mm 20
   Substitute actual measured square width. Inspect per-view residuals. Low error alone is not proof of good edge performance. The lens code was syntax-checked, not run on a real camera here.
3. With mount fixed:
   python undistort.py empty.jpg lens_calibration.json empty_undistorted.png
4. Measure board and record at least 8 broadly distributed hole landmarks on lens-corrected image and their actual planar x/y positions in mm. Do not assume spacing across centre trench and rails. Provide 4–8 additional independent check points. Replace illustrative values in board_points_example.json.
   python board_plane.py empty_undistorted.png board_points.json
   Produces rectified board and image-to-board mapping. Proposed independent maximum error <=0.635 mm (quarter of typical 2.54 mm pitch); validate on actual board. Synthetic numerical test does not establish actual accuracy. Elevated components have parallax; infer pin insertion positions from board plane rather than body centre.
5. Repeat if mount, resolution or focus changes. For before/after placement comparisons, keep exposure, focus, height, lighting and board position stable.

## Dataset design
- Label tight visible bodies, not leads, shadows, printed lines or holes; all visible supported components must be labelled. Track wires and pin endpoints separately. Ignore ambiguous occlusions. No training/test duplication or augmented siblings crossing splits. Split by original circuit arrangement and camera session.
- Start with resistor, capacitor (subtypes), LED, diode, DIP IC, tactile/DIP switch and transistor packages. Add inductors, headers/crystals and other ambiguous classes when enough known examples exist. Wire-only images are negatives specifically for the body detector.
- Target 50–100 annotated real instances per supported class for initial fitting; grow to 200+ with physical variations if needed. Exact resistance/capacitance/identity/polarity requires readable markings or measurements.
- Fine-tune a detector on permitted real breadboards. Use higher native resolution/slices for small components, compare full-frame and deduplicate across scales. Include empty boards/hard negatives as zero-body scenes. Consider registered empty-board difference and sequential placement as separate cues, not sole detection.
- Select thresholds on real validation layouts. Report class-specific precision/recall and empty-board false alarms. Use untouched final-test layouts from distinct sessions. Target precision >=90%, recall >=85% for supported classes; expand only when validated.
- Inference remains offline. No personal data is necessary. Training photos are technical project data: document collection/retention/rights in project DMP and ethics arrangements. Runtime should not automatically save frames.


Use python test_geometry.py to repeat the synthetic geometry test. For V7 classification and data, see the parent README and RESEARCH.md.
