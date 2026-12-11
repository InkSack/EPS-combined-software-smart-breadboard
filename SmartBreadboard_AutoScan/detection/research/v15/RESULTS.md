# V15 validation results — 8 December 2026

## Release gate
**66 local unit/regression tests passed**, including 10 new V15 tests. Tests cover known-coordinate perspective registration, fitted hidden sites, provisional/confirmed identifiers, four named interior anchors, fake camera protocol, orientation settings, marker round-trip, lens validation, non-board rejection and unchanged detector suppression. See `tests/TEST_RESULTS_V15.txt`. Legacy neural wiring uses a stub encoder; real ONNX runtime inference and physical USB camera acquisition are not part of this validation. GUI imports and Python compilation passed; Windows UI and hardware remain to be tested on the real machine.

## Exact-coordinate synthetic release benchmark
**108 new deterministic scenes** (54 per set; FINAL_A.json and FINAL_B.json). Three profile sizes balanced across scene types. This is a rendered geometry benchmark, not photos from the ESP32. Exact known homographies enable positional error in units of hole pitch. Positive case success requires a valid complete grid with 95th-percentile geometric error below 0.35 pitch after allowing an orientation flip. Negative success requires abstention.

| Scenario | Cases | Successful | Criterion |
|---|---:|---:|---|
| Normal populated board, rotations, mild perspective, noise, dark/light body | 60 | 60 | Complete correct lattice |
| Heavier simulated part occlusion | 12 | 12 | Complete correct lattice |
| Cropped board | 12 | 12 | Abstain |
| Random textured background | 12 | 12 | Abstain |
| Uniform grid without genuine terminal trench | 12 | 12 | Abstain |
| Total | 108 | 108 | Combined pass, not camera accuracy |

Among 72 positive accepted scenes, median of per-scene 95th-percentile error = **0.00642 pitch**; worst per-scene 95th-percentile error = **0.05402 pitch**. Median measured algorithm runtime ≈ **1.10 s per scene** on the execution host while two benchmark batches ran concurrently. Excludes camera transfer, detection, rail drawing and UI. Not a Windows or ESP32 performance promise. Rendered scenes use mostly clear, regularly spaced holes, simple occluding objects, mild perspective and generated lighting/noise; real data is harder.

Earlier development replay files include 450 additional generated scenes through several versions. These were used to discover and fix faults, and are **not** held-out evidence for the final version:
- development.json (36), heldout.json (108), final_benchmark.json (108), release_benchmark.json (90), release_A/B.json (108).
- The initial 108-scene set had a different stress mix; later versions added regular-grid negative cases. The intermediate regular-grid false accepts motivated independent trench checks and a stricter bank-support check.
- The release result above is from fresh seeds after the final geometry rules, rather than reporting only the earlier favourable subset.

Re-run from package root:
```bash
python research/v15/benchmark.py --count 54 --seed 69000 --out research/v15/FINAL_A.json
python research/v15/benchmark.py --count 54 --seed 79000 --out research/v15/FINAL_B.json
```

## Actual photo development replay
17 existing attributed photographs from the prior project data; 11 accepted, 6 abstained. These are not independently collected blind test images. The first 8 examples have manually inspected profile and approximate hand-read corner/point landmarks. All eight accepted; their overlays and raw landmark errors are included in real_replay.json. Hand landmark annotations are approximate, not a physically calibrated ground truth; several positions exceed 0.35 pitch, including a crowded-board point more than one pitch from a mapped site. Inspect alignment instead of interpreting this as a real label-accuracy percentage.

| Source photo | Configuration | Matched terminal candidates / total model sites |
|---|---|---:|
| board_03 | Blue mini board, axial components | 137/170 |
| board_04 | White empty 30-column board | 253/300 |
| board_05 | Vertical 30-column board | 299/300 |
| board_08 | Long angled 63-column board | 630/630 |
| board_10 | Angled 30-column rail board | 300/300 |
| board_12 | 30-column terminal strip without rails | 300/300 |
| board_14 | Vertical 30-column board, wood background | 299/300 |
| board_18 | Crowded populated 30-column board with looping wires | 127/300 |

On board_18, the remaining 173 locations are **estimated/unobserved**, not 173 proved occupied sites. Some image-supported sites may contain a component or lead instead of a genuine visible aperture.

The nine remaining photos contain whole or partial boards, boards on mounting fixtures, multiple boards or difficult viewpoint. Supplied profile counts for those nine are unverified hypotheses. Do not count every accepted result as correct; no accuracy claim is made for them. Six were refused under the candidate checks. Some accepted photos are not the user-intended board when multiple boards are visible. Cropping to the actual board in a photo editor and refitting is advised.

Rail-row geometry was supported in 4 of the first 8 photos (4 rows each); absent/unfitted rails are deliberately not fabricated. The rail pattern is provisional and cannot establish electrical polarity/continuity. On the other photos only confirmed terminal coordinates should be used.

## Actual-photo perturbations
24 additional derived images (three transformations of each of the 8 original fitted photos): 90° rotation, 0.72× resize with lower brightness, mild perspective warp. Compare against the transformed base-photo fit, not independent surveyed truth. 21/24 within 0.35-pitch equivariance limit; 2 abstentions, 1 accepted misalignment above tolerance (dark mini-board, downscaled / low light). Results and per-image error in transform_replay.json. These expose the actual limitations; stronger lighting/more resolution or named anchors/tags are needed on such images.

## Evidence boundaries
No new component classifier was trained, no claims are made about accuracy of component or lead recognition, and the real electronic connectivity of any photographed breadboard is not established. The entire V14 library, firmware and model files are present. SHA-256 comparison of every model and firmware file against V14 is saved as unchanged_models_firmware.json. The photo sources are documented by the inherited source manifests. No real user camera dataset was available for independent validation. A small field test on the actual OV5640 and the team's exact board type is the next acceptance gate.
