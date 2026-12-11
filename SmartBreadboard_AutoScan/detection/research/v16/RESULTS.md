# V16 pin mapping validation — 8 Dec 2026

## Controlled synthetic replay
128 distinct seeds (6400–6527), after development on other seeds. Four
package families (axial 2, radial 2, radial 3, DIP). Exact synthetic grid and
body boxes supplied; component recognition and camera focus are not tested
by this replay. Known unordered insertion-site sets are compared, not pin
polarity or count alone.

| Condition | Cases | Best complete exact match | Strong proposals | Exact strong |
|---|---:|---:|---:|---:|
| Normal | 48 | 41 | 30 | 30 |
| Bent | 16 | 15 | 6 | 6 |
| Distraction | 16 | 14 | 2 | 2 |
| Loose box | 16 | 15 | 11 | 11 |
| Hidden | 16 | 0 | 0 | 0 |
| One missing lead | 16 | 4 | 0 | 0 |
| Total | 128 | 89 | 49 | 49 |

57 review candidates, 22 unresolved, 49 strong. 49/49 strong proposals
matched the known insertion sets in this limited synthetic test. This is
not a 100% real-world accuracy claim: strong coverage was 49/128 (38.3%).
Of 96 cases with all leads rendered, 85 had the correct best complete set
(88.5%), including review candidates. Median pin-mapping compute time was
0.211 seconds per synthetic component locally, not an ESP32 latency.
There were no strong results for the deliberately hidden/one-missing cases.
Scores are not calibrated probabilities. Failed or uncertain proposals are
retained in final_benchmark.json; rerun with the documented command:
python research/v16/pin_benchmark.py --seed 6400 --count 128 --out research/v16/final_benchmark.json

## Real photo replay
Four existing attributed photo files, registered with the supplied board profile.
Two grids valid; two rejected (board_11 and board_15, 63 columns). Previously
hand-labelled body annotations used, not the detector's actual predictions.
For the valid 17-column blue board (board_03), five resistor bodies:
two strong, two review, one unresolved. Both strong predictions agree with
approximate human-read visible lead tips projected to nearest grid sites.
The two review candidates disagree with the approximate tip readings.
The second valid 30-column crowded image (board_18) had three review
candidates and seven unresolved, no strong. There isn't reliable pin
ground truth for that image, so no accuracy percentage is reported.
Numbering convention in research replays is image-relative, not confirmation
of physical printed labels. Sources/author/licence recorded in manifest and
real_pin_replay.json. The annotated overlays are derivative research images
under each original's licence (board_03 CC BY-SA 4.0; board_18 CC0).
The test includes two photos that do not provide a valid grid and therefore
must not run pin mapping.

## Release verification
74 unit tests passed (including eight V16 tests). Encoder integration uses
the inherited stub test; actual neural-runtime inference not run. Firmware
and model files are unchanged byte for byte. GUI hardware/live camera not
tested in this environment. V16 is a research prototype for review, not an
electrical verification system. 
