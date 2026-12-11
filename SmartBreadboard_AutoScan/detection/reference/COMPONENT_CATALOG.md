# Component appearance reference library
Use these package-level cues to choose labels, not as hard-coded classification rules. No value or polarity is determined by appearance alone. Dimensions vary widely; measure actual parts, use datasheets for exact part numbers. Closely related looks can represent electrically different functions.

| Family / label | Physical appearance and variations to study | Terminals / important confusion |
|---|---|---|
| Resistor | Axial cylinder; beige carbon film, blue/gray metal film, darker or larger wirewound; multiple bands around body; horizontal, diagonal or upright | Usually 2 opposite leads; axial inductors may look nearly identical; bands can be obscured |
| Ceramic capacitor | Disc or dipped radial blob; orange/brown/blue/yellow; top view can be a thin sliver; small rectangular multilayer leaded types | 2 radial leads; distinguish from small LEDs/thermistors only with multiple views/markings |
| Electrolytic capacitor | Vertical can, black/blue/green sleeve; silver top, vent on some packages; side view rectangular, top round | Usually 2 radial leads; polarity on many but not all parts; do not infer from circle |
| Film capacitor | Rectangular box or dipped shape; orange/yellow/red/blue/gray; often flat printed face | Usually 2 radial leads; may resemble ceramic, resistor network, relay |
| LED | Transparent, tinted or diffused dome; red, green, yellow, blue, white, clear; 3 or 5 mm common examples; lit highlights can saturate | Commonly 2 radial leads, RGB/multicolour can have additional leads; flat edge/lead length not always visible |
| Diode | Small translucent glass cylinder (DO-35), black molded axial larger packages (DO-41 etc.); one cathode marking on ordinary marked axial diode | 2 opposite leads; Zener and signal diodes can be visually indistinguishable |
| Inductor | Banded axial form like resistor; wound coil, toroid, black ferrite drum/shielded packages; exposed copper possible | 2 terminals generally; axial form is particularly ambiguous with resistor |
| TO-92 package | Black semicylindrical body, flat face, three legs; approximately 5 mm for example 2N3904 | Usually 3 leads; transistors, regulators, sensors share package; no exact pin-order inference |
| TO-220 package | Flat black body with silver metal tab and hole, typically 3 visible leads for common regulator/transistor | Package is not electrical identity; pinout varies |
| DIP IC | Long rectangular black plastic, notch/dot, two parallel pin rows; 8, 14, 16, 28 etc. | Count pins when visible, read markings to distinguish ICs; DIP switches and sockets can look similar |
| Tactile switch | Square metal/plastic body with central round plunger; black, colored or white button | Often 4 leads, internally paired by actual part design; button state not reliably visible |
| DIP switch | Red/blue/black rectangular housing with row of white sliders or rockers; pin rows | 2 per switch typical; no inference of switch state unless validated |
| Potentiometer | Round or rectangular adjustment body; screw slot, shaft, blue square trimmer or cylindrical knob | Commonly 3 leads; pin identification and rotation unknown |
| Crystal | Small silver oval/rectangular metal can; flat or tall body | Usually 2 pins for passive crystal, modules vary; metal cans can be other components |
| Resistor network | Thin rectangular SIP package, often yellow, brown or black; several pins in a row | Number/internal topology unknown without markings |
| Header | Row(s) of black plastic with exposed metal pins; straight or right-angle | Pin count varies; not an active device |
| Buzzer | Often black round plastic top with small opening; rectangular variants | Active/passive variants can look similar, pin/polarity inspect datasheet |
| Fuse | Glass tube with silver ends; axial molded fuses, small cartridge styles | 2 electrical terminals, may have no visible indication of condition |
| Jumper wire | Insulated flexible curved or straight solid wire; colored jackets, stripped tips or black Dupont housing | Two endpoints may be hidden; do not classify a wire as a resistor or use body box as a pin |
| Other / negative | Empty holes, rail lines, lettering, shadows, fingers, reflection, unknown components | Hard negatives are essential for false-positive training, but keep personal content out |

## Newly reviewed visual references (links, not copied training photos)
- [JLCPCB basic component overview](https://jlcpcb.com/blog/ten-most-basic-electronics-components) — comparative overview of axial, radial, domed and packaged parts.
- [TU Berlin breadboard example](https://service.projektlabor.tu-berlin.de/prolab/www.projektlabor.tu-berlin.de/menue/onlinekurs/testaufbau/wie_funktioniert_ein_steckbrett/index.html) — installed components and wiring, DIP over the middle trench, hole grid.
- [LEAP CD4001 SR latch build](https://leap.tardate.com/electronics101/cd4001/srlatch/) — assembled circuit with LEDs, buttons, resistors and wires; overlapping components differ from isolated product views.
- [Vishay MRS16/MRS25](https://www.vishay.com/en/product/28724/) — leaded resistors, outline and package variants.
- [Vishay 1N4148](https://www.vishay.com/docs/81857/1n4148.pdf) — glass axial diode dimension drawing and cathode marking.
- [Vishay inductor families](https://www.vishay.com/docs/49906/49906.pdf) — diversity of wound, radial and axial packages.
- [Murata leaded ceramic capacitor lineup](https://www.murata.com/en-GB/products/capacitor/ceramiccapacitor/overview/lineup) — dipped multilayer and disc varieties.
- [Panasonic KA radial electrolytic example](https://industrial.panasonic.com/ww/products/pt/aluminum-cap-lead/models/ECEA1CKA330B) — metal case, sleeve and polar example.
- [Kingbright through-hole LED catalogue](https://www.kingbrightusa.com/category.asp?catalog_name=LED&category_name=KCSFThrough-Hole+LED) — lenses and colours, package variations.
- [onsemi 2N3904 datasheet](https://www.onsemi.com/pdf/datasheet/2n3904-d.pdf) — TO-92 outline, lead arrangements and labelled terminals for specific part.
- [Texas Instruments NE555](https://www.ti.com/product/NE555) — one IC family with 8-pin PDIP package; other IC functions look alike.
- [Omron B3F tactile switch](https://components.omron.com/eu-en/products/switches/B3F) — 6×6 and 12×12 mm examples, different actuator variations.

## Bundled images and attribution
The 31 image crops in sprites/ and photographic_crop_atlas.jpg were selected/cropped/masked in the earlier V6 research from ElectroCom61 v2, by Md Faiyaz Abdullah Sayeedi Faiyaz, Anas Mohammad Ishfaqul Muktadir Osmani, Taimur Rahman and Jannatul Ferdous Deepti. Source: https://data.mendeley.com/datasets/6scy6h8sjz/2 ; CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. Individual original image names, crop coordinates and labels are in sprites/manifest.json. These small, approximate reference silhouettes are not physically calibrated photographs of your kit. The current atlas is intentionally excluded from camera learner training; optional similarity comparison performed only 15/31 correctly in source-photo-held-out evaluation. Use the pictures for research and identification assistance, not automatic ground truth for your breadboard. No new copyrighted manufacturer or website photos are redistributed.
