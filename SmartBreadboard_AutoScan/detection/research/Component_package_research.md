# Component package research – EPS Smart Breadboard V5

## What the recognition model learns
V5 uses learned neural visual descriptors, class-balanced supervised classification and a reference bank selected from real labelled samples. Package appearance is broader than colour or silhouette: visible wires, terminal arrangement, shape of moulded body, markings, copper windings, material and shape from multiple views are relevant. The feature extractor is pretrained DINOv2, not a network trained from scratch. Rotations and perspective/lighting augmentations create additional 2D views, not new photographs or physically accurate 3D perspectives.

## Package distinctions
| Family / visible variant | Typical form / terminals | Face, side or oblique visual evidence | Important limitation |
|---|---|---|---|
| Carbon/metal film resistor | beige/blue axial cylinder; 2 opposing leads | side: several narrow coloured bands; end: circular profile | banded inductor or diode can look similar; no electrical value inferred |
| Power resistor | ceramic block, coated cylinder; normally 2 leads | printed markings or body shape; side shows lead emergence | not every high-wattage package was represented |
| Glass signal diode | amber glass DO-35; 2 opposed axial leads | glass body, cathode stripe; small internal junction | Zener and signal types may look the same |
| Rectifier diode | black moulded DO-41; 2 axial leads | black cylinder, single cathode band | cannot determine voltage/current rating |
| Ceramic disk | orange, blue, brown, yellow; 2 radial leads | broad circular face, thin edge, markings | thermistor/LDR/tantalum lookalikes; marking not read |
| Multilayer ceramic radial | tiny dipped yellow/orange block; 2 leads | face shows tiny rectangular/dipped body; side reveals thickness | ceramic dielectric not visually proven |
| Aluminium electrolytic | black/blue/purple/brown/green cylindrical can; typically 2 bottom leads | side has printed sleeve, stripe; top may have silver vent; bottom has rubber seal | polarity and capacitance not verified |
| Film capacitor | red, brown, yellow, blue/green rectangular box or dipped body | rectangular face, thin edge, two parallel radial leads | similar to dipped ceramics |
| Banded axial inductor | similar to resistor, often green/blue; 2 axial leads | banded cylinder, possibly ferrite body | visually ambiguous; use LCR meter |
| Radial choke | bobbin, black ferrite drum or bead; 2 radial leads | top: circular surface; side: spool, often winding visible | some shields hide copper entirely |
| Toroidal inductor | torus with copper windings and usually two terminals | annular outline; winding wraps core | large product variants are underrepresented in training |
| LED | clear/tinted/diffused lens, 2 radial pins; RGB variants can have 4+ | top round; side shows dome, flange, two leads | transparent unlit parts can be nearly invisible |
| TO-92 | small moulded three-lead package | flat front, curved back; top obscures leads | BJT or other function cannot be inferred |
| TO-220 | flat power package, commonly 3 pins, metal tab/insulated tab | front/back tab & hole; thin side view | regulator/MOSFET/BJT/IGBT same package |
| DIP IC | rectangular body with two terminal rows | body notch/dot, metal pins, text on top | chip type and pinout require OCR/datasheet |
| Rotary/trimmer potentiometer | shaft or slotted screw; usually 3 terminals | top: shaft/screw; side shows base | V5 has a secondary visual head for these two appearances |
| LDR | disk face, usually 2 radial wires | zigzag optical track | back is not distinctive |
| Thermistor | bead/encapsulated disk, 2 leads | look for markings or bead shape | electrical measurement may be necessary |
| Relay (research only) | opaque or transparent rectangular box, several terminals | markings, body outline, contact/coil layout when transparent | not a separately supported V5 class |
| Radial tantalum (research only) | coloured dipped bead with 2 radial wires | teardrop or bead, polarity mark | not a separately supported V5 class; never assume polarity |

## Manufacturer dimensional references
These are reference sizes, not rules or actual pin/dimension measurements from camera frames.
- Vishay MRS16/MRS25: https://www.vishay.com/docs/28724/mrs16m25.pdf (MRS25 6.5 mm length, 2.5 mm diameter)
- Vishay 1N4148: https://www.vishay.com/docs/81857/1n4148.pdf (DO-35 glass envelope)
- Bourns 9230: https://www.bourns.com/docs/Product-Datasheets/9230_series.pdf (moulded axial inductor; includes colour-code examples)
- WIMA MKS 02: https://www.wima.de/en/our-product-range/capacitors-in-pcm-2-5/mks-02/ (film capacitor, 2.5 mm pitch)
- KEMET T350 series: https://content.kemet.com/datasheets/KEM_T2043_T35X.pdf (dipped radial tantalum; dimension table by case)
- Omron G5LE: https://components.omron.com/eu-en/products/relays/G5LE
- Panasonic radial aluminium capacitor example: https://industrial.panasonic.com/sa/products/pt/aluminum-cap-lead/models/ECEA1VKA330B
- Onsemi PN2222: https://www.onsemi.com/download/data-sheet/pdf/pn2222-d.pdf (TO-92 outline)
- Murata choke photographs: https://commons.wikimedia.org/wiki/File:10mH_Murata_through-hole_mini_choke_01.jpg (source reports ~12 × 12 mm specimen)
 
## Important boundaries
A single overhead camera does not measure exact physical dimensions without fixed scale calibration, and cannot see all terminal geometry when it is hidden by a breadboard. Several packages are visually identical despite different electrical functions. The software reports a probable visual family and alternatives or Unknown, not an electrical measurement or verified schematic. Do not use it to determine pin connections or polarity automatically.
