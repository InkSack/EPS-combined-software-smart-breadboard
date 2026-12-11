# EPS Smart Breadboard

One desktop window with two tabs. **Component Detection** is Burhan’s V16.2
camera, photo and pin-review interface. **Circuit Maker** is Alex’s digital
breadboard and schematic, updated from the detector’s output.

## Run on Windows

1. Extract the whole ZIP. Keep all subfolders together.
2. Install **64-bit Python 3.12** if needed. Include Tcl/Tk and the Python launcher.
3. Double-click **START.bat** in the extracted folder. The first launch sets up a
   local Python environment and downloads dependencies. The app and its included
   recognition models run offline after setup.

To edit the project, open the extracted folder in **VS Code**, select
`.venv\Scripts\python.exe` as the Python interpreter, then press **F5** or run
`.venv\Scripts\python.exe run_app.py` in the terminal. The launcher and editable
source are in the same folder.

## Try it with a supplied photo

1. Click **Scan sample board**. This uses the ordinary photo recognition pipeline on an included photograph.
2. Open **Circuit Maker**. The draft appears automatically on a registered whole-board scan. Brown labels show where the detector saw bodies. A question mark marks a component whose insertion holes are estimated. Estimated jumpers can change the apparent net connections.
3. Untick **Include estimated pins** for the stricter view. Choose **Review detected pins** to check the printed numbering and review individual connections.

## Use the camera

Connect the XIAO over USB in the Detection tab. Leave the mode on **Auto whole
board**, use the whole frame, select **Capture & Scan**, then confirm numbering
as above. For repeated snapshots, close the grid and pin review windows, stop the
live preview if open, and tick **Rescan camera every 30s while idle**. Detection
and pin mapping run to completion before the next wait begins. Keep the camera,
orientation and board fixed. If registration can no longer be aligned to the
confirmed grid, the app pauses automatic rescanning and asks for confirmation
from a new scan. You can always trigger a manual scan.

## What transfers

- A detector snapshot supplies component labels and a grid. The pin mapper adds
  candidate insertion holes. The bridge imports supported two-terminal parts with
  strong or user-reviewed pairs, and can include clearly marked estimated pairs.
- Straight exposed metal jumpers on dark boards can generate candidate connections. Insulated jumpers, rail continuity, component values and capacitor polarity remain unresolved. Electrolytic capacitors in the draft carry a polarity warning.
- A new successful whole-board map replaces the previous snapshot, including
  removed parts. If a scan fails, uses only a selected area, or awaits grid
  confirmation, the Circuit Maker labels the displayed schematic as earlier.
- The schematic represents the supported parts that were mapped. Where parts or
  wires were omitted, the displayed diagram may be an incomplete representation
  of the physical circuit.

## Files and verification

- `detection/` contains the V16.2 detector, model files, firmware, research and
  its original standalone entry points.
- `smartbreadboard/` contains the original board and schematic logic. The original
  manual editor remains available on its own via `python -m smartbreadboard`.
- `run_app.py`, `integration.py` and `circuit_tab.py` join the two interfaces.
- `evidence/` contains earlier screenshots of the combined app running the supplied
  populated and empty-board photographs.
- `python -m unittest discover -s tests` runs the circuit and handoff tests.
  `python -m tests.photo_smoke` runs the desktop photograph and camera-replay check.

The populated photograph produced five resistor body matches, three candidate exposed wires and one strong
two-terminal proposal. That proposal reached the schematic without placement in
the Circuit Maker. The empty 30-position board photo cleared the earlier
17-position diagram. The scheduled-camera test replayed a saved photograph
through the capture interface and confirmed numbering reuse. The checks ran on
Linux. A physical XIAO and Windows launch were outside the available test setup.
