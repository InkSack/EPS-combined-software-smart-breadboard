"""Single-window EPS Smart Breadboard. Run this file from VS Code or START.bat."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import font, ttk

from PySide6.QtWidgets import QApplication

# The original detector uses standalone sibling imports and paths relative to its files.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "detection"))

from detection_app import App
from pin_mapping import PinMapper, Region
from registered_scan import RegisteredBoard

from circuit_tab import CircuitTab
from integration import aligned_registration, make_circuit

RESCAN_SECONDS = 30


class ScanBridge:
    def __init__(self, root, panel, circuit):
        self.circuit = circuit
        self.revision = 0
        self.frame = None
        self.numbering = None
        self.active_grid = None
        self.source = None
        self.full_board = False
        self.regions = []
        self.next_scan = 0
        self.review_revision_window = None
        self.review_window = None
        self.review_revision = None
        self.automatic = tk.BooleanVar(master=root)
        controls = ttk.Frame(panel, padding=(12, 4))
        controls.pack(fill="x", side="bottom")
        ttk.Checkbutton(controls, text=f"Rescan camera every {RESCAN_SECONDS}s while idle",
                        variable=self.automatic, command=self.toggle_rescan).pack(side="left")
        self.hint = tk.StringVar(master=root, value="Capture or open a full board photo, then confirm numbering under Grid & pins.")
        ttk.Label(controls, textvariable=self.hint, wraplength=715).pack(side="left", padx=10)
        self.detector = App(root, panel, self)
        self.numbering_provisional = False
        self.snapshot = None
        circuit.estimate_toggle.configure(command=self.redisplay)
        circuit.review.configure(command=self.open_pin_review)
        self.root = root
        root.after(500, self.tick)

    def open_pin_review(self):
        d = self.detector
        if d.busy:
            self.circuit.details.set("Wait for the current scan to finish before reviewing pins.")
            return
        if self.frame is None or self.frame is not d.frame or not self.full_board:
            self.circuit.details.set("Capture or open a whole-board photo to review its pins.")
            return
        if self.review_revision_window == self.revision and self.review_window and self.review_window.winfo_exists():
            self.review_window.lift()
            return
        d.open_numbered_grid()
        grid = d.numbered_workbench
        if (grid and grid.on_pins_open and not grid.busy and grid.result
                and grid.result.confirmed and self.active_grid is not None):
            grid.map_pins()

    def redisplay(self):
        if self.snapshot:
            self.publish(*self.snapshot)

    def scan_started(self, camera, high, mode, roi):
        self.snapshot = None
        self.circuit.review.state(["disabled"])
        self.revision += 1
        self.frame = None
        self.active_grid = None
        self.full_board = mode == "Auto whole board" and roi is None
        self.source = (camera, self.detector.orientation, high) if camera is not None else None
        self.circuit.status.set("Scanning. Any schematic shown is from an earlier snapshot.")
        self.circuit.details.set("")

    def scan_failed(self, error):
        self.next_scan = time.monotonic() + RESCAN_SECONDS
        self.circuit.status.set("Scan failed or stopped. Any schematic shown is from an earlier snapshot.")
        self.circuit.details.set(error)

    def replace_regions(self, detections):
        self.regions = [Region(f"C{i}", hit.prediction.label or "Unknown", hit.box,
                               "Detector" if hit.prediction.label else "Uncertain detector region", wire_tips=hit.wire_tips)
                        for i, hit in enumerate(detections, 1)]

    def labels_changed(self, image, detections):
        if image is not self.frame or not self.full_board:
            return
        self.revision += 1
        self.replace_regions(detections)
        if self.active_grid is not None:
            self.map_pins(image, self.active_grid)
        elif isinstance(self.detector.board_map, RegisteredBoard):
            self.map_pins(image, self.detector.board_map.reg, provisional=True)

    def scan_finished(self, image, detections, board):
        self.frame = image
        self.replace_regions(detections)
        self.next_scan = time.monotonic() + RESCAN_SECONDS
        if not self.full_board:
            self.circuit.status.set("Close-up or selected-area scan. Showing the previous whole-board schematic.")
            return

        self.circuit.review.state(["!disabled"])
        reg = None
        if self.source is not None and self.numbering and self.source == self.numbering[0]:
            observed = board.reg if isinstance(board, RegisteredBoard) else None
            reg = aligned_registration(observed, self.numbering[1])
        if reg is None:
            if self.source is not None:
                self.numbering = None
            self.automatic.set(False)
            self.hint.set("Open Grid & pins and confirm the printed numbering for this snapshot.")
            if isinstance(board, RegisteredBoard):
                self.map_pins(image, board.reg, provisional=True)
            else:
                self.circuit.status.set("Waiting for confirmed numbering. Any schematic shown is from an earlier snapshot.")
            return
        self.map_pins(image, reg)

    def show_bodies(self, reg, regions):
        from board_registration import project
        from smartbreadboard.model import BoardLayout, Circuit
        import numpy as np
        layout = BoardLayout(rows=reg.profile.columns, rails=())
        locations = []
        for region in regions:
            left, top, right, bottom = region.box
            u,v = project(np.linalg.inv(reg.H), [[(left+right)/2,(top+bottom)/2]])[0]
            rows = reg.profile.rows
            xs = [layout.position(f"{letter}1")[0] for letter in layout.columns]
            x = np.interp(v, rows, xs)
            if v < rows[0]: x += 22*(v-rows[0])
            if v > rows[-1]: x += 22*(v-rows[-1])
            locations.append((float(np.clip(x, 15, 400)),float(np.clip(58+22*u, 35, 65+22*(layout.rows-1))),region.label))
        self.circuit.body_locations = locations
        self.circuit.set_circuit(Circuit(layout))

    def grid_opened(self, grid, frame):
        grid.on_confirm = None
        grid.on_pins_open = None
        if frame is None or frame is not self.frame or not self.full_board:
            return
        if self.active_grid is not None and grid.lens is None and not grid.marker:
            grid.result = deepcopy(self.active_grid)
            grid.describe()
            grid.refresh()
        revision, original = self.revision, grid.original
        # A workbench can open another photo. Only accept the associated snapshot.
        def current(workbench):
            return (revision == self.revision and workbench.original is original
                    and workbench.lens is None)

        def confirm(workbench):
            if not current(workbench) or self.detector.busy:
                return
            reg = deepcopy(workbench.result)
            if self.source is not None:
                self.numbering = self.source, deepcopy(reg)
                self.hint.set("Camera numbering confirmed. Keep the camera and board fixed for repeat scans.")
            self.map_pins(frame, reg)

        def attach(workbench, pins):
            if not current(workbench):
                return
            self.review_revision_window = revision
            self.review_window = pins.root
            def publish(results):
                reg = workbench.result
                if (current(workbench) and reg is not None and reg.confirmed
                        and reg.profile == pins.reg.profile and (reg.H == pins.reg.H).all()):
                    self.review_revision = revision
                    self.publish(revision, pins.reg.profile.columns, results)
            pins.on_results = publish

        grid.on_confirm = confirm
        grid.on_pins_open = attach

    def map_pins(self, image, reg, provisional=False):
        revision = self.revision
        self.review_revision = None
        regions = self.regions.copy()
        self.numbering_provisional = provisional
        self.active_grid = None if provisional else deepcopy(reg)
        # Compute a draft in the fitted coordinate convention. Keep the detector's
        # actual registration unconfirmed until the user checks printed numbering.
        reg = deepcopy(reg)
        reg.confirmed = True
        self.show_bodies(reg, self.regions)
        self.circuit.status.set("Mapping terminal holes. Any schematic shown is from an earlier snapshot.")

        def run():
            detections = PinMapper(image, reg, regions).run() if regions else []
            if self.detector.cancel_event.is_set():
                raise RuntimeError("Pin mapping cancelled")
            return detections

        def done(results):
            if self.review_revision != revision:
                self.publish(revision, reg.profile.columns, results)
            self.next_scan = time.monotonic() + RESCAN_SECONDS

        self.detector.cancel_event.clear()
        self.detector.work(run, done, self.scan_failed, kind="pin mapping")

    def publish(self, revision, columns, proposals):
        if revision != self.revision:
            return
        self.snapshot = revision, columns, proposals
        circuit, skipped = make_circuit(columns, proposals, self.circuit.circuit,
                                        estimates=self.circuit.show_estimates.get())
        draft = self.numbering_provisional or bool(circuit.estimated_refs)
        self.circuit.schematic_pane.title.configure(text="ESTIMATED SCHEMATIC" if draft else "DETECTED SCHEMATIC")
        self.circuit.set_circuit(circuit)
        when = datetime.now().strftime("%H:%M:%S")
        result = f"{len(circuit.components)} mapped components"
        extra = ""
        if not circuit.components and skipped.get("pins need review"):
            extra = " Choose Review detected pins to check the insertion holes."
        self.circuit.status.set(f"Updated {when}  |  {columns}-position terminal grid  |  {result}.{extra}")
        estimated = sorted(getattr(circuit, "estimated_refs", ()))
        summary = ["Estimated pins (?): " + ", ".join(estimated)] if estimated else []
        summary.extend([f"{len(self.circuit.body_locations)} visual regions", "Values unknown", "Rail continuity unknown"])
        if skipped:
            summary.append("Omitted: " + ", ".join(f"{count} {why}" for why, count in sorted(skipped.items())))
        if self.numbering_provisional:
            summary.insert(0, "Provisional grid numbering")
        self.circuit.details.set("  |  ".join(summary))

    def camera_disconnected(self):
        self.circuit.review.state(["disabled"])
        self.automatic.set(False)
        self.numbering = None
        self.revision += 1
        self.frame = None
        self.circuit.status.set("Camera disconnected. Any schematic shown is from an earlier snapshot.")
        self.hint.set("Connect the camera and confirm a board scan to resume automatic rescans.")

    def toggle_rescan(self):
        if self.automatic.get() and not self.camera_ready():
            self.automatic.set(False)
            self.hint.set("Connect the camera and confirm the printed numbering on a full camera scan first.")
        self.next_scan = time.monotonic() + RESCAN_SECONDS

    def camera_ready(self):
        d = self.detector
        return (d.camera is not None and self.numbering is not None
                and self.numbering[0] == (d.camera, d.orientation, d.high_res.get()))

    def tick(self):
        d = self.detector
        if self.automatic.get() and time.monotonic() >= self.next_scan:
            if not self.camera_ready():
                self.automatic.set(False)
                self.hint.set("Camera setup changed. Confirm numbering from a new camera scan.")
            elif (not d.busy and not d.preview and not d.controls_pending()
                  and d.mode.get() == "Auto whole board" and d.roi is None
                  and not d.roi_mode and not d.rectifying
                  and not any(window and window.winfo_exists()
                              for window in (d.numbered_window, self.review_window))):
                self.next_scan = time.monotonic() + RESCAN_SECONDS
                d.capture_detect(automatic=True)
        self.root.after(500, self.tick)


def build_window():
    root = tk.Tk()
    if sys.platform.startswith("linux"):
        root.tk.call("encoding", "system", "utf-8")
        ttk.Style(root).theme_use("clam")
    root.title("EPS Smart Breadboard")
    root.geometry("1330x840")
    root.minsize(960, 680)
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True)
    detection_panel = ttk.Frame(tabs)
    circuit = CircuitTab(tabs)
    tabs.add(detection_panel, text=" Component Detection ")
    tabs.add(circuit, text=" Circuit Maker ")
    bridge = ScanBridge(root, detection_panel, circuit)
    family = font.nametofont("TkDefaultFont", root=root).actual("family")
    style = ttk.Style(root)
    style.configure("Head.TLabel", font=(family, 17, "bold"))
    style.configure("Title.TLabel", font=(family, 12, "bold"))
    return root, tabs, bridge


def main():
    # Tk owns the visible window. On Windows Qt needs the native platform
    # plugin for its font database, even though its drawing widgets stay hidden.
    platform = "windows" if sys.platform == "win32" else "offscreen"
    qt = QApplication([sys.argv[0], "-platform", platform])
    root, tabs, bridge = build_window()
    root.mainloop()
    del bridge, tabs, root, qt


if __name__ == "__main__":
    main()
