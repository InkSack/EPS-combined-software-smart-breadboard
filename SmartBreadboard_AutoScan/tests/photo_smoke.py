"""Run the two-tab photo and camera-replay integration check on a desktop."""
from pathlib import Path
import time
from unittest.mock import patch

from PIL import Image

from run_app import QApplication, RegisteredBoard, build_window

def main():
    qt = QApplication(["integration-smoke", "-platform", "offscreen"])
    root, tabs, bridge = build_window()
    root.geometry("1330x840+10+10")
    detector = bridge.detector


    def wait_for(condition, label, timeout=90):
        deadline = time.monotonic() + timeout
        while not condition():
            root.update()
            if time.monotonic() > deadline:
                raise AssertionError(f"{label}: {detector.status.get()} | {bridge.circuit.status.get()}")
            time.sleep(.025)
        root.update()
        print(label, flush=True)


    def confirm_grid():
        detector.open_numbered_grid()
        grid = detector.numbered_workbench
        with patch("grid_workbench.messagebox.askyesno", return_value=True):
            grid.confirm()
        detector.numbered_window.destroy()
        wait_for(lambda: not detector.busy and bridge.circuit.status.get().startswith("Updated"), "Grid confirmed and pin mapper published")


    wait_for(lambda: detector.model is not None, "Window opened and detector loaded")
    assert len(tabs.tabs()) == 2
    photo = Path("detection/research/v11_photos/board_03.jpg")
    detector.image_path = lambda _: str(photo)
    detector.open_photo()
    wait_for(lambda: bridge.frame is not None and not detector.busy, "Included populated photograph scanned")
    assert isinstance(detector.board_map, RegisteredBoard)
    assert len(detector.boxes) == 8
    assert len(bridge.circuit.circuit.components) == 8
    assert "Provisional grid numbering" in bridge.circuit.details.get()
    bridge.circuit.estimate_toggle.invoke()
    confirm_grid()
    assert set(bridge.circuit.circuit.terminals().values()) == {("L11", "R11")}
    r1 = next(iter(bridge.circuit.circuit.components.values()))
    assert (r1.a, r1.b, r1.value) == ("C11", "G11", None)
    assert "7 pins need review" in bridge.circuit.details.get()
    tabs.select(1)
    root.update()
    assert len(bridge.circuit.schematic.diagram.symbols) == 1
    print("Strong pin pair C11–G11 reached R1 across the centre gap", flush=True)

    # Hardware substitute at the camera interface. Use the exact same supplied photo
    # to exercise the normal capture, confirmation and automatic scheduler paths.
    class ReplayCamera:
        fast_focus = True
        continuous = False
        def capture(self, high=True):
            return Image.open(photo).convert("RGB")
        def close(self):
            pass

    detector.camera = ReplayCamera()
    detector.burst.set("1")
    detector.auto_focus.set(False)
    detector.capture_detect()
    wait_for(lambda: bridge.frame is not None and not detector.busy, "Camera capture path replayed using a saved photograph")
    confirm_grid()
    bridge.automatic.set(True)
    bridge.toggle_rescan()
    assert bridge.automatic.get()
    revision = bridge.revision
    bridge.next_scan = 0
    wait_for(lambda: bridge.revision == revision + 1 and not detector.busy
             and bridge.circuit.status.get().startswith("Updated"), "Scheduled camera replay reused confirmed numbering and republished")
    assert set(bridge.circuit.circuit.terminals().values()) == {("L11", "R11")}
    bridge.automatic.set(False)
    detector.image_path = lambda _: "detection/research/v11_photos/board_04.jpg"
    detector.open_photo()
    wait_for(lambda: bridge.frame is not None and not detector.busy, "Included empty-board photograph scanned")
    assert detector.boxes == []
    confirm_grid()
    assert bridge.circuit.circuit.components == {}
    print("Empty-board scan removed the previous resistor and schematic symbol", flush=True)
    detector.close()


if __name__ == "__main__":
    main()
