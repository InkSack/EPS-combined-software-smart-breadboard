r"""Inspect the real application entry point using Qt-owned diagnostics.

Run: .venv\Scripts\python.exe -m tests.native_smoke
This launches the normal styled app, captures the acceptance circuit, and exits.
It is a developer check, not a user-facing demo/replay feature.
"""
import json
import os
from pathlib import Path
os.environ["QT_QPA_PLATFORM"] = "windows"
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from smartbreadboard import app


class ProbeWindow(app.MainWindow):
    def show(self):
        super().show()
        QTimer.singleShot(500, self.inspect)

    def inspect(self):
        self.circuit.place("resistor", "A5", "A10", 1000)
        self.circuit.place("capacitor", "B10", "B15", 100e-9)
        self.circuit.place("inductor", "C10", "C15", .01)
        self.select_item("C1")
        self.fit_both()
        directory = Path("artifacts")
        directory.mkdir(exist_ok=True)
        self.grab().save(str(directory / "rlc-native-styled.png"))
        report = {"visible": self.isVisible(), "title": self.windowTitle(),
                  "platform": QApplication.platformName(), "size": [self.width(), self.height()],
                  "selection": self.items_combo.currentText(), "symbols": len(self.schematic.diagram.symbols)}
        (directory / "native-startup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
        self.close()


if __name__ == "__main__":
    app.MainWindow = ProbeWindow
    raise SystemExit(app.main())
