"""Real Qt mouse events and rendered widgets, without requiring a desktop session."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import unittest
from PySide6.QtCore import Qt, QPointF
from PySide6.QtTest import QTest
from PySide6.QtGui import QFontDatabase, QFont
from PySide6.QtWidgets import QApplication
from smartbreadboard.app import MainWindow


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        # Windows' offscreen plugin does not enumerate system fonts on this PC.
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf"
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
        cls.app.setFont(QFont("Segoe UI", 10))

    def setUp(self):
        self.w = MainWindow()
        Path("artifacts").mkdir(exist_ok=True)
        self.w.show()
        QTest.qWait(40)

    def tearDown(self):
        self.w.close()

    def click(self, hole):
        p = self.w.board.mapFromScene(QPointF(*self.w.circuit.layout.position(hole)))
        self.assertTrue(self.w.board.viewport().rect().contains(p), hole)
        QTest.mouseClick(self.w.board.viewport(), Qt.MouseButton.LeftButton, pos=p)
        self.app.processEvents()

    def place(self, a, b):
        QTest.mouseClick(self.w.mode_buttons["resistor"], Qt.MouseButton.LeftButton)
        self.click(a)
        self.click(b)

    def labels(self):
        return " ".join(item.text() for item in self.w.schematic.scene().items() if hasattr(item, "text"))

    def test_mouse_placement_edit_move_cancel_delete_at_1280_720(self):
        self.place("A5", "A10")
        self.w.value.setValue(4.7)
        self.place("C10", "C15")
        self.assertIn("4.7 kΩ", self.labels())
        self.assertEqual(len(self.w.schematic.diagram.symbols), 2)
        QTest.mouseClick(self.w.move_a, Qt.MouseButton.LeftButton)
        self.click("A5")  # occupied, original survives
        self.assertEqual(self.w.circuit.components["R2"].a, "C10")
        QTest.keyClick(self.w, Qt.Key.Key_Escape)
        self.assertIsNone(self.w.editor.moving)
        QTest.mouseClick(self.w.move_a, Qt.MouseButton.LeftButton)
        self.click("F10")
        self.assertNotEqual(self.w.circuit.terminals()["R1"][1], self.w.circuit.terminals()["R2"][0])
        QTest.mouseClick(self.w.mode_buttons["jumper"], Qt.MouseButton.LeftButton)
        self.click("E10")
        self.click("G10")
        self.assertEqual(self.w.circuit.terminals()["R1"][1], self.w.circuit.terminals()["R2"][0])
        QTest.mouseClick(self.w.delete_button, Qt.MouseButton.LeftButton)
        self.assertEqual(len(self.w.circuit.components), 2)
        self.assertEqual(len(self.w.schematic.diagram.symbols), 2)
        self.assertNotEqual(self.w.circuit.terminals()["R1"][1], self.w.circuit.terminals()["R2"][0])
        for hole in self.w.circuit.layout.holes():
            p = self.w.board.mapFromScene(QPointF(*self.w.circuit.layout.position(hole)))
            self.assertTrue(self.w.board.viewport().rect().contains(p), hole)

    def test_parallel_render_value_and_pending_escape(self):
        self.place("A5", "A10")
        self.place("C5", "C10")
        before = self.w.schematic.diagram
        self.w.value.setValue(2.2)
        QTest.mouseClick(self.w.apply_button, Qt.MouseButton.LeftButton)
        self.assertIn("2.2 kΩ", self.labels())
        self.assertEqual(self.w.schematic.diagram, before)
        self.click("J30")
        self.assertEqual(self.w.editor.first, "J30")
        QTest.keyClick(self.w, Qt.Key.Key_Escape)
        self.assertIsNone(self.w.editor.first)
        self.assertEqual(len(self.w.circuit.components), 2)
        Path("artifacts").mkdir(exist_ok=True)
        self.w.grab().save("artifacts/parallel-1280x720.png")

    def test_short_and_branch_render(self):
        self.place("A5", "C5")
        self.assertIn("SHORTED", self.labels())
        self.w.grab().save("artifacts/shorted-1280x720.png")
        self.w.circuit.remove("R1")
        for a, b in (("A5", "A10"), ("B5", "A15"), ("C5", "A20")):
            self.w.circuit.place("resistor", a, b, 1000)
        self.w.refresh()
        self.w.grab().save("artifacts/branch-1280x720.png")

    def test_mixed_rlc_mouse_flow_and_selection(self):
        for kind, value, a, b in (("resistor", 1, "A5", "A10"),
                ("capacitor", 100, "B10", "B15"), ("inductor", 10, "C10", "C15")):
            QTest.mouseClick(self.w.mode_buttons[kind], Qt.MouseButton.LeftButton)
            self.w.value.setValue(value)
            self.click(a)
            self.click(b)
        self.assertIn("100 nF", self.labels())
        self.assertIn("10 mH", self.labels())
        self.assertIn("1 kΩ", self.labels())
        self.assertIn("C10–C15", self.w.items_combo.currentText())
        self.assertEqual(self.w.circuit.terminals()["C1"], self.w.circuit.terminals()["L1"])
        symbols = {i.data(0): i for i in self.w.schematic.scene().items() if i.data(1) in ("resistor", "capacitor", "inductor")}
        self.assertEqual({i.data(1) for i in symbols.values()}, {"resistor", "capacitor", "inductor"})
        self.assertEqual(symbols["L1"].pen().color().name(), "#007e87")
        self.w.grab().save("artifacts/rlc-connected-1280x720.png")
        QTest.mouseClick(self.w.move_b, Qt.MouseButton.LeftButton)
        self.click("F15")
        terms = self.w.circuit.terminals()
        self.assertEqual(terms["L1"][0], terms["C1"][0])
        self.assertNotEqual(terms["L1"][1], terms["C1"][1])
        self.assertEqual(len(self.w.schematic.diagram.symbols), 3)
        self.assertIn("C10–F15", self.w.items_combo.currentText())
        self.w.grab().save("artifacts/rlc-open-leg-1280x720.png")
        QTest.mouseClick(self.w.mode_buttons["jumper"], Qt.MouseButton.LeftButton)
        self.click("E15")
        self.click("G15")
        self.assertEqual(self.w.circuit.terminals()["C1"], self.w.circuit.terminals()["L1"])
        QTest.mouseClick(self.w.delete_button, Qt.MouseButton.LeftButton)
        self.assertNotEqual(self.w.circuit.terminals()["C1"][1], self.w.circuit.terminals()["L1"][1])
        self.w.items_combo.setCurrentIndex(self.w.items_combo.findData("C1"))
        self.assertIn("B10–B15", self.w.items_combo.currentText())
        before = self.w.schematic.diagram
        self.w.value.setValue(220)
        QTest.mouseClick(self.w.apply_button, Qt.MouseButton.LeftButton)
        self.assertIn("220 nF", self.labels())
        self.assertEqual(before, self.w.schematic.diagram)
        self.assertEqual(self.w.size().width(), 1280)
        for button in self.w.mode_buttons.values():
            self.assertTrue(self.w.rect().contains(button.mapTo(self.w, button.rect().bottomRight())))

    def test_units_convert_without_mutating_component(self):
        from smartbreadboard.model import UNITS
        for kind, number, base in (("resistor", 10, 10000),
                ("capacitor", 100, 100e-9), ("inductor", 10, .01)):
            QTest.mouseClick(self.w.mode_buttons[kind], Qt.MouseButton.LeftButton)
            self.w.value.setValue(number)
            for index, (_, scale) in enumerate(UNITS[kind]):
                self.w.units.setCurrentIndex(index)
                self.assertAlmostEqual(self.w.base_value()/base, 1, places=10)
                self.assertAlmostEqual(self.w.value.value()/(base/scale), 1, places=10)
        self.w.set_mode("capacitor")
        self.click("A5")
        self.click("A10")
        original = self.w.circuit.components["C1"]
        self.w.units.setCurrentText("µF")
        self.assertAlmostEqual(self.w.value.value(), .1)
        self.assertEqual(original, self.w.circuit.components["C1"])
        self.w.set_mode("inductor")
        self.assertFalse(self.w.apply_button.isEnabled())  # don't apply H to C1

    def test_capacitor_and_inductor_cancel_invalid_move_and_short(self):
        for kind in ("capacitor", "inductor"):
            with self.subTest(kind=kind):
                self.w.set_mode(kind)
                self.click("A20")
                QTest.keyClick(self.w, Qt.Key.Key_Escape)
                self.assertIsNone(self.w.editor.first)
                self.click("A20")
                self.click("B20")
                ref = self.w.editor.selected
                original = self.w.circuit.components[ref]
                self.assertIn("SHORTED", self.labels())
                QTest.mouseClick(self.w.move_a, Qt.MouseButton.LeftButton)
                self.click("B20")
                self.assertEqual(original, self.w.circuit.components[ref])
                QTest.keyClick(self.w, Qt.Key.Key_Escape)
                self.assertEqual(original, self.w.circuit.components[ref])
                self.w.grab().save(f"artifacts/{kind}-shorted-1280x720.png")
                QTest.mouseClick(self.w.delete_button, Qt.MouseButton.LeftButton)
                self.assertNotIn(ref, self.w.circuit.components)
                self.assertEqual(self.w.schematic.diagram.symbols, [])


if __name__ == "__main__":
    unittest.main()
