import sys
from decimal import Decimal
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut, QKeySequence, QFont
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QPushButton, QDoubleSpinBox, QComboBox, QSplitter,
    QButtonGroup, QMessageBox)
from .model import Circuit, Editor, UNITS, format_value, display_value
from .views import BreadboardView, SchematicView


class ValueSpinBox(QDoubleSpinBox):
    def textFromValue(self, value):
        # Suppress binary-float tails without rounding the stored spin-box value.
        text = format(Decimal(f"{value:.12g}"), "f")
        return text.rstrip("0").rstrip(".") if "." in text else text


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Breadboard · RLC · EPS circuit workspace")
        self.resize(1280, 720)
        self.setMinimumSize(900, 560)
        self.circuit = Circuit()
        self.editor = Editor(self.circuit)
        self.board = BreadboardView(self.circuit, self.editor)
        self.schematic = SchematicView(self.circuit)
        root = QWidget()
        self.setCentralWidget(root)
        vertical = QVBoxLayout(root)
        vertical.setContentsMargins(16, 10, 16, 8)
        heading = QHBoxLayout()
        title = QLabel("SMART BREADBOARD")
        title.setStyleSheet("font-size: 19px; font-weight: 700; color: #16414a")
        heading.addWidget(title)
        heading.addStretch()
        heading.addWidget(QLabel("EPS / Surrey    •    Manual placement    •    Offline"))
        vertical.addLayout(heading)
        controls = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for mode, name in (("select", "Select"), ("resistor", "Resistor"),
                           ("capacitor", "Capacitor"), ("inductor", "Inductor"), ("jumper", "Jumper")):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setObjectName(mode + "Mode")
            button.clicked.connect(lambda checked=False, m=mode: self.set_mode(m))
            self.mode_group.addButton(button)
            self.mode_buttons[mode] = button
            controls.addWidget(button)
        self.mode_buttons["select"].setChecked(True)
        controls.addSpacing(16)
        controls.addWidget(QLabel("Value"))
        self.value = ValueSpinBox()
        self.value.setObjectName("componentValue")
        self.value.setDecimals(15)
        self.value.setRange(1e-12, 1e6)  # resistor bounds in the initial kΩ unit
        self.value.setValue(10)
        self.value.setFixedWidth(120)
        self.units = QComboBox()
        self.units.addItems(["Ω", "kΩ", "MΩ"])
        self.units.setCurrentIndex(1)
        self.value_kind = "resistor"
        self._unit_scale = 1e3
        self._drafts = {"resistor": 1e4, "capacitor": 100e-9, "inductor": 10e-3}
        self.units.currentIndexChanged.connect(self.change_unit)
        controls.addWidget(self.value)
        controls.addWidget(self.units)
        self.apply_button = QPushButton("Apply to selected")
        self.apply_button.clicked.connect(self.apply_value)
        controls.addWidget(self.apply_button)
        controls.addStretch()
        reset = QPushButton("New board")
        reset.clicked.connect(self.new_board)
        controls.addWidget(reset)
        vertical.addLayout(controls)
        editing = QHBoxLayout()
        editing.addWidget(QLabel("Selected"))
        self.items_combo = QComboBox()
        self.items_combo.setMinimumWidth(250)
        self.items_combo.currentIndexChanged.connect(self.combo_selected)
        editing.addWidget(self.items_combo, 1)
        self.move_a = QPushButton("Move end A")
        self.move_b = QPushButton("Move end B")
        self.delete_button = QPushButton("Delete")
        self.move_a.clicked.connect(lambda: self.start_move("a"))
        self.move_b.clicked.connect(lambda: self.start_move("b"))
        self.delete_button.clicked.connect(self.delete_selected)
        for button in (self.move_a, self.move_b, self.delete_button):
            editing.addWidget(button)
        vertical.addLayout(editing)
        self.instruction = QLabel()
        self.instruction.setMinimumHeight(28)
        self.instruction.setStyleSheet("background: #e6f1f2; color: #16515a; padding: 5px 9px; border-radius: 4px")
        vertical.addWidget(self.instruction)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.pane("01  BREADBOARD", "Click holes to build • Ctrl + wheel to zoom", self.board))
        split.addWidget(self.pane("02  LIVE SCHEMATIC", "Generated from electrical nets • read only", self.schematic))
        split.setSizes([520, 710])
        split.setChildrenCollapsible(False)
        vertical.addWidget(split, 1)
        self.hole_info = QLabel("Hover a hole to see its address and metal strip")
        self.statusBar().addWidget(self.hole_info, 1)
        self.counts = QLabel()
        self.statusBar().addPermanentWidget(self.counts)
        self.board.hole_clicked.connect(self.click_hole)
        self.board.item_clicked.connect(self.select_item)
        self.board.hole_hovered.connect(self.hover_hole)
        QShortcut(QKeySequence("Escape"), self, activated=self.cancel)
        # Delete key is deliberately not global: it must remain usable in the value field.
        self.refresh()
        QTimer.singleShot(0, self.fit_both)

    def pane(self, title, subtitle, view):
        panel = QWidget()
        panel.setMinimumWidth(300)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 5, 4, 0)
        line = QHBoxLayout()
        label = QLabel(title)
        label.setStyleSheet("font-weight: 700; color: #365363")
        line.addWidget(label)
        line.addStretch()
        for name, action in (("−", lambda: view.zoom(1/1.2)), ("+", lambda: view.zoom(1.2)), ("Fit", view.fit)):
            button = QPushButton(name)
            button.setFixedWidth(38)
            button.clicked.connect(action)
            line.addWidget(button)
        layout.addLayout(line)
        caption = QLabel(subtitle)
        caption.setStyleSheet("font-size: 11px; color: #657782")
        layout.addWidget(caption)
        layout.addWidget(view, 1)
        return panel

    def fit_both(self):
        self.board.fit()
        self.schematic.fit()

    def base_value(self):
        return self.value.value() * self._unit_scale

    def change_unit(self, index):
        base = self.base_value()
        self._unit_scale = UNITS[self.value_kind][index][1]
        self.set_value_range()
        self.value.setValue(base / self._unit_scale)

    def set_value_range(self):
        minimum = {"resistor": 1e-9, "capacitor": 1e-15, "inductor": 1e-12}[self.value_kind]
        self.value.setRange(minimum / self._unit_scale, 1e9 / self._unit_scale)

    def set_value_kind(self, kind, base=None):
        if kind == self.value_kind and base is None:
            return
        self._drafts[self.value_kind] = self.base_value()
        self.value_kind = kind
        number, index = display_value(kind, self._drafts[kind] if base is None else base)
        self.units.blockSignals(True)
        self.units.clear()
        self.units.addItems([unit for unit, _ in UNITS[kind]])
        self.units.setCurrentIndex(index)
        self.units.blockSignals(False)
        self._unit_scale = UNITS[kind][index][1]
        self.set_value_range()
        self.value.setValue(number)

    def load_selected_value(self):
        chosen = self.circuit.components.get(self.editor.selected)
        if chosen and chosen.kind in UNITS:
            self.set_value_kind(chosen.kind, chosen.value)

    def set_mode(self, mode):
        self.editor.set_mode(mode)
        if mode in UNITS:
            self.set_value_kind(mode)
        elif mode == "select":
            self.load_selected_value()
        self.refresh()

    def refresh(self, message=None):
        self.board.redraw()
        self.schematic.redraw(self.editor.selected)
        self.items_combo.blockSignals(True)
        self.items_combo.clear()
        self.items_combo.addItem("Choose an item on the board or here", None)
        for c in self.circuit.components.values():
            value = format_value(c.kind, c.value) if c.kind in UNITS else "jumper"
            self.items_combo.addItem(f"{c.ref} · {value} · {c.a}–{c.b}", c.ref)
        self.items_combo.setCurrentIndex(max(0, self.items_combo.findData(self.editor.selected)))
        self.items_combo.blockSignals(False)
        chosen = self.circuit.components.get(self.editor.selected)
        for b in (self.move_a, self.move_b, self.delete_button):
            b.setEnabled(chosen is not None)
        self.move_a.setText(f"Move A: {chosen.a}" if chosen else "Move end A")
        self.move_b.setText(f"Move B: {chosen.b}" if chosen else "Move end B")
        self.apply_button.setEnabled(chosen is not None and chosen.kind == self.value_kind)
        self.mode_buttons[self.editor.mode].setChecked(True)
        if message is None:
            if self.editor.moving:
                message = f"Moving {self.editor.moving[0]}, end {self.editor.moving[1].upper()}: click a free hole • Esc keeps the original position"
            elif self.editor.first:
                message = f"First end: {self.editor.first}. Click a second free hole • Esc cancels"
            elif self.editor.mode == "select":
                message = "Select a component to edit its value, move either end or delete it."
            else:
                message = f"Place a {self.editor.mode}: click the first free hole, then the second • Esc cancels"
        if chosen and chosen.kind in UNITS:
            a, b = self.circuit.terminals()[chosen.ref]
            if a == b:
                message += f"   |   {chosen.ref} is SHORTED: both ends are on {a}."
        self.instruction.setText(message)
        nets = self.circuit.nets()
        used = {nets[h] for c in self.circuit.components.values() for h in (c.a, c.b)}
        self.counts.setText(f"{len(self.circuit.components)} items  ·  {len(used)} used nets")

    def click_hole(self, address):
        try:
            message = self.editor.click_hole(address, self.base_value())
            if self.editor.mode == "select":
                self.load_selected_value()
            self.refresh(message)
            self.hover_hole(address)
        except ValueError as error:
            self.refresh(str(error) + " • Esc cancels")

    def select_item(self, ref):
        self.editor.cancel()
        self.editor.selected = ref
        self.editor.mode = "select"
        self.load_selected_value()
        self.refresh()

    def combo_selected(self, index):
        self.select_item(self.items_combo.itemData(index))

    def hover_hole(self, address):
        if address:
            net = self.circuit.nets()[address]
            self.hole_info.setText(f"Hole {address}   ·   metal strip {self.circuit.layout.strip(address)}   ·   net {net}")

    def start_move(self, end):
        self.editor.start_move(end)
        self.refresh()

    def cancel(self):
        self.editor.cancel()
        self.refresh("Cancelled. Existing placements are unchanged.")

    def apply_value(self):
        chosen = self.circuit.components.get(self.editor.selected)
        if chosen and chosen.kind == self.value_kind:
            self.circuit.set_value(chosen.ref, self.base_value())
            self.refresh("Value updated; reference and placement preserved.")

    def delete_selected(self):
        if self.editor.selected:
            self.circuit.remove(self.editor.selected)
            self.editor.selected = None
            self.editor.cancel()
            self.refresh("Item removed; electrical nets recalculated.")

    def new_board(self):
        if self.circuit.components and QMessageBox.question(self, "New board", "Clear all placements and start an empty board?") != QMessageBox.StandardButton.Yes:
            return
        self.circuit = Circuit(self.circuit.layout)
        self.editor = Editor(self.circuit)
        self.board.circuit, self.board.editor = self.circuit, self.editor
        self.schematic.circuit = self.circuit
        self.refresh()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet("""
        QMainWindow { background: #f7f9fa; }
        QPushButton { padding: 6px 10px; border: 1px solid #c5d1d7; border-radius: 4px; background: #ffffff; color: #253849; }
        QPushButton:checked { background: #007e87; color: white; border-color: #007e87; }
        QPushButton:hover { border-color: #007e87; }
        QPushButton:disabled { color: #95a3ab; background: #edf1f3; }
        QComboBox, QDoubleSpinBox { padding: 4px; min-height: 22px; }
        QStatusBar { color: #415865; }
    """)
    window = MainWindow()
    window.show()
    return app.exec()
