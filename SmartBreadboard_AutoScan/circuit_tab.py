"""Read-only tab using the original Qt breadboard and schematic scenes."""
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QColor, QPen
from smartbreadboard.views import label

from smartbreadboard.model import BoardLayout, Circuit, Editor, format_value
from smartbreadboard.views import BreadboardView, SchematicView


class ScenePane(ttk.Frame):
    def __init__(self, parent, title, view):
        super().__init__(parent, padding=5)
        self.view = view
        self.zoom = None
        self.pan = (0, 0)
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(0, 5))
        self.title = ttk.Label(toolbar, text=title, style="Title.TLabel")
        self.title.pack(side="left")
        for label, fn in (("Fit", self.fit), ("+", lambda: self.scale_by(1.2)),
                          ("-", lambda: self.scale_by(1 / 1.2))):
            ttk.Button(toolbar, text=label, command=fn, width=4).pack(side="right", padx=2)
        self.canvas = tk.Canvas(self, background="#f5f8fa", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", lambda _: self.render())
        self.canvas.bind("<MouseWheel>", lambda e: self.scale_by(1.15 if e.delta > 0 else 1 / 1.15))
        self.canvas.bind("<Button-4>", lambda _: self.scale_by(1.15))
        self.canvas.bind("<Button-5>", lambda _: self.scale_by(1 / 1.15))
        self.canvas.bind("<ButtonPress-1>", self.start_pan)
        self.canvas.bind("<B1-Motion>", self.move_pan)

    def start_pan(self, event):
        self.drag_start = event.x, event.y, *self.pan

    def move_pan(self, event):
        x, y, dx, dy = self.drag_start
        self.pan = (dx + event.x - x, dy + event.y - y)
        self.render()

    def fit_scale(self):
        rect = self.view.sceneRect()
        return min(1.2, max(1, self.canvas.winfo_width() - 12) / rect.width(),
                   max(1, self.canvas.winfo_height() - 12) / rect.height())

    def fit(self):
        self.zoom = None
        self.pan = (0, 0)
        self.render()

    def scale_by(self, factor):
        self.zoom = max(.06, min(3.0, (self.zoom or self.fit_scale()) * factor))
        self.render()

    def render(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 4 or h < 4:
            return
        rect = self.view.sceneRect()
        scale = self.zoom or self.fit_scale()
        dw, dh = rect.width() * scale, rect.height() * scale
        x, y = self.pan
        target = QRectF((w - dw) / 2 + x, (h - dh) / 2 + y, dw, dh)
        canvas = QImage(w, h, QImage.Format.Format_RGBX8888)
        canvas.fill(0xFFF5F8FA)
        painter = QPainter(canvas)
        try:
            painter.setRenderHints(QPainter.RenderHint.Antialiasing |
                                   QPainter.RenderHint.TextAntialiasing)
            self.view.scene().render(painter, target, rect, Qt.AspectRatioMode.IgnoreAspectRatio)
        finally:
            painter.end()
        frame = Image.frombytes("RGBX", (w, h), bytes(canvas.constBits()), "raw",
                                "RGBX", canvas.bytesPerLine()).convert("RGB")
        self.photo = ImageTk.PhotoImage(frame, master=self.canvas)
        self.canvas.itemconfigure(self.image_item, image=self.photo)


class CircuitTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=(14, 10))
        self.circuit = Circuit(BoardLayout(rails=()))
        self.body_locations = []
        self.editor = Editor(self.circuit)
        self.board = BreadboardView(self.circuit, self.editor)
        self.schematic = SchematicView(self.circuit, detected=True)
        title = ttk.Frame(self)
        title.pack(fill="x")
        ttk.Label(title, text="SMART BREADBOARD", style="Head.TLabel").pack(side="left")
        ttk.Label(title, text="EPS / Surrey   |   Camera input   |   Offline").pack(side="right")
        row = ttk.Frame(self)
        row.pack(fill="x", pady=6)
        ttk.Label(row, text="Inspect component").pack(side="left")
        self.items = ttk.Combobox(row, state="readonly", width=42)
        self.items.pack(side="left", padx=8)
        self.items.bind("<<ComboboxSelected>>", self.select)
        self.review = ttk.Button(row, text="Review detected pins", state="disabled")
        self.review.pack(side="left", padx=6)
        self.show_estimates = tk.BooleanVar(master=self, value=True)
        self.estimate_toggle = ttk.Checkbutton(row, text="Include estimated pins", variable=self.show_estimates)
        self.estimate_toggle.pack(side="left")
        ttk.Label(row, text="Scroll to zoom | Drag to pan").pack(side="right")
        self.status = tk.StringVar(master=self, value="Waiting for a whole-board scan.")
        self.details = tk.StringVar(master=self)
        self.counts = tk.StringVar(master=self)
        ttk.Label(self, textvariable=self.status, foreground="#16515a", wraplength=940).pack(anchor="w", pady=(4, 2))
        ttk.Label(self, textvariable=self.details, wraplength=940).pack(anchor="w", pady=(0, 5))
        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True)
        self.board_pane = ScenePane(panes, "BREADBOARD", self.board)
        self.schematic_pane = ScenePane(panes, "DETECTED SCHEMATIC", self.schematic)
        panes.add(self.board_pane, weight=4)
        panes.add(self.schematic_pane, weight=5)
        ttk.Label(self, textvariable=self.counts).pack(anchor="e", pady=(4, 0))
        self.set_circuit(self.circuit)

    def select(self, _event=None):
        index = self.items.current()
        self.editor.selected = self.refs[index] if index >= 0 else None
        self.redraw()

    def set_circuit(self, circuit):
        previous = self.circuit
        selected = self.editor.selected
        self.circuit = self.board.circuit = self.schematic.circuit = self.editor.circuit = circuit
        if previous.layout != circuit.layout:
            self.board_pane.zoom = self.schematic_pane.zoom = None
            self.board_pane.pan = self.schematic_pane.pan = (0, 0)
        entries = ["All components"]
        self.refs = [None]
        for part in circuit.components.values():
            value = "jumper" if part.kind == "jumper" else format_value(part.kind, part.value)
            entries.append(f"{part.ref} | {value} | {part.a}-{part.b}")
            self.refs.append(part.ref)
        self.items.configure(values=entries)
        self.items.current(self.refs.index(selected) if selected in self.refs else 0)
        self.items.configure(state="readonly" if circuit.components else "disabled")
        self.select()
        nets = circuit.nets()
        used = {nets[hole] for part in circuit.components.values() for hole in (part.a, part.b)}
        self.counts.set(f"{len(circuit.components)} mapped components  |  {len(used)} used nets")

    def redraw(self):
        self.board.redraw()
        scene = self.board.scene()
        for x, y, name in self.body_locations:
            scene.addEllipse(x-5, y-5, 10, 10, QPen(QColor("#93571d"), 2))
            label(scene, name, x+6, y+1, 8, "#794114")
        self.schematic.redraw(self.editor.selected)
        self.board_pane.render()
        self.schematic_pane.render()
