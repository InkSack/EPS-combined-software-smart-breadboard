from math import atan2, degrees
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QColor, QPen, QBrush, QPainter, QPainterPath, QFont
from PySide6.QtWidgets import QGraphicsView, QGraphicsScene
from .model import UNITS, format_value
from .schematic import layout_schematic

INK = "#253849"
ACCENT = "#007e87"


def label(scene, text, x, y, size=10, color=INK):
    item = scene.addSimpleText(text, QFont("Segoe UI", size))
    item.setBrush(QColor(color))
    item.setPos(x, y)
    return item


class Canvas(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QColor("#f5f8fa"))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.auto_fit = True
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def fit(self):
        self.auto_fit = True
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        # Do not enlarge a tiny schematic beyond its natural readable scale.
        if self.transform().m11() > 1.2:
            self.resetTransform()
            self.scale(1.2, 1.2)

    def zoom(self, factor):
        current = self.transform().m11()
        if .25 <= current * factor <= 4:
            self.auto_fit = False
            self.scale(factor, factor)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(1.15 if event.angleDelta().y() > 0 else 1/1.15)
            event.accept()
        else:
            super().wheelEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit()


class BreadboardView(Canvas):
    hole_clicked = Signal(str)
    item_clicked = Signal(str)
    hole_hovered = Signal(str)

    def __init__(self, circuit, editor):
        super().__init__()
        self.circuit, self.editor = circuit, editor
        self.hole_items = {}
        self.hovered = None
        self.setMouseTracking(True)
        self.setAccessibleName("Interactive breadboard")
        self.redraw()

    def redraw(self):
        scene, layout = self.scene(), self.circuit.layout
        scene.clear()
        self.hole_items.clear()
        bottom = 58 + (layout.rows-1)*22 + 35
        scene.addRect(6, 8, 418, bottom, QPen(QColor("#c8d0d4")), QBrush(QColor("#fffef9")))
        scene.addRect(202, 44, 35, bottom-42, QPen(Qt.PenStyle.NoPen), QBrush(QColor("#e7e9e7")))
        for col in layout.columns:
            x, _ = layout.position(f"{col}1")
            label(scene, col, x-6, 22, 12)
        for rail in layout.rails:
            x, _ = layout.position(f"{rail}1")
            color = "#c35050" if "+" in rail else "#4076ae"
            label(scene, rail[-1].replace("-", "−"), x-5, 21, 13, color)
            # Rail marks follow configured breaks.
            cuts = (0, *dict(layout.rail_breaks).get(rail, ()), layout.rows)
            for start, end in zip(cuts, cuts[1:]):
                scene.addLine(x-9, 51+start*22, x-9, 65+(end-1)*22, QPen(QColor(color), 2))
        for row in range(1, layout.rows+1):
            y = layout.position(f"A{row}")[1]
            label(scene, str(row), 70, y-10, 11, "#687784")
            label(scene, str(row), 346, y-10, 11, "#687784")
        for h in layout.holes():
            x, y = layout.position(h)
            item = scene.addEllipse(x-4, y-4, 8, 8, QPen(QColor("#a2adb4")), QBrush(QColor("#46525b")))
            item.setData(1, h)
            item.setToolTip(f"{h} · strip {layout.strip(h)}")
            self.hole_items[h] = item
        for c in self.circuit.components.values():
            x1, y1 = layout.position(c.a)
            x2, y2 = layout.position(c.b)
            chosen = c.ref == self.editor.selected
            color = ACCENT if chosen else {"resistor": "#bd762d", "capacitor": "#226eb0",
                                           "inductor": "#8650a2", "jumper": "#497bd0"}[c.kind]
            path = QPainterPath(QPointF(x1, y1))
            if c.kind == "jumper":
                # A shallow arch distinguishes insulation from straight resistor leads.
                dx, dy = x2-x1, y2-y1
                length = max(1, (dx*dx+dy*dy)**.5)
                path.quadTo((x1+x2)/2-dy/length*25, (y1+y2)/2+dx/length*25, x2, y2)
            else:
                path.lineTo(x2, y2)
            item = scene.addPath(path, QPen(QColor(color), 4 if chosen else 3))
            item.setData(0, c.ref)
            item.setToolTip(f"{c.ref}: {c.a} → {c.b}")
            if c.kind == "resistor":
                body = scene.addRect(-20, -7, 40, 14, QPen(QColor(color), 2), QBrush(QColor("#f3d7a6")))
            elif c.kind == "capacitor":
                body = scene.addEllipse(-13, -10, 26, 20, QPen(QColor(color), 2), QBrush(QColor("#cce7ff")))
            elif c.kind == "inductor":
                winding = QPainterPath(QPointF(-20, 0))
                for i in range(4):
                    winding.cubicTo(-20+i*10, -12, -10+i*10, -12, -10+i*10, 0)
                    winding.cubicTo(-10+i*10, 7, -15+i*10, 7, -15+i*10, 0)
                    winding.lineTo(-10+i*10, 0)
                body = scene.addPath(winding, QPen(QColor(color), 3))
            if c.kind in UNITS:
                body.setPos((x1+x2)/2, (y1+y2)/2)
                body.setRotation(degrees(atan2(y2-y1, x2-x1)))
                body.setData(0, c.ref)
                body.setToolTip(f"{c.ref} · {format_value(c.kind, c.value)} · {c.a}–{c.b}")
            text = label(scene, c.ref + ("?" if c.ref in getattr(self.circuit,"estimated_refs",()) else ""), (x1+x2)/2+9, (y1+y2)/2-18, 9, color)
            text.setData(0, c.ref)
            for x, y in ((x1, y1), (x2, y2)):
                end = scene.addEllipse(x-5, y-5, 10, 10, QPen(QColor(color), 2), QBrush(QColor("#ffffff")))
                end.setData(0, c.ref)
        self.setSceneRect(0, 0, 432, bottom+18)
        self.highlight()

    def highlight(self):
        layout = self.circuit.layout
        strip = layout.strip(self.hovered) if self.hovered else None
        for h, item in self.hole_items.items():
            pending = h == self.editor.first
            shared = strip is not None and layout.strip(h) == strip
            item.setBrush(QColor("#ffb72b" if pending else "#46bfc2" if shared else "#46525b"))
            item.setPen(QPen(QColor("#d58900" if pending else ACCENT if shared else "#a2adb4"), 3 if pending else 1))

    def nearest_hole(self, point):
        best = None
        distance = 10**9
        for h in self.hole_items:
            x, y = self.circuit.layout.position(h)
            d = (x-point.x())**2 + (y-point.y())**2
            if d < distance:
                best, distance = h, d
        return best if distance <= 9**2 else None

    def mouseMoveEvent(self, event):
        h = self.nearest_hole(self.mapToScene(event.position().toPoint()))
        if h != self.hovered:
            self.hovered = h
            self.highlight()
            self.hole_hovered.emit(h or "")
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.hovered = None
        self.highlight()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        point = self.mapToScene(event.position().toPoint())
        h = self.nearest_hole(point)
        if h:
            self.hole_clicked.emit(h)
            return
        if self.editor.mode == "select" and not self.editor.moving:
            for item in self.items(event.position().toPoint()):
                if item.data(0):
                    self.item_clicked.emit(item.data(0))
                    return
        super().mousePressEvent(event)


class SchematicView(Canvas):
    def __init__(self, circuit, *, detected=False):
        super().__init__()
        self.circuit = circuit
        self.detected = detected
        self.setAccessibleName("Generated circuit schematic, read only")
        self.diagram = None
        self.redraw(None)

    def redraw(self, selected):
        scene = self.scene()
        scene.clear()
        self.diagram = layout_schematic(self.circuit)
        diagram = self.diagram
        if not diagram.symbols and self.detected:
            label(scene, "No supported components mapped", 35, 45, 16)
        elif not diagram.symbols:
            label(scene, "Your circuit starts on the breadboard", 35, 45, 16)
            label(scene, "Select R, C or L, enter a value, then click two free holes.", 35, 86, 10)
            label(scene, "Jumpers merge nets. Rail + / − marks do not supply power.", 35, 112, 10)
        for x1, y1, x2, y2 in diagram.wires:
            scene.addLine(x1, y1, x2, y2, QPen(QColor(INK), 2))
        for ref, x, y, a, b in diagram.symbols:
            c = self.circuit.components[ref]
            color = ACCENT if selected == ref else INK
            if selected == ref:
                scene.addRect(x+62, y-44, 138, 67, QPen(Qt.PenStyle.NoPen), QBrush(QColor("#def3f1")))
            path = QPainterPath(QPointF(x, y))
            if c.kind == "resistor":
                path.lineTo(x+94, y)
                for i in range(9):
                    path.lineTo(x+98+i*8, y+(-9 if i % 2 == 0 else 9))
                path.lineTo(x+166, y)
            elif c.kind == "capacitor":
                path.lineTo(x+120, y)
                path.moveTo(x+120, y-14)
                path.lineTo(x+120, y+14)
                path.moveTo(x+140, y-14)
                path.lineTo(x+140, y+14)
                path.moveTo(x+140, y)
            elif c.kind == "inductor":
                path.lineTo(x+98, y)
                for i in range(4):
                    path.arcTo(QRectF(x+98+i*16, y-11, 16, 22), 180, -180)
            path.lineTo(x+260, y)
            symbol = scene.addPath(path, QPen(QColor(color), 2))
            symbol.setData(0, ref)
            symbol.setData(1, c.kind)
            text = label(scene, f"{ref}{'?' if ref in getattr(self.circuit,'estimated_refs',()) else ''}   {format_value(c.kind, c.value)}", 0, y-37, 11, color)
            if ref in getattr(self.circuit, "unknown_polarity", ()):
                label(scene, "polarity unknown", x+73, y+8, 9)
            text.setX(x+130-text.boundingRect().width()/2)
        for x, y, net, junction in diagram.nodes:
            scene.addEllipse(x-3, y-3, 6, 6, QPen(QColor(INK), 1.5), QBrush(QColor(INK if junction else "#f5f8fa")))
            if net:
                # A short's bypass descends beside its terminal; put its label
                # outside that wire rather than printing across the conductor.
                descending = any(x1 == x2 == x and min(y1, y2) <= y+12 <= max(y1, y2)
                                 for x1, y1, x2, y2 in diagram.wires)
                label_x = (x-38 if x == 60 else x+8) if descending else x-15
                label(scene, net, label_x, y+12, 9, "#586c7b")
        for x, y, text in diagram.notes:
            label(scene, text, x, y, 9, "#a1581d")
        self.setSceneRect(scene.itemsBoundingRect().adjusted(-25, -25, 30, 30))
        if self.auto_fit:
            self.fit()
