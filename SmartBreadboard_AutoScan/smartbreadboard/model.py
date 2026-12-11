"""Pure Python model. Resistance measurements are NOT evidence of placement.

Future confirmed detections should call Circuit.place/move/remove/set_value.
Physical addresses and conducting nets deliberately remain separate concepts.
"""
from dataclasses import dataclass, replace
from math import isfinite
import re

# Ascending display scales; all model values use the corresponding SI base unit.
UNITS = {
    "resistor": (("Ω", 1), ("kΩ", 1e3), ("MΩ", 1e6)),
    "capacitor": (("pF", 1e-12), ("nF", 1e-9), ("µF", 1e-6), ("F", 1)),
    "inductor": (("µH", 1e-6), ("mH", 1e-3), ("H", 1)),
}
PREFIXES = {"resistor": "R", "capacitor": "C", "inductor": "L", "jumper": "W"}


def display_value(kind, value):
    """Return a readable number and unit index without changing the base value."""
    for index in reversed(range(len(UNITS[kind]))):
        scale = UNITS[kind][index][1]
        if value >= scale * (1 - 1e-12) or index == 0:
            return value / scale, index


def format_value(kind, value):
    if value is None:
        return "value unknown"
    number, index = display_value(kind, value)
    return f"{number:g} {UNITS[kind][index][0]}"


@dataclass(frozen=True)
class BoardLayout:
    rows: int = 30
    # Break after these rows, independently for each rail; empty = continuous.
    rail_breaks: tuple = ()  # e.g. (("L+", (15,)), ("R+", (15,)))
    columns: str = "ABCDEFGHIJ"
    rails: tuple = ("L+", "L-", "R+", "R-")

    def __post_init__(self):
        if self.rows < 1:
            raise ValueError("A board needs at least one row")

    def parse(self, address):
        match = re.fullmatch(r"([A-J]|[LR][+-])(\d+)", address)
        if not match or not 1 <= int(match[2]) <= self.rows:
            raise ValueError(f"Unknown hole: {address}")
        return match[1], int(match[2])

    def holes(self):
        return tuple(f"{col}{row}" for col in (*self.columns, *self.rails)
                     for row in range(1, self.rows + 1))

    def strip(self, address):
        col, row = self.parse(address)
        if col in self.rails:
            segment = sum(row > cut for cut in dict(self.rail_breaks).get(col, ()))
            return f"{col}:{segment}"
        return f"{'L' if col in 'ABCDE' else 'R'}{row:02d}"

    def position(self, address):
        col, row = self.parse(address)
        xs = {"L+": 30, "L-": 52, "R+": 378, "R-": 400}
        if col not in xs:
            index = self.columns.index(col)
            x = 102 + index * 22 + (34 if index >= 5 else 0)
        else:
            x = xs[col]
        return x, 58 + (row - 1) * 22


@dataclass(frozen=True)
class Component:
    ref: str
    kind: str
    a: str
    b: str
    value: float | None = None

    @property
    def ohms(self):
        """Compatibility for existing resistor callers; C/L use .value."""
        return self.value if self.kind == "resistor" else None


def format_ohms(value):
    return format_value("resistor", value)


class Circuit:
    def __init__(self, layout=None):
        self.layout = layout or BoardLayout()
        self.components = {}
        self._next = dict.fromkeys(PREFIXES, 1)

    def occupied(self, address, exclude=None):
        return next((c.ref for c in self.components.values()
                     if c.ref != exclude and address in (c.a, c.b)), None)

    @staticmethod
    def validate_value(value):
        if not isinstance(value, (float, int)) or not isfinite(value) or value <= 0:
            raise ValueError("Component value must be a finite number greater than zero")

    def _validate_ends(self, a, b, exclude=None):
        for address in (a, b):
            self.layout.parse(address)
            occupant = self.occupied(address, exclude)
            if occupant:
                raise ValueError(f"{address} is occupied by {occupant}; choose another hole")
        if a == b:
            raise ValueError("Choose two distinct holes")

    def place(self, kind, a, b, value=None, *, ohms=None):
        # Preserve the original resistor API while exposing a type-neutral value.
        if ohms is not None:
            if kind != "resistor" or value is not None:
                raise ValueError("ohms is only valid for a resistor without another value")
            value = ohms
        if kind not in self._next:
            raise ValueError("Choose a resistor, capacitor, inductor or jumper")
        self._validate_ends(a, b)
        if kind in UNITS:
            self.validate_value(value)
        return self._add(kind, a, b, value)

    def place_detected(self, kind, a, b):
        """Place a visual detection without inventing a measured value."""
        if kind not in self._next:
            raise ValueError(f"Unsupported component type: {kind}")
        self._validate_ends(a, b)
        return self._add(kind, a, b, None)

    def _add(self, kind, a, b, value):
        ref = PREFIXES[kind] + str(self._next[kind])
        self._next[kind] += 1
        self.components[ref] = Component(ref, kind, a, b, float(value) if kind in UNITS and value is not None else None)
        return ref

    def move(self, ref, end, address):
        if end not in ("a", "b"):
            raise ValueError("End must be a or b")
        updated = replace(self.components[ref], **{end: address})
        self._validate_ends(updated.a, updated.b, ref)
        self.components[ref] = updated

    def set_value(self, ref, value):
        self.validate_value(value)
        if self.components[ref].kind not in UNITS:
            raise ValueError("Jumpers have no editable value")
        self.components[ref] = replace(self.components[ref], value=float(value))

    def remove(self, ref):
        del self.components[ref]

    def nets(self):
        # Rebuild, never incrementally unmerge: redundant wires remain correct.
        strips = {self.layout.strip(h) for h in self.layout.holes()}
        parent = {s: s for s in strips}

        def find(s):
            while parent[s] != s:
                parent[s] = parent[parent[s]]
                s = parent[s]
            return s

        for c in self.components.values():
            if c.kind == "jumper":
                a, b = find(self.layout.strip(c.a)), find(self.layout.strip(c.b))
                parent[max(a, b)] = min(a, b)
        return {h: find(self.layout.strip(h)) for h in self.layout.holes()}

    def terminals(self):
        nets = self.nets()
        return {c.ref: (nets[c.a], nets[c.b]) for c in self.components.values()
                if c.kind in UNITS}


class Editor:
    """Transactional two-click UI state; cancelling never mutates the circuit."""
    def __init__(self, circuit):
        self.circuit = circuit
        self.mode = "select"
        self.selected = None
        self.first = None
        self.moving = None

    def cancel(self):
        self.first = None
        self.moving = None

    def set_mode(self, mode):
        self.cancel()
        self.mode = mode

    def start_move(self, end):
        if self.selected:
            self.cancel()
            self.mode = "select"
            self.moving = (self.selected, end)

    def click_hole(self, address, value):
        self.circuit.layout.parse(address)
        if self.moving:
            self.circuit.move(*self.moving, address)
            self.cancel()
            return "End moved"
        if self.mode == "select":
            self.selected = self.circuit.occupied(address)
            return address
        if self.circuit.occupied(address):
            raise ValueError(f"{address} is occupied; choose a free hole")
        if self.first is None:
            self.first = address
            return f"First end: {address}. Click a second free hole • Esc cancels"
        ref = self.circuit.place(self.mode, self.first, address, value)
        self.cancel()
        self.selected = ref
        return f"Placed {ref}"
