"""Convert confirmed V16.2 pin proposals into the circuit maker's input model."""
from collections import Counter
from copy import deepcopy

import numpy as np

from smartbreadboard.model import BoardLayout, Circuit

KINDS = {
    "resistor": "resistor",
    "ceramic capacitor": "capacitor",
    "film capacitor": "capacitor",
    "capacitor": "capacitor",
    "inductor": "inductor",
    "jumper": "jumper",
    "jumper wire": "jumper",
}


def aligned_registration(registration, confirmed):
    """Reuse numbering only at the same fixed camera pose and board pitch."""
    from board_registration import project

    if not registration or not registration.valid or not confirmed or not confirmed.confirmed:
        return None
    p, previous = registration.profile, confirmed.profile
    if registration.size != confirmed.size or (p.columns, p.gap) != (previous.columns, previous.gap):
        return None
    current = project(registration.H, p.corners)
    # Compare each numbering orientation in units of the confirmed board pitch.
    for order, flip_x, flip_y in (
        ([0, 1, 2, 3], False, False), ([1, 0, 3, 2], True, False),
        ([3, 2, 1, 0], False, True), ([2, 3, 0, 1], True, True),
    ):
        mapped = project(np.linalg.inv(confirmed.H), current[order])
        if np.max(np.linalg.norm(mapped - p.corners, axis=1)) <= .65:
            result = deepcopy(registration)
            if flip_x or flip_y:
                result.flipped(flip_x, flip_y)
            if result.valid:
                result.confirmed = True
                return result
    return None


def make_circuit(columns, proposals, previous=None, *, estimates=False):
    """Build a snapshot. Leave ambiguous parts and unverified rails out of its nets."""
    circuit = Circuit(BoardLayout(rows=columns, rails=()))
    skipped = Counter()
    polarised = set()
    eligible = []
    candidates = []
    for part in proposals:
        kind = KINDS.get(part["label"].strip().casefold())
        electrolytic = part["label"].strip().casefold() == "electrolytic capacitor"
        if estimates and electrolytic:
            kind = "capacitor"
        if kind is None:
            skipped["unsupported or unlabelled"] += 1
            continue
        status = part["status"]
        if status == "Manual review":
            pins = part.get("manual_sites", [])
        elif status == "Strong proposal" and kind != "jumper":
            pins = part.get("proposed_sites", [])
        elif estimates and status == "Review candidate":
            pins = part.get("proposed_sites", [])
        else:
            skipped["pins need review"] += 1
            continue
        if len(pins) != 2 or pins[0] == pins[1]:
            skipped["pins need review"] += 1
            continue
        try:
            for pin in pins:
                letter, number = circuit.layout.parse(pin)
                if letter not in circuit.layout.columns or pin != f"{letter}{number}":
                    raise ValueError(pin)
        except ValueError:
            skipped["rail or invalid hole"] += 1
            continue
        item = (kind, *sorted(pins))
        if electrolytic:
            polarised.add(item)
        (candidates if status == "Review candidate" else eligible).append(item)

    # An estimated connection cannot displace a strong or reviewed result.
    reserved = {pin for _, a, b in eligible for pin in (a, b)}
    eligible.extend(item for item in candidates if reserved.isdisjoint(item[1:]))
    skipped["conflict with stronger result"] += sum(not reserved.isdisjoint(item[1:]) for item in candidates)

    occupancy = Counter(pin for _, a, b in eligible for pin in (a, b))
    # Keep references for unchanged placements, even if detection order changes.
    retained = {(part.kind, part.a, part.b): part for part in previous.components.values()} if previous and previous.layout == circuit.layout else {}
    valid = sorted(item for item in eligible if all(occupancy[pin] == 1 for pin in item[1:]))
    skipped["overlapping holes"] += len(eligible) - len(valid)
    if retained:
        circuit._next.update(previous._next)
        circuit.components.update((retained[item].ref, retained[item]) for item in valid if item in retained)
    for kind, a, b in valid:
        if (kind, a, b) not in retained:
            circuit.place_detected(kind, a, b)
    estimated_items = set(candidates)
    circuit.estimated_refs = {p.ref for p in circuit.components.values() if (p.kind,p.a,p.b) in estimated_items}
    circuit.unknown_polarity = {p.ref for p in circuit.components.values() if (p.kind,p.a,p.b) in polarised}
    return circuit, {reason: count for reason, count in skipped.items() if count}
