import unittest

from integration import make_circuit
from smartbreadboard.model import format_value


def part(label, a, b, status="Strong proposal"):
    sites = "manual_sites" if status == "Manual review" else "proposed_sites"
    return {"label": label, "status": status, sites: [a, b]}


class IntegrationTests(unittest.TestCase):
    def test_rlc_positions_build_series_parallel_and_keep_unknown_values(self):
        records = [
            part("Resistor", "A2", "A10"),
            part("Ceramic capacitor", "B10", "B15"),
            part("Inductor", "C10", "C15"),
        ]
        circuit, skipped = make_circuit(30, records)
        self.assertEqual(skipped, {})
        self.assertEqual(circuit.terminals(),
                         {"R1": ("L10", "L02"), "C1": ("L10", "L15"), "L1": ("L10", "L15")})
        for component in circuit.components.values():
            self.assertIsNone(component.value)
            self.assertEqual(format_value(component.kind, component.value), "value unknown")
        changed, _ = make_circuit(30, [records[0], part("Inductor", "C10", "F15")], circuit)
        self.assertEqual(changed.terminals(), {"R1": ("L10", "L02"), "L2": ("L10", "R15")})
        empty, _ = make_circuit(30, [], changed)
        self.assertEqual(empty.components, {})

    def test_review_and_rail_handling(self):
        circuit, skipped = make_circuit(63, [
            part("LED", "D1", "F1"),
            part("Resistor", "A5", "B7", "Review candidate"),
            part("Resistor", "A-inner-1", "B5", "Manual review"),
            part("Film capacitor", "A30", "A63", "Manual review"),
            part("Jumper wire", "B63", "F63", "Manual review"),
        ])
        self.assertEqual(skipped, {"unsupported or unlabelled": 1, "pins need review": 1,
                                   "rail or invalid hole": 1})
        self.assertEqual(circuit.nets()["A63"], circuit.nets()["F63"])
        self.assertEqual(circuit.terminals(), {"C1": ("L30", "L63")})

    def test_colliding_proposals_are_both_omitted(self):
        circuit, skipped = make_circuit(17, [
            part("Resistor", "A2", "A5"),
            part("Inductor", "A5", "A8"),
            part("Resistor", "B2", "B5"),
        ])
        self.assertEqual(skipped, {"overlapping holes": 2})
        self.assertEqual(circuit.terminals(), {"R1": ("L02", "L05")})


if __name__ == "__main__":
    unittest.main()
