import unittest
from smartbreadboard.model import Circuit, Editor, UNITS, format_value
from smartbreadboard.schematic import layout_schematic


class RlcTests(unittest.TestCase):
    def example(self):
        c = Circuit()
        c.place("resistor", "A5", "A10", 1000)
        c.place("capacitor", "B10", "B15", 100e-9)
        c.place("inductor", "C10", "C15", .01)
        return c

    def test_exact_rlc_move_bridge_remove_and_value_edit(self):
        c = self.example()
        terms = c.terminals()
        self.assertEqual(terms["C1"], terms["L1"])
        self.assertEqual(terms["R1"][1], terms["C1"][0])
        d = layout_schematic(c)
        symbols = {s[0]: s for s in d.symbols}
        self.assertEqual(set(symbols), {"R1", "C1", "L1"})
        self.assertEqual(symbols["C1"][1], symbols["L1"][1])
        self.assertNotEqual(symbols["C1"][2], symbols["L1"][2])
        self.assertTrue(any(node[3] for node in d.nodes))
        c.move("L1", "b", "F15")
        terms = c.terminals()
        self.assertEqual(terms["R1"][1], terms["L1"][0])
        self.assertNotEqual(terms["C1"][1], terms["L1"][1])
        self.assertEqual(len(layout_schematic(c).symbols), 3)
        w = c.place("jumper", "E15", "G15")
        self.assertEqual(c.terminals()["C1"], c.terminals()["L1"])
        c.remove(w)
        self.assertNotEqual(c.terminals()["C1"][1], c.terminals()["L1"][1])
        before = layout_schematic(c)
        terms = c.terminals()
        c.set_value("C1", 220e-9)
        self.assertEqual(layout_schematic(c), before)
        self.assertEqual(c.terminals(), terms)
        self.assertEqual(format_value("capacitor", c.components["C1"].value), "220 nF")

    def test_only_jumpers_merge_nets_never_r_c_l(self):
        c = self.example()
        self.assertEqual(len(set(c.nets().values())), 64)
        for a, b in c.terminals().values():
            self.assertNotEqual(a, b)

    def test_new_types_atomic_edits_short_and_stable_independent_refs(self):
        for kind, prefix in (("capacitor", "C"), ("inductor", "L")):
            with self.subTest(kind=kind):
                c = Circuit()
                editor = Editor(c)
                editor.set_mode(kind)
                editor.click_hole("A5", 1e-6)
                editor.cancel()
                self.assertFalse(c.components)
                editor.click_hole("A5", 1e-6)
                editor.click_hole("A10", 1e-6)
                ref = prefix + "1"
                blocker = c.place("resistor", "C10", "C15", 1000)
                original = c.components[ref]
                editor.start_move("b")
                with self.assertRaises(ValueError):
                    editor.click_hole("C10", 1e-6)
                self.assertEqual(c.components[ref], original)
                editor.cancel()
                self.assertEqual(c.components[ref], original)
                c.move(ref, "b", "B5")
                a, b = c.terminals()[ref]
                self.assertEqual(a, b)
                self.assertTrue(any("SHORTED" in n[2] for n in layout_schematic(c).notes))
                c.remove(blocker)
                c.set_value(ref, 2e-6)
                self.assertEqual(c.components[ref].ref, ref)
                c.remove(ref)
                self.assertEqual(c.place(kind, "A1", "A2", 1e-6), prefix+"2")

    def test_units_formats_and_value_validation(self):
        for kind, value, expected in (("resistor", 1000, "1 kΩ"),
                ("capacitor", 100e-9, "100 nF"), ("capacitor", 4.7e-12, "4.7 pF"),
                ("capacitor", 1e-6, "1 µF"), ("capacitor", 1, "1 F"),
                ("inductor", .01, "10 mH"), ("inductor", 1e-6, "1 µH"), ("inductor", 2, "2 H")):
            self.assertEqual(format_value(kind, value), expected)
        for kind in UNITS:
            for value in (0, -1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    Circuit().place(kind, "A1", "A2", value)

    def test_mixed_disconnected_and_cycle_fallback_retain_all_components(self):
        c = self.example()
        c.place("capacitor", "A20", "A25", 1e-6)
        self.assertEqual(len(layout_schematic(c).symbols), 4)
        c.place("inductor", "B5", "D15", .1)
        d = layout_schematic(c)
        self.assertEqual({s[0] for s in d.symbols}, set(c.terminals()))
        self.assertTrue(any("equal labels" in n[2] for n in d.notes))
        for ref, _, _, a, b in d.symbols:
            self.assertEqual({a, b}, set(c.terminals()[ref]))
