import unittest
from smartbreadboard.model import BoardLayout, Circuit, Editor, format_ohms
from smartbreadboard.schematic import layout_schematic


class ElectricalTests(unittest.TestCase):
    def setUp(self):
        self.c = Circuit()

    def same(self, a, b):
        nets = self.c.nets()
        return nets[a] == nets[b]

    def test_board_strips_gap_rows_and_four_independent_rails(self):
        self.assertEqual(len(self.c.layout.holes()), 420)
        for row in range(1, 31):
            for col in "ABCDE":
                self.assertTrue(self.same(f"A{row}", f"{col}{row}"))
            for col in "FGHIJ":
                self.assertTrue(self.same(f"F{row}", f"{col}{row}"))
            self.assertFalse(self.same(f"E{row}", f"F{row}"))
        self.assertFalse(self.same("A1", "A2"))
        for rail in self.c.layout.rails:
            self.assertTrue(self.same(rail+"1", rail+"30"))
        self.assertEqual(len({self.c.nets()[rail+"1"] for rail in self.c.layout.rails}), 4)

    def test_A_series_gap_jumper_and_removal(self):
        self.c.place("resistor", "A5", "A10", 10000)
        self.c.place("resistor", "C10", "C15", 4700)
        self.assertEqual(self.c.terminals()["R1"][1], self.c.terminals()["R2"][0])
        self.c.move("R2", "a", "F10")
        self.assertNotEqual(self.c.terminals()["R1"][1], self.c.terminals()["R2"][0])
        w = self.c.place("jumper", "E10", "G10")
        self.assertEqual(self.c.terminals()["R1"][1], self.c.terminals()["R2"][0])
        self.c.remove(w)
        self.assertNotEqual(self.c.terminals()["R1"][1], self.c.terminals()["R2"][0])

    def test_B_parallel_and_value_geometry_stability(self):
        self.c.place("resistor", "A5", "A10", 10000)
        self.c.place("resistor", "C5", "C10", 4700)
        self.assertEqual(self.c.terminals()["R1"], self.c.terminals()["R2"])
        before = layout_schematic(self.c)
        self.assertEqual(len(before.symbols), 2)
        self.assertEqual(len(before.wires), 2)  # one bus at either end
        self.assertNotEqual(before.symbols[0][2], before.symbols[1][2])
        self.c.set_value("R2", 2200)
        self.assertEqual(layout_schematic(self.c), before)

    def test_C_redundant_rail_paths(self):
        w1 = self.c.place("jumper", "L+1", "R+1")
        self.assertTrue(self.same("L+30", "R+30"))
        w2 = self.c.place("jumper", "L+2", "R+2")
        self.c.remove(w1)
        self.assertTrue(self.same("L+1", "R+1"))
        self.assertFalse(self.same("L-1", "R-1"))
        self.assertFalse(self.same("L-1", "L+1"))
        self.c.remove(w2)
        self.assertFalse(self.same("L+1", "R+1"))

    def test_D_occupied_cancelled_place_and_move_short_delete(self):
        editor = Editor(self.c)
        editor.set_mode("resistor")
        editor.click_hole("A5", 10000)
        editor.cancel()
        self.assertEqual(self.c.components, {})
        editor.click_hole("A5", 10000)
        with self.assertRaises(ValueError):
            editor.click_hole("A5", 10000)
        self.assertEqual(editor.first, "A5")
        editor.click_hole("A10", 10000)
        original = self.c.components["R1"]
        self.c.place("resistor", "C5", "C10", 4700)
        editor.start_move("a")
        with self.assertRaises(ValueError):
            editor.click_hole("C5", 10000)
        self.assertEqual(self.c.components["R1"], original)
        self.assertIsNotNone(editor.moving)
        editor.cancel()
        self.assertEqual(self.c.components["R1"], original)
        self.c.move("R1", "b", "B5")
        a, b = self.c.terminals()["R1"]
        self.assertEqual(a, b)
        self.assertTrue(any("SHORTED" in n[2] for n in layout_schematic(self.c).notes))
        self.c.remove("R2")
        self.assertIn("R1", self.c.components)
        self.assertEqual(self.c.place("resistor", "D20", "D25", 1000), "R3")

    def test_no_indirect_resistor_path_merges_nets(self):
        self.c.place("resistor", "A1", "A2", 100)
        self.c.place("resistor", "B2", "B3", 100)
        self.assertFalse(self.same("A1", "A3"))
        self.assertEqual(len(set(self.c.nets().values())), 64)

    def test_move_jumper_rebuilds_and_all_failures_are_atomic(self):
        w = self.c.place("jumper", "A1", "F1")
        self.c.move(w, "b", "F2")
        self.assertFalse(self.same("A1", "F1"))
        self.assertTrue(self.same("A1", "F2"))
        for hole in ("A0", "K2", "A31", "L+0"):
            with self.assertRaises(ValueError):
                self.c.move(w, "a", hole)
        self.assertEqual(self.c.components[w].a, "A1")
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.c.place("resistor", "A3", "A4", value)
        self.assertEqual(self.c.place("resistor", "A3", "A4", 1), "R1")

    def test_configurable_rows_and_rail_break(self):
        self.c = Circuit(BoardLayout(rows=40, rail_breaks=(("L+", (15,)),)))
        self.assertFalse(self.same("L+15", "L+16"))
        self.assertTrue(self.same("R+15", "R+16"))
        self.assertEqual(self.c.layout.parse("J40"), ("J", 40))
        self.assertEqual(format_ohms(4700), "4.7 kΩ")

    def test_branch_junction_and_complex_cycle_label_fallback(self):
        for a, b in (("A5", "A10"), ("B5", "A15"), ("C5", "A20")):
            self.c.place("resistor", a, b, 1000)
        diagram = layout_schematic(self.c)
        self.assertTrue(any(n[3] for n in diagram.nodes))
        self.c.place("resistor", "B10", "B15", 1000)
        diagram = layout_schematic(self.c)
        self.assertEqual(len(diagram.symbols), 4)
        self.assertIn("equal labels", diagram.notes[0][2])
        self.assertEqual(diagram.wires, [])

    def test_rendered_wires_never_merge_different_model_nets(self):
        examples = [
            [(5, 10), (10, 15)],
            [(5, 10), (5, 10), (10, 15)],
            [(5, 10), (5, 15), (5, 20)],
            [(5, 10), (5, 10), (5, 15), (5, 20)],
            [(5, 10), (10, 15), (15, 5)],
            [(5, 5), (5, 10), (20, 25)],
        ]
        for edges in examples:
            c = Circuit()
            used = {}
            for a, b in edges:
                ends = []
                for row in (a, b):
                    index = used.get(row, 0)
                    ends.append("ABCDE"[index] + str(row))
                    used[row] = index + 1
                c.place("resistor", *ends, 1000)
            d = layout_schematic(c)
            ports = {}
            for ref, x, y, a, b in d.symbols:
                self.assertEqual({a, b}, set(c.terminals()[ref]))
                for p, net in (((x, y), a), ((x+260, y), b)):
                    ports.setdefault(p, set()).add(net)
            # Every drawn conductor must contain terminals of only one model net.
            for x1, y1, x2, y2 in d.wires:
                touched = set()
                for (x, y), nets in ports.items():
                    if min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
                        touched |= nets
                self.assertLessEqual(len(touched), 1, (edges, touched))
            self.assertTrue(all(len(nets) == 1 for nets in ports.values()))


if __name__ == "__main__":
    unittest.main()
