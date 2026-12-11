"""Topology-only RLC layout. No physical coordinates, types or values affect geometry.

Simple paths (including parallel edge bundles) and stars get wired diagrams.
General graphs use separated labelled terminals, avoiding ambiguous crossings.
"""
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Diagram:
    symbols: list = field(default_factory=list)  # ref, x, y, left net, right net
    wires: list = field(default_factory=list)  # x1,y1,x2,y2
    nodes: list = field(default_factory=list)  # x,y,net, junction
    notes: list = field(default_factory=list)  # x,y,text


def layout_schematic(circuit):
    result = Diagram()
    terminals = circuit.terminals()
    adjacency = defaultdict(set)
    for a, b in terminals.values():
        adjacency[a].add(b)
        adjacency[b].add(a)
    remaining = set(adjacency)
    top = 60
    while remaining:
        seed = min(remaining)
        group, todo = set(), [seed]
        while todo:
            n = todo.pop()
            if n not in group:
                group.add(n)
                todo.extend(adjacency[n] - group)
        remaining -= group
        refs = [r for r, (a, _) in terminals.items() if a in group]
        neighbours = {n: adjacency[n] - {n} for n in group}
        loops = any(a == b for r, (a, b) in terminals.items() if r in refs)
        edges = sum(map(len, neighbours.values())) // 2
        is_tree = edges == len(group) - 1
        if not loops and is_tree and max(map(len, neighbours.values())) <= 2:
            start = min(n for n in group if len(neighbours[n]) == 1)
            order, previous, current = [], None, start
            while current is not None:
                order.append(current)
                nxt = neighbours[current] - {previous}
                previous, current = current, next(iter(nxt), None)
            max_branches = 1
            incidence = defaultdict(list)
            for i, (a, b) in enumerate(zip(order, order[1:])):
                bundle = [r for r in refs if set(terminals[r]) == {a, b}]
                max_branches = max(max_branches, len(bundle))
                for j, ref in enumerate(bundle):
                    x, y = 60 + i * 260, top + j * 100
                    result.symbols.append((ref, x, y, a, b))
                    incidence[a].append((x, y))
                    incidence[b].append((x + 260, y))
            for n, points in incidence.items():
                x = points[0][0]
                ys = sorted({p[1] for p in points})
                if len(ys) > 1:
                    result.wires.append((x, ys[0], x, ys[-1]))
                for y in ys:
                    # Each symbol endpoint plus the up/down bus segments.
                    degree = points.count((x, y)) + (y > ys[0]) + (y < ys[-1])
                    result.nodes.append((x, y, n if y == ys[-1] else "", degree > 2))
            top += max_branches * 100 + 70
        elif not loops and is_tree and len(refs) == edges and any(len(v) == len(group) - 1 for v in neighbours.values()):
            center = max(sorted(group), key=lambda n: len(neighbours[n]))
            for i, ref in enumerate(refs):
                a, b = terminals[ref]
                leaf = b if a == center else a
                y = top + i * 100
                result.symbols.append((ref, 60, y, center, leaf))
                result.nodes.append((320, y, leaf, False))
                result.nodes.append((60, y, center if i == len(refs)-1 else "", 0 < i < len(refs)-1))
            result.wires.append((60, top, 60, top + (len(refs)-1)*100))
            top += len(refs)*100 + 70
        else:
            result.notes.append((40, top-35, "Labelled nets: equal labels are electrically connected"))
            top += 55
            for ref in refs:
                a, b = terminals[ref]
                result.symbols.append((ref, 60, top, a, b))
                result.nodes.extend(((60, top, a, False), (320, top, b, False)))
                if a == b:
                    result.wires.extend(((60, top, 60, top+42), (60, top+42, 320, top+42), (320, top+42, 320, top)))
                    result.notes.append((115, top+45, "SHORTED · same net"))
                top += 130
            top += 50
    return result
