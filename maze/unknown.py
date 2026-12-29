"""When does not knowing cost nothing? Exact answer for a finite set of unknowns (docs/maps.md, theorem).

Under each unknown u (a wish, a hidden condition, a rule, a simulator) the world is deterministic: ``step(x, a, u)`` gives
the next state and a signal that the robot sees; an end x pays ``pay(x, u)`` (None if x is no end). B = the unknowns that
fit everything seen so far. best[u][x] = the best end that can be reached from x if u is known.

(x, B) is FREE if some strategy ends under every u in B and takes only steps that keep best[u] for all u still possible.
Theorem: if best[u] > 0 at the start for all u, the best expected payoff without knowing u equals the one with knowing it
exactly if the start is FREE. FREE is a least fixed point and does not contain the odds ``mu``.
"""

from __future__ import annotations


def best_ends(x0, B, acts, step, pay):
    """best[u][x] on the states reachable from x0 under u (0 if no end can be reached)."""
    best = {}
    for u in B:
        nxt, todo = {}, [x0]
        while todo:
            x = todo.pop()
            if x in nxt:
                continue
            nxt[x] = [] if pay(x, u) is not None else [step(x, a, u)[0] for a in acts(x)]
            todo.extend(nxt[x])
        b = {x: pay(x, u) or 0.0 for x in nxt}
        change = True
        while change:
            change = False
            for x in reversed(nxt):
                v = max((b[y] for y in nxt[x]), default=b[x])
                if v > b[x]:
                    b[x], change = v, True
        best[u] = b
    return best


def solve(x0, B0, acts, step, pay, mu, best=None, cap=200_000):
    """(value without knowing u, weighted by mu and not normalised; FREE; best). None if more than ``cap`` nodes."""
    B0 = tuple(B0)
    best = best_ends(x0, B0, acts, step, pay) if best is None else best
    arcs, order, seen = {}, [], {(x0, B0)}
    todo = [(x0, B0)]
    V, free = {}, {}
    while todo:
        x, B = node = todo.pop()
        order.append(node)
        end = pay(x, B[0]) is not None
        V[node], free[node] = sum(mu[u] * pay(x, u) for u in B) if end else 0.0, end
        if end:
            continue
        arcs[node] = []
        for a in acts(x):
            cells = {}
            for u in B:
                cells.setdefault(step(x, a, u), []).append(u)
            kids = [(y, tuple(c)) for (y, _), c in cells.items()]
            keep = all(abs(best[u][y] - best[u][x]) < 1e-12 for y, c in kids for u in c)
            arcs[node].append((kids, keep))
            for k in kids:
                if k not in seen:
                    seen.add(k)
                    todo.append(k)
        if len(seen) > cap:
            return None
    order = [n for n in reversed(order) if n in arcs]
    change = True
    while change:
        change = False
        for n in order:
            v = max((sum(V[k] for k in kids) for kids, _ in arcs[n]), default=0.0)
            f = free[n] or any(keep and all(free[k] for k in kids) for kids, keep in arcs[n])
            if v > V[n] + 1e-12 or f != free[n]:
                V[n], free[n], change = max(v, V[n]), f, True
    return V[x0, B0], free[x0, B0], best


__all__ = ["solve", "best_ends"]
