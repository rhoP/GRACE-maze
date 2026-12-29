"""When does not knowing cost nothing, if steps have chance? Exact answers for a finite set of unknowns (docs/maps.md, section 3).

``step(x, a, u)`` gives a list of (probability, next state, signal); an end x pays ``pay(x, u) >= 0`` (None if x is no end). A run that never
ends pays 0. v[u][x] = the best expected payoff from x if u is known.

THE CHANGED WORLD of u: P~(y, o | x, a) = P(y, o | x, a) v[u][y] / v[u][x]; what is missing to 1 is the chance to be LOST there. For every
strategy s:   expected payoff under u  =  v[u][x0] * (chance to reach an end in the changed world of u).
So not knowing u costs
  nothing                  exactly if some strategy reaches an end in all changed worlds with probability 1            ("almost")
  as little as one likes   exactly if for every e > 0 some strategy does so with probability 1 - e in all of them      ("limit")
Both questions are known ones for several worlds at once: Raskin and Sankur 2014; van der Vegt, Jansen, Junges 2023; Chatterjee, Doyen,
Raskin, Sankur, ICALP 2025, whose Algorithm 1 ``limit`` follows. With one world, or if every run is bounded, the two are the same.
"""

from __future__ import annotations

from collections import defaultdict

EPS = 1e-9


class Worlds:
    def __init__(self, x0, U, acts, step, pay, tol=1e-14, sweeps=200_000):
        self.x0, self.acts, self.end = x0, {}, set()
        P, todo = {}, [x0]  # P[x][a][u] = {(y, signal): probability}
        while todo:
            x = todo.pop()
            if x in P or x in self.end:
                continue
            if any(pay(x, u) is not None for u in U):
                self.end.add(x)
                continue
            P[x], self.acts[x] = {}, list(acts(x))
            for a in self.acts[x]:
                P[x][a] = {}
                for u in U:
                    d = defaultdict(float)
                    for p, y, o in step(x, a, u):
                        if p > 0:
                            d[y, o] += p
                            todo.append(y)
                    P[x][a][u] = dict(d)
        self.P, self.v = P, {}
        for u in U:
            v = {x: 0.0 for x in P} | {x: float(pay(x, u)) for x in self.end}
            for _ in range(sweeps):  # from below: the limit is the best payoff of runs that end
                gain = 0.0
                for x in P:
                    q = max((sum(p * v[y] for (y, _), p in P[x][a][u].items()) for a in P[x]), default=0.0)
                    gain, v[x] = max(gain, q - v[x]), max(q, v[x])
                if gain < tol:
                    break
            self.v[u] = v
        self.U = frozenset(u for u in U if self.v[u][x0] > EPS)  # whoever can get nothing loses nothing
        self.T, self.lost = {}, {}  # the changed worlds
        for x in P:
            for a in P[x]:
                for u in self.U:
                    vx = self.v[u][x]
                    if vx > EPS:
                        t = {k: p * self.v[u][k[0]] / vx for k, p in P[x][a][u].items() if self.v[u][k[0]] > EPS}
                        self.T[x, a, u], self.lost[x, a, u] = t, max(0.0, 1 - sum(t.values()))
        self.memo = {}

    # ---- one set B of unknowns that are still possible --------------------------------------------------------------------------------------
    def arcs(self, B, win):
        """x -> [(a, [(y, those of B under which this outcome is possible)])], without the steps under which somebody in B loses at once or
        after which the rest cannot win. ``y`` None: won (an end, or fewer unknowns and winning for them)."""
        out = {}
        for x in self.P:
            if any(self.v[u][x] <= EPS for u in B):
                continue
            out[x] = []
            for a in self.acts[x]:
                if any(self.lost[x, a, u] > EPS for u in B):
                    continue
                who = defaultdict(set)
                for u in B:
                    for k in self.T[x, a, u]:
                        who[k].add(u)
                o, good = [], True
                for (y, _), K in who.items():
                    if y in self.end or (len(K) < len(B) and y in win(frozenset(K))):
                        o.append((None, K))
                    elif len(K) < len(B):
                        good = False
                    else:
                        o.append((y, K))
                if good:
                    out[x].append((a, o))
        return out

    @staticmethod
    def surely(arcs, B, goal, inside=None):
        """States from which one strategy wins or reaches ``goal`` with probability 1 under every u in B (all steps stay in ``inside``)."""
        W = set(arcs) if inside is None else set(arcs) & inside
        W |= goal & set(arcs)
        while True:
            ok = {x: [o for _, o in arcs[x] if all(y is None or y in W for y, _ in o)] for x in W}
            keep = set(W)
            for u in B:
                reach, grew = set(goal & W), True
                while grew:
                    grew = False
                    for x in W - reach:
                        if any(u in K and (y is None or y in reach) for o in ok[x] for y, K in o):
                            reach.add(x)
                            grew = True
                keep &= reach
            if keep == W:
                return W
            W = keep

    def almost(self, B):
        if ("almost", B) not in self.memo:
            self.memo["almost", B] = self.surely(self.arcs(B, self.almost), B, set())
        return self.memo["almost", B]

    def corners(self, arcs):
        """Largest sets of states in which the robot can stay for ever and reach each from each: [(states, {x: steps})]."""
        todo, out = [set(arcs)], []
        while todo:
            S = todo.pop()
            while True:
                A = {x: [(a, o) for a, o in arcs[x] if all(y in S for y, _ in o)] for x in S}
                if all(A.values()):
                    break
                S = {x for x in S if A[x]}
            if not S:
                continue
            nb = {x: {y for _, o in A[x] for y, _ in o} for x in S}
            back = defaultdict(set)
            for x in S:
                for y in nb[x]:
                    back[y].add(x)
            x = next(iter(S))
            comp = self.flood(x, nb) & self.flood(x, back)
            if comp == S:
                out.append((S, A))
            else:
                todo += [comp, S - comp]
        return out

    @staticmethod
    def flood(x, nb):
        seen, todo = {x}, [x]
        while todo:
            for y in nb[todo.pop()]:
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        return seen

    def limit(self, B):
        if len(B) == 1:
            return self.almost(B)
        if ("limit", B) in self.memo:
            return self.memo["limit", B]
        arcs, goal = self.arcs(B, self.limit), set()
        for S, A in self.corners(arcs):  # stay and measure as long as you like
            same = defaultdict(set)
            for u in B:
                same[tuple(tuple(sorted((repr(k), round(p, 9)) for k, p in self.T[x, a, u].items())) for x in S for a, _ in A[x])].add(u)
            if len(same) > 1 and all(S <= self.limit(frozenset(K)) for K in same.values()):
                goal |= S
        extra = set()
        for e in B:  # stay where e would win for sure; if nothing happens for long, it was not e
            safe = self.limit(B - {e}) | goal
            extra |= self.surely(arcs, {e}, goal, inside=safe)
        self.memo["limit", B] = self.surely(arcs, B, goal | extra)
        return self.memo["limit", B]

    def free(self):
        """(costs nothing, costs as little as one likes)"""
        return not self.U or self.x0 in self.almost(self.U), not self.U or self.x0 in self.limit(self.U)


__all__ = ["Worlds"]
