"""Counts on the rollouts of ``scripts/maps.py run`` (docs/maps.md §4).

    PYTHONPATH=. python scripts/maps_count.py            # every file in runs/maps/, one block per course and range
"""

from __future__ import annotations

import collections
import glob
import pickle
import sys

import numpy as np

from maze import abstract as A
from maze.levels import RANKS, payoff
from maze.unknown import solve
from maze.vary import DEAD, after, place

GIVE_UP, EPS = ("give up",), 0.01  # stopping is always possible and pays a little; a lost robot pays 0


class World:
    """One level: an unknown u is a map (its outcomes at all places); ``w[u]`` is its share among the simulators."""

    def __init__(self, r, n_sim):
        self.spec, self.p = r["spec"], payoff(r["rank"])
        self.row = {q: i for i, q in enumerate(r["keys"])}
        cols = list(zip(*r["outs"]))
        self.orig, sims = cols[0], cols[1:1 + n_sim]
        self.robots, self.wide = cols[1 + n_sim:1 + n_sim + 200], cols[1 + n_sim + 200:]
        self.odd = list(zip(*r["odd"]))
        cnt = collections.Counter(sims)
        self.maps = list(cnt)
        self.w = np.array([cnt[m] for m in self.maps]) / n_sim
        self.x0 = A.start(self.spec)
        self.memo = {}

    def acts(self, x):
        return A.options(self.spec, x) + [GIVE_UP]

    def move(self, x, a, m):
        """Next state and outcome under map m (a tuple of outcomes)."""
        if a == GIVE_UP:
            return GIVE_UP, 0
        out = m[self.row[place(self.spec, x, a)]]
        return (DEAD if out == DEAD else after(self.spec, x, out)), out

    def step(self, x, a, u):
        k = (x, a, u)
        if k not in self.memo:
            self.memo[k] = self.move(x, a, self.maps[u])
        return self.memo[k]

    def pay(self, x, u=None):
        if x == GIVE_UP:
            return EPS
        if x == DEAD:
            return 0.0
        return float(self.p[x[A.END]]) if x[A.END] >= 0 else None

    def solve(self, B, best=None):
        return solve(self.x0, B, self.acts, self.step, self.pay, self.w, best)

    def faces(self, u):
        """The results still reachable, for every abstract state that some map reaches."""
        if not hasattr(self, "states"):
            self.states, todo = {self.x0}, [self.x0]
            while todo:
                x = todo.pop()
                for a in self.acts(x) if self.pay(x) is None else []:
                    for v in range(len(self.maps)):
                        y = self.step(x, a, v)[0]
                        if y not in self.states:
                            self.states.add(y)
                            todo.append(y)
            self.states = sorted(self.states, key=str)
        f = {x: frozenset([x[A.END]]) if len(x) > 1 and x[A.END] >= 0 else frozenset() for x in self.states}
        change = True
        while change:
            change = False
            for x in self.states:
                if self.pay(x) is None:
                    g = f[x].union(*[f[self.step(x, a, u)[0]] for a in self.acts(x)])
                    if g != f[x]:
                        f[x], change = g, True
        return tuple(f[x] for x in self.states)

    def trust_original(self, m):
        """Payoff of a robot that plans on the original simulator's map, corrects it after every surprise, and plans again."""
        seen, x = {}, self.x0
        for _ in range(200):
            if self.pay(x) is not None:
                return self.pay(x)
            prev, queue, ends = {x: None}, collections.deque([x]), {}
            while queue:  # shortest way to every result on the map believed now
                y = queue.popleft()
                if self.pay(y) is not None:
                    ends.setdefault(self.pay(y), y)
                    continue
                for a in A.options(self.spec, y):
                    q = place(self.spec, y, a)
                    out = seen.get(q, self.orig[self.row[q]])
                    z = DEAD if out == DEAD else after(self.spec, y, out)
                    if z not in prev:
                        prev[z] = (y, a)
                        queue.append(z)
            if not ends or max(ends) < EPS:
                return EPS
            y = ends[max(ends)]
            while prev[y][0] != x:
                y = prev[y][0]
            a = prev[y][1]
            x2, out = self.move(x, a, m)
            seen[place(self.spec, x, a)] = out
            x = x2
        return EPS

    def next_try(self, B):
        """The place that splits the maps in B best (most entropy); None if they agree everywhere."""
        best, arg = 1e-9, None
        for i in range(len(self.row)):
            c = collections.Counter()
            for u in B:
                c[self.maps[u][i]] += self.w[u]
            q = np.array(list(c.values())) / sum(c.values())
            h = -(q * np.log(q)).sum()
            if h > best + 1e-12:
                best, arg = h, i
        return arg

    def tries(self, m, stop_when_free, memo):
        """Tries until one map is left (or until not knowing is free); the maps left; the places tried."""
        B, done = tuple(range(len(self.maps))), []
        while B:
            if stop_when_free:
                if B not in memo:
                    memo[B] = self.solve(B)[1]
                if memo[B]:
                    break
            i = self.next_try(B)
            if i is None:
                break
            done.append(i)
            B = tuple(u for u in B if self.maps[u][i] == m[i])
        return len(done), B, done


def in_order(W):
    """Can the maps be ordered from the weakest to the strongest robot (nested sets of places that go as intended)?"""
    def works(m):
        good = set()
        for q, i in W.row.items():
            room, o, d, f, g = q
            s = (room, 1, d, f, g, -1)
            if m[i] != DEAD and after(W.spec, s, m[i]) == A.succ(W.spec, s, o):
                good.add(i)
        return good
    sets = sorted((works(m) for m in W.maps), key=len)
    return all(a <= b for a, b in zip(sets, sets[1:]))


def level(r, n_sim, rng):
    W = World(r, n_sim)
    n, allB = len(W.maps), tuple(range(len(W.maps)))
    res = W.solve(allB)
    assert res is not None, "too many belief states"
    V, free, best = res
    known = sum(W.w[u] * best[u][W.x0] for u in allB)
    out = dict(places=len(W.row), differ=sum(len({m[i] for m in W.maps}) > 1 for i in range(len(W.row))), maps=n,
               matter=len({W.faces(u) for u in allB}), free=free, bad=(abs(V - known) < 1e-9) != free, unavoidable=max(known - V, 0.0) if known - V > 1e-9 else 0.0,
               trust=sum(W.w[u] * (best[u][W.x0] - W.trust_original(W.maps[u])) for u in allB), again=np.mean(r["again"]), chain=in_order(W),
               dead=np.mean([o == DEAD for m in W.robots for o in m]))
    out["every"] = every = []  # all six rankings of the three goals, not only the level's own
    for rank in RANKS if n > 1 else []:
        W.p = payoff(rank)
        v, f, b = W.solve(allB)
        k = sum(W.w[u] * b[u][W.x0] for u in allB)
        lose = [b[u][W.x0] - W.trust_original(W.maps[u]) for u in allB]
        few = np.mean([W.tries(m, True, W.__dict__.setdefault(("memo", rank), {}))[0] for m in W.maps]) if not f else 0.0
        every.append((f, k - v, sum(W.w[u] * x for u, x in enumerate(lose)), sum(W.w[u] for u, x in enumerate(lose) if x > 1e-9), few))
    W.p = payoff(r["rank"])
    ids, memo = {m: u for u, m in enumerate(W.maps)}, {}
    inside = [m for m in W.robots if m in ids]
    out["unseen"] = 1 - len(inside) / len(W.robots)
    t = {m: (W.tries(m, False, memo)[0], W.tries(m, True, memo)[0]) for m in set(inside)}
    out["tries"], out["tries_free"] = np.mean([t[m] for m in inside], 0) if inside else (np.nan, np.nan)
    out["tries_max"] = max((v[0] for v in t.values()), default=np.nan)
    # robots whose flaps are not as in the data sheet
    odd = [m for m in W.odd if m not in ids]
    out["odd"], note = len(odd) / len(W.odd), []
    shift = np.array([[a != b for a, b in zip(m, W.orig)] for m in W.wide])  # where numbers outside the range change the outcome
    for m in odd:
        _, B, done = W.tries(m, False, memo)
        if not B:
            note.append((1, 1, 1))
            continue
        left = [i for i in range(len(W.row)) if i not in done]
        guess = W.maps[B[0]]
        rnd = rng.choice(left, min(5, len(left)), replace=False)
        lim = sorted(left, key=lambda i: -shift[:, i].mean())[:5]
        note.append((0, any(m[i] != guess[i] for i in rnd), any(m[i] != guess[i] for i in lim)))
    out["noticed"] = note
    return out


def main():
    groups = collections.defaultdict(list)
    for fn in sorted(glob.glob("runs/maps/*.pkl")):
        with open(fn, "rb") as fh:
            d = pickle.load(fh)
        rng = np.random.default_rng(0)
        for r in d["res"]:
            groups[d["stiff"], d["f"]].append(dict(level(r, d["n_sim"], rng), split=d["split"], level=r["level"]))
    for (stiff, f), rows in sorted(groups.items()):
        g = lambda k: np.array([x[k] for x in rows], float)  # noqa: E731
        print(f"\n{'stiff flaps' if stiff else 'the maze as it is'}, numbers within a factor of {f:g}: {len(rows)} levels")
        print(f"  places per level {g('places').mean():.0f}; places where simulators differ {g('differ').mean():.1f}")
        print(f"  maps: one map in {(g('maps') == 1).sum()} levels; median {np.median(g('maps')):.0f}, mean {g('maps').mean():.1f}, most {g('maps').max():.0f}; "
              f"maps that differ in what can still be reached: mean {g('matter').mean():.1f}, most {g('matter').max():.0f}")
        print(f"  maps ordered from weakest to strongest robot in {g('chain').sum():.0f} levels; tries that end in a pit: {g('dead').mean():.2%}")
        print(f"  fresh robots whose map no simulator has: {g('unseen').mean():.2%}; outcome changes if the start is off by up to 0.1: {g('again').mean():.2%}")
        print(f"  tries until the map is known: mean {np.nanmean(g('tries')):.2f}, most {np.nanmax(g('tries_max')):.0f}; until not knowing is free: mean {np.nanmean(g('tries_free')):.2f}")
        print(f"  not knowing the simulator is free in {g('free').sum():.0f} levels; value and FREE disagree in {g('bad').sum():.0f}")
        many = g("maps") > 1
        if many.any():
            print(f"  levels with more than one map ({many.sum()}): free in {(g('free')[many]).sum():.0f}; loss of trusting the original simulator {g('trust')[many].mean():.3f}, "
                  f"in {(g('trust') > 1e-9).sum()} levels; loss that no strategy avoids {g('unavoidable')[many].mean():.3f}, in {(g('unavoidable') > 1e-9).sum()} levels")
        ev = np.array([e for x in rows for e in x["every"]], float)
        if len(ev):
            no = ev[:, 0] == 0
            print(f"  the same levels under all six rankings ({len(ev)} cases): free in {ev[:, 0].sum():.0f}; trusting the original simulator loses in {(ev[:, 2] > 1e-9).sum()} cases, "
                  f"there {ev[ev[:, 2] > 1e-9, 2].mean() if (ev[:, 2] > 1e-9).any() else 0:.3f} on average and for {ev[ev[:, 2] > 1e-9, 3].mean() if (ev[:, 2] > 1e-9).any() else 0:.0%} of the robots")
            if no.any():
                print(f"    not free in {no.sum()}: no strategy avoids a loss of {ev[no, 1].mean():.3f}; tries until not knowing is free: {ev[no, 4].mean():.1f}")
        note = np.array([n for x in rows for n in x["noticed"]], float)
        if len(note):
            print(f"  flaps up to 30% off the data sheet: no simulator has the robot's map for {g('odd').mean():.1%} of the robots; noticed by the tries that find the map in "
                  f"{note[:, 0].mean():.0%}, with 5 more at random in {note[:, 1].mean():.0%}, with 5 more where wider numbers change the outcome in {note[:, 2].mean():.0%}")
        if "-v" in sys.argv:
            for x in rows:
                print("   ", {k: (round(float(v), 3) if not isinstance(v, (str, bool)) else v) for k, v in x.items() if k not in ("noticed", "every")})


if __name__ == "__main__":
    main()
