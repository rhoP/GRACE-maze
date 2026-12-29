"""Checks of the theorem with chance (``maze/chance.py``, docs/maps.md section 3) on random worlds, against calculations that do not use it.

  C1  payoff under u = v_u(start) * chance to reach an end in the changed world (random strategies, linear equations)
  C2  without chance the answer is that of ``maze/unknown.py``
  C3  "costs nothing": every strategy with memory (state, B) is tried out
  C4  "costs as little as one likes": the best pairs (payoff under u = 0, payoff under u = 1) after 25 to 800 steps
  C5  bounded runs: the two are the same, and equal to "best average payoff = average of the best payoffs"
  C6  a map that holds up to a chance d per try: a plan without loss on the map loses at most (tries of the best + own tries) * d * largest payoff

    PYTHONPATH=. python scripts/free_chance.py [processes, default 4]        (about a minute; the parts run side by side)
"""

from __future__ import annotations

import itertools
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from maze.chance import Worlds
from maze.unknown import solve as fixed

rng = np.random.default_rng(0)


def world(U, n, A, chance=0.6, differ=0.5, forward=False):
    """n inner states, two ends and a dead end that pays 0; probabilities in quarters."""
    ends = [n, n + 1, n + 2]
    d = {}
    for x in range(n):
        for a in range(A):
            low = x + 1 if forward else 0
            to = rng.integers(low, n + 3, 2)
            p = float(rng.integers(1, 4)) / 4 if rng.random() < chance else 1.0
            for u in range(U):
                t, q = to, p
                if rng.random() < differ:
                    if rng.random() < 0.5:
                        t = rng.integers(low, n + 3, 2)
                    if rng.random() < 0.7 and chance:
                        q = float(rng.integers(0, 5)) / 4
                d[x, a, u] = [(q, int(t[0]), 0), (1 - q, int(t[1]), 0)]
    R = {(e, u): 0.0 if e == n + 2 else float(rng.choice([0.5, 1.0])) for e in ends for u in range(U)}
    return d, R, (lambda x: range(A)), (lambda x, a, u: d[x, a, u]), (lambda x, u: R.get((x, u)))


def chain(P, start, target, n):
    """Chance to hit ``target`` (values) from ``start`` in a chain given as {node: {node: p}}."""
    val = dict(target)
    nodes = [x for x in P if x not in val]
    can = set(k for k, v in val.items() if v > 0)
    grew = True
    while grew:
        grew = False
        for x in nodes:
            if x not in can and any(y in can for y in P[x]):
                can.add(x)
                grew = True
    nodes = [x for x in nodes if x in can]
    if start in val:
        return val[start]
    if start not in can:
        return 0.0
    ix = {x: i for i, x in enumerate(nodes)}
    M, b = np.eye(len(nodes)), np.zeros(len(nodes))
    for x in nodes:
        for y, p in P[x].items():
            if y in ix:
                M[ix[x], ix[y]] -= p
            else:
                b[ix[x]] += p * val.get(y, 0.0)
    return float(np.linalg.solve(M, b)[ix[start]])


def c1():
    worst = n1 = 0
    while n1 < 3000:
        U, n, A = 2, int(rng.integers(2, 6)), 2
        d, R, acts, step, pay = world(U, n, A)
        W = Worlds(0, range(U), acts, step, pay)
        s = rng.dirichlet(np.ones(A), n)
        for u in W.U:
            real, changed = {}, {}
            for x in W.P:
                r, c = defaultdict(float), defaultdict(float)
                for a in range(A):
                    for (y, _), p in W.P[x][a][u].items():
                        r[y] += s[x, a] * p
                    if W.v[u][x] > 1e-9:
                        for (y, _), p in W.T[x, a, u].items():
                            c[y] += s[x, a] * p
                real[x], changed[x] = r, c
            J = chain(real, 0, {e: R[e, u] for e in W.end}, n)
            Q = chain(changed, 0, {e: 1.0 for e in W.end}, n)
            worst, n1 = max(worst, abs(J - W.v[u][0] * Q)), n1 + 1
    print(f"C1  {n1} random strategies: largest difference between payoff and best payoff x chance in the changed world {worst:.0e}")


def c2():
    n2 = bad = yes = 0
    while n2 < 3000:
        U, n, A = int(rng.integers(2, 5)), int(rng.integers(2, 6)), 2
        d, R, acts, step, pay = world(U, n, A, chance=0)
        W = Worlds(0, range(U), acts, step, pay)
        if len(W.U) < U:
            continue
        f = fixed(0, range(U), acts, lambda x, a, u: (step(x, a, u)[0][1], 0), pay, [1 / U] * U)[1]
        g = W.free()
        n2, bad, yes = n2 + 1, bad + (g != (f, f)), yes + f
    print(f"C2  {n2} worlds without chance, 2 to 4 unknowns: differs from the old solver {bad} times (free in {yes / n2:.0%})")


def by_hand(W):
    """Does some strategy with memory (x, B), any set of steps at each node, end surely and without loss under every u?"""
    nodes, todo, kids = {}, [(0, W.U)], {}
    while todo:
        x, B = node = todo.pop()
        if node in nodes:
            continue
        nodes[node] = len(nodes)
        for a in W.acts[x]:
            who = defaultdict(set)
            for u in B:
                for k in W.T[x, a, u]:
                    who[k].add(u)
            kids[node, a] = [((y, frozenset(K)), K) for (y, _), K in who.items()]
            todo += [k for k, _ in kids[node, a] if k[0] not in W.end]
    if len(nodes) > 7:
        return None
    sets = [[c for r in range(1, len(W.acts[x]) + 1) for c in itertools.combinations(W.acts[x], r)] for x, _ in nodes]
    for pick in itertools.product(*sets):
        use = dict(zip(nodes, pick))
        good = True
        for u in W.U:
            seen, todo, back = set(), [(0, W.U)], defaultdict(set)
            while todo and good:
                node = todo.pop()
                if node in seen or node[0] in W.end:
                    continue
                seen.add(node)
                for a in use[node]:
                    good &= W.lost[node[0], a, u] < 1e-9
                    for k, K in kids[node, a]:
                        if u in K:
                            back["end" if k[0] in W.end else k].add(node)
                            todo.append(k)
            good = good and seen <= W.flood("end", back)
            if not good:
                break
        if good:
            return True
    return False


def c3():
    n3 = bad = yes = 0
    while n3 < 1500:
        U = int(rng.integers(2, 4))
        d, R, acts, step, pay = world(U, int(rng.integers(2, 5)), 2)
        W = Worlds(0, range(U), acts, step, pay)
        if len(W.U) < 2:
            continue
        h = by_hand(W)
        if h is None:
            continue
        n3, bad, yes = n3 + 1, bad + (h != W.free()[0]), yes + h
    print(f"C3  {n3} worlds with chance, 2 or 3 unknowns: 'costs nothing' differs from trying all strategies {bad} times (yes in {yes / n3:.0%})")


# ---- C4: for two unknowns keep, for many weights, the best pair of payoffs; every kept pair can be reached ----------------------------------
ODDS = np.logspace(-9, 9, 73)
DIR = np.stack([ODDS / (1 + ODDS), 1 / (1 + ODDS)], 1)


def loss_after(W, R, H):
    """Smallest over the kept strategies of the larger of the two relative losses, after H[0] < H[1] < ... steps."""
    G = {x: np.zeros((1, 2)) for x in W.P} | {e: np.array([[R[e, 0], R[e, 1]]]) for e in W.end}
    out = []
    for h in range(1, max(H) + 1):
        new = {}
        for x in W.P:
            best, val = np.zeros((len(DIR), 2)), np.full(len(DIR), -1.0)
            for a in W.acts[x]:
                tot = np.zeros((len(DIR), 2))
                for y, o in set(W.P[x][a][0]) | set(W.P[x][a][1]):
                    p = np.array([W.P[x][a][u].get((y, o), 0.0) for u in (0, 1)])
                    g = G[y] * p
                    tot += g[np.argmax(DIR @ g.T, 1)]
                v = (DIR * tot).sum(1)
                up = v > val
                best[up], val[up] = tot[up], v[up]
            new[x] = np.unique(best.round(15), axis=0)
        G.update(new)
        if h in H:
            out.append(float((1 - G[0] / [W.v[0][0], W.v[1][0]]).max(1).min()))
    return out


H = [25, 100, 400, 800]


def c4():
    tab, odd = Counter(), []
    while sum(tab.values()) < 250:
        d, R, acts, step, pay = world(2, int(rng.integers(2, 5)), 2, chance=0.8)
        W = Worlds(0, range(2), acts, step, pay)
        if len(W.U) < 2:
            continue
        f = W.free()
        L = loss_after(W, R, H)
        tab[f, L[-1] < 1e-4] += 1
        if f[1] != (L[-1] < 1e-4):
            odd.append((f, [round(v, 5) for v in L]))
    return tab, odd


# ---- C5: runs that only go forward; the average is found over whole histories ----------------------------------------------------------------
def average(W, R, x, w):
    """Best average payoff from x with weights w (chance of u and of what was seen, together)."""
    if x in W.end:
        return sum(p * R[x, u] for u, p in w.items())
    best = 0.0
    for a in W.acts[x]:
        seen = defaultdict(dict)
        for u, q in w.items():
            for k, p in W.P[x][a][u].items():
                seen[k][u] = q * p
        best = max(best, sum(average(W, R, k[0], z) for k, z in seen.items()))
    return best


def c5():
    n5 = bad = yes = 0
    while n5 < 3000:
        U = int(rng.integers(2, 5))
        d, R, acts, step, pay = world(U, int(rng.integers(2, 6)), 2, forward=True)
        W = Worlds(0, range(U), acts, step, pay)
        if len(W.U) < 2:
            continue
        mu = dict(enumerate(rng.dirichlet(np.ones(U)) * 0.9 + 0.1 / U))
        e = abs(average(W, R, 0, mu) - sum(mu[u] * W.v[u][0] for u in range(U))) < 1e-9
        n5, bad, yes = n5 + 1, bad + (W.free() != (e, e)), yes + e
    print(f"C5  {n5} worlds with bounded runs, 2 to 4 unknowns: 'equal averages' differs from 'nothing' or from 'as little as one likes' {bad} times (equal in {yes / n5:.0%})")


def c6():
    n6 = viol = 0
    tight = 0.0
    while n6 < 2000:
        n, A, dd = int(rng.integers(2, 6)), 2, float(rng.choice([0.01, 0.05, 0.1]))
        d, R, acts, step, pay = world(1, n, A, chance=0, forward=True)
        W = Worlds(0, range(1), acts, step, pay)
        if not W.U:
            continue
        plan = {x: max(range(A), key=lambda a: W.v[0].get(d[x, a, 0][0][1], 0.0)) for x in range(n)}
        e = {k: [(1 - dd, *v[0][1:]), (dd, int(rng.integers(k[0] + 1, n + 3)), 0)] for k, v in d.items()}
        Z = Worlds(0, range(1), acts, lambda x, a, u: e[x, a, u], pay)
        J, x, k = {q: R.get((q, 0), 0.0) for q in range(n + 3)}, 0, 0
        for q in reversed(range(n)):
            J[q] = sum(p * J[y] for p, y, _ in e[q, plan[q], 0])
        while x < n:
            x, k = d[x, plan[x], 0][0][1], k + 1
        loss, bound = Z.v[0][0] - J[0], (n + k) * dd * max(R.values())
        n6, viol, tight = n6 + 1, viol + (loss > bound + 1e-9), max(tight, loss / bound)
    print(f"C6  {n6} worlds: bound broken {viol} times; largest loss / bound {tight:.2f}")


def job(x):
    global rng
    name, seed = x
    rng = np.random.default_rng(seed)
    return globals()[name]()


if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        r = pool.map(job, [("c4", 10 + i) for i in range(6)] + [(f"c{i}", i) for i in (1, 2, 3, 5, 6)], chunksize=1)[:6]
    tab, odd = sum((t for t, _ in r), Counter()), [o for _, x in r for o in x]
    print(f"C4  {sum(tab.values())} worlds with chance, 2 unknowns; loss after {H[-1]} steps below 0.0001 or not:")
    for (f, small), k in sorted(tab.items(), reverse=True):
        print(f"      solver: {'nothing' if f[0] else 'as little as one likes' if f[1] else 'something':23s} loss {'below' if small else 'above'}: {k}")
    print(f"      disagree: {len(odd)}", odd[:6])
