"""Checks of the theorem in ``maze/unknown.py`` on random worlds: one statement for the late wish, the hidden condition,
the late rule and the simulator (docs/maps.md).

  K1  not knowing costs nothing, V* = sum mu_u best_u(start), exactly if the start is FREE
  K2  F5's deadline: wish told at T, payoff = - time: FREE <=> T <= D(S), the depth of the last fork (GRACE theory, Theorem 6.7)
  K3  a rule that arrives late: zone closed at T: FREE <=> the smallest worst delay over the waiting places is 0
  K4  FREE for a set gives FREE for every subset; all subsets of n - 1 can be free without the whole set being free
  K5  robots of different strength, nobody tells: if the u for which a step keeps best_u have no holes, a strategy that is free
      for the weakest and the strongest is free for all between, AS LONG AS it never tells these two apart. Without this
      condition it can fail (counted)
  K6  the question is NP-hard already in deterministic worlds: one world per clause of a formula, one state per variable; the
      start is FREE exactly if the formula can be satisfied (random formulas against brute force)

    PYTHONPATH=. python scripts/free.py        (about a minute)
"""

from __future__ import annotations

from collections import deque

import numpy as np

from maze.unknown import solve as solve_

rng = np.random.default_rng(0)


def solve(d, w, R, mu, n, B0, x0=0):
    """The world as arrays: next state d[u, x, a], signal w[u, x, a], payoff R[u, x]; states >= n are ends."""
    d, w, R = d.tolist(), w.tolist(), R.tolist()
    return solve_(x0, B0, lambda x: range(len(d[0][x])), lambda x, a, u: (d[u][x][a], w[u][x][a]),
                  lambda x, u: R[u][x] if x >= n else None, mu)


# ---- K1, K4: random worlds in which steps, signals AND payoffs depend on u ---------------------------------------------------------------
N1, bad, nfree, sub_bad = 0, 0, 0, 0
while N1 < 6000:
    U, n, k, A = int(rng.integers(2, 5)), int(rng.integers(3, 6)), int(rng.integers(2, 4)), int(rng.integers(2, 4))
    base = rng.integers(0, n + k, (n, A))
    d = np.stack([np.where(rng.random((n, A)) < 0.6, base, rng.integers(0, n + k, (n, A))) for _ in range(U)])
    w = np.where(rng.random((U, n, A)) < 0.15, rng.integers(1, 3, (U, n, A)), 0)
    R = np.zeros((U, n + k))
    R[:, n:] = np.stack([(1 + rng.permutation(k)) / k for _ in range(U)])
    mu = rng.dirichlet(np.ones(U))
    B0 = tuple(range(U))
    V, f, best = solve(d, w, R, mu, n, B0)
    if min(best[u][0] for u in B0) <= 0:
        continue
    N1 += 1
    bad += (abs(V - sum(mu[u] * best[u][0] for u in B0)) < 1e-9) != f
    nfree += f
    if f:
        sub_bad += not solve(d, w, R, mu, n, tuple(sorted(rng.choice(U, rng.integers(1, U + 1), replace=False).tolist())))[1]
print(f"K1  {N1} random worlds, 2 to 4 unknowns, steps, signals and payoffs differ: value and FREE disagree {bad} times (free in {nfree / N1:.0%})")
print(f"K4  FREE for all but not for a subset: {sub_bad} times")

line = []
for m in range(3, 8):  # one inner state; tool j reaches the good end unless u = j
    d = np.array([[[2 if a == u else 1 for a in range(m)]] for u in range(m)])
    R = np.tile([0.0, 1.0, 0.5], (m, 1))
    w, mu = np.zeros_like(d), np.ones(m) / m
    every = all(solve(d, w, R, mu, 1, tuple(u for u in range(m) if u != j))[1] for j in range(m))
    line.append(f"n = {m}: {'yes' if every else 'no'} / {'yes' if solve(d, w, R, mu, 1, tuple(range(m)))[1] else 'no'}")
print("    one state, n tools, tool j fails under u = j. Free for all subsets of n - 1 / for all n:  " + "; ".join(line))


# ---- K2, K3: the clock is part of the state ------------------------------------------------------------------------------------------------
def bfs(src, nb):
    dd, q = np.full(len(nb), np.inf), deque([src])
    dd[src] = 0
    while q:
        s = q.popleft()
        for t in nb[s]:
            if np.isinf(dd[t]):
                dd[t] = dd[s] + 1
                q.append(t)
    return dd


def reverse(nb):
    r = [[] for _ in nb]
    for s, ts in enumerate(nb):
        for t in ts:
            r[t].append(s)
    return r


def clocked(nb, H, T, goals, shut, m):
    """World over (place, time) with m unknowns: the wish goals[u], or the set shut[u] that must not be entered after T. The signal at T is u."""
    n, A = len(nb), max(map(len, nb)) + 1
    ends = {}  # (kind, time) -> index; kinds: a goal, or 'bad'
    idx = lambda x, t: x * H + t  # noqa: E731
    n_in = n * H
    for t in range(H + 1):
        for v in sorted(set(goals)):
            ends[v, t] = n_in + len(ends)
    ends["bad"] = n_in + len(ends)
    N = n_in + len(ends)
    R = np.full((m, N), 0.1)
    R[:, :n_in] = 0
    for (v, t) in [k for k in ends if k != "bad"]:
        for u in range(m):
            R[u, ends[v, t]] = 2 * H - t if v == goals[u] else 0.5
    d = np.full((m, n_in, A), ends["bad"])
    w = np.zeros((m, n_in, A), int)
    for u in range(m):
        for x in range(n):
            for t in range(H):
                for a in range(A):
                    y = x if a == 0 else nb[x][a - 1] if a <= len(nb[x]) else x  # 0: wait
                    if y != x and t >= T and y in shut[u]:
                        continue  # not allowed any more: the bad end
                    if (y, t + 1) in ends:
                        d[u, idx(x, t), a] = ends[y, t + 1]
                    elif t + 1 < H:
                        d[u, idx(x, t), a] = idx(y, t + 1)
                    if t + 1 == T:
                        w[u, idx(x, t), a] = u + 1
    if T == 0:  # told before the first step
        w[:] = np.arange(1, m + 1)[:, None, None]
    return d, w, R, n_in


agree = [0, 0]
count = [0, 0]
while count[0] < 700:  # K2
    n, m = int(rng.integers(5, 8)), int(rng.integers(2, 4))
    nb = [sorted(set(rng.integers(0, n, rng.integers(1, 4)).tolist()) - {s}) for s in range(n)]
    ends = list(range(n - m, n))
    for v in ends:
        nb[v] = []
    d0 = bfs(0, nb)
    if np.isinf(d0[ends]).any():
        continue
    back = [bfs(v, reverse(nb)) for v in ends]
    D = max(d0[h] for h in range(n) if np.isfinite(d0[h]) and all(d0[h] + b[h] == b[0] for b in back))
    T = int(rng.integers(0, int(d0[ends].max()) + 1))
    H = T + n + 2
    d, w, R, n_in = clocked(nb, H, T, ends, [set()] * m, m)
    f = solve(d, w, R, np.ones(m) / m, n_in, tuple(range(m)))[1] if T else True
    count[0] += 1
    agree[0] += f == (T <= D)
while count[1] < 700:  # K3
    n, m = int(rng.integers(6, 9)), 3
    nb = [sorted(set(rng.integers(0, n, rng.integers(1, 4)).tolist()) - {s}) for s in range(n)]
    g = n - 1
    nb[g] = []
    shut = [set()] + [set(rng.choice(np.arange(1, n - 1), rng.integers(1, 3), replace=False).tolist()) for _ in range(m - 1)]
    d0 = bfs(0, nb)
    if np.isinf(d0[g]):
        continue
    dz = np.stack([bfs(g, reverse([[t for t in ts if t not in z] for ts in nb])) for z in shut])
    if np.isinf(dz[:, 0]).any():
        continue
    T = int(rng.integers(1, int(d0[g]) + 1))
    ball = np.flatnonzero(d0 <= T)
    loss = dz[:, ball] - dz[:, ball].min(1, keepdims=True)
    H = T + n + 2
    d, w, R, n_in = clocked(nb, H, T, [g] * m, shut, m)
    # arriving before T counts as arriving at T in bans.py; here the clock runs, so only T <= d0(goal) is drawn
    f = solve(d, w, R, np.ones(m) / m, n_in, tuple(range(m)))[1]
    count[1] += 1
    agree[1] += f == (np.nanmin(np.where(np.isfinite(loss), loss, np.inf).max(0)) == 0)
print(f"K2  late wish, {count[0]} random graphs: FREE agrees with T <= D(S) in {agree[0]}")
print(f"K3  late rule, {count[1]} random graphs: FREE agrees with 'smallest worst delay = 0' in {agree[1]}")

# ---- K5: robots of strength 0..m-1; a step of difficulty t works if u >= t and ends in scrap otherwise ----------------------
def corners_together(d, w, n, m, best, x=0, memo=None):
    """A free strategy for {0, m - 1} after whose steps both are always in the same place with the same signal."""
    memo = {} if memo is None else memo
    if x >= n:
        return True
    if x not in memo:
        memo[x] = False
        for a in range(d.shape[2]):
            y = d[0, x, a]
            if y == d[m - 1, x, a] and all(best[u][y] >= best[u][x] - 1e-12 for u in (0, m - 1)) and \
                    corners_together(d, w, n, m, best, int(y), memo):
                memo[x] = True
                break
    return memo[x]


def pays(d, n, R, m):
    """best[u][x] on all states (the worlds of K5 only run forward)."""
    b = np.where(np.arange(R.shape[1]) >= n, R, 0.0)
    for x in reversed(range(n)):
        for u in range(m):
            b[u, x] = b[u, d[u, x]].max()
    return b


res = {"no step has holes, corners together": [0, 0], "no step has holes, corners may be told apart": [0, 0], "some step has holes": [0, 0]}
for _ in range(8000):
    m, n, k, A = int(rng.integers(3, 6)), int(rng.integers(3, 7)), 3, int(rng.integers(2, 4))
    to = np.array([[rng.integers(x + 1, n + k) for _ in range(A)] for x in range(n)])  # only forward: every run ends
    diff = np.where(rng.random((n, A)) < 0.5, 0, rng.integers(1, m, (n, A)))
    d = np.stack([np.where(u >= diff, to, n + k) for u in range(m)])
    R = np.zeros((m, n + k + 1))
    R[:, n:n + k], R[:, -1] = (1 + rng.permutation(k)) / k, 0.01
    w, mu, b = np.zeros_like(d), np.ones(m) / m, pays(d, n, R, m)
    if not solve(d, w, R, mu, n, (0, m - 1))[1]:
        continue
    keep = np.stack([b[u][d[u]] >= b[u, :n, None] - 1e-12 for u in range(m)]).astype(int)  # u, x, a
    holes = (np.diff(np.concatenate([np.zeros((1, n, A), int), keep, np.zeros((1, n, A), int)]), axis=0) == 1).sum(0).max() > 1
    r = res["some step has holes" if holes else "no step has holes, corners together" if corners_together(d, w, n, m, b)
            else "no step has holes, corners may be told apart"]
    r[0] += 1
    r[1] += not solve(d, w, R, mu, n, tuple(range(m)))[1]
for name, r in res.items():
    print(f"K5  {name}: free for the weakest and the strongest in {r[0]} worlds; of these not free for all: {r[1]}")

# ---- K6: clause u is a world; at variable x choose true (1) or false (0); a true literal of clause u leads to the good end ------
agree6 = sat6 = 0
for _ in range(600):
    n = int(rng.integers(3, 6))
    m = int(rng.integers(3 * n, 6 * n))
    lits = [{int(v): int(rng.integers(2)) for v in rng.choice(n, 3, replace=False)} for _ in range(m)]
    sat = any(all(any((b >> v & 1) == t for v, t in c.items()) for c in lits) for b in range(2 ** n))
    f = solve_(0, range(m), lambda x: (0, 1), lambda x, a, u: ("good" if lits[u].get(x) == a else x + 1, 0),
               lambda x, u: {"good": 1.0, n: 0.5}.get(x), [1 / m] * m)[1]
    sat6 += sat
    agree6 += sat == f
print(f"K6  600 random formulas, {sat6} can be satisfied: FREE agrees with this in {agree6}")
