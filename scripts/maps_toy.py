#!/usr/bin/env python3
"""GRACE between simulation and robot: many simulators, few maps. Checks for docs/maps.md §6.

A simulator is a set of numbers (friction, mass, motor torque, delay). A place on the course (ramp, step, short platform) can be passed or not.
Its MAP is the list of places that can be passed. Two simulators with the same map lead to the same plans, however different their numbers.
  G1  each place is one inequality in p numbers, so n places cut the space of simulators into at most of the order n^p maps, not 2^n
  G2  to know the map it is enough to test places on which the remaining simulators disagree; each test is one try at one place
  G3  such tests can never show that ALL simulators are wrong: at a place where they disagree, either result leaves some of them. Only a test
      where they all agree can do that (tried on a robot whose friction differs from place to place)
Rough physics, for the count only: wheel radius 3 cm, all wheels driven. Run: python scripts/maps_toy.py   (numpy; under a minute)"""
import numpy as np

rng = np.random.default_rng(0)
G, RAD = 9.81, 0.03


def sims(N):
    """friction, mass (kg), torque of all wheels together (Nm), delay (s)"""
    return np.stack([rng.uniform(0.3, 1.1, N), rng.uniform(0.8, 2.5, N), rng.uniform(0.1, 0.6, N), rng.uniform(0.02, 0.25, N)], 1)


def course(n):
    """n places: kind and size. 0: ramp up (angle), 1: step up (height, m), 2: stop on a platform before an edge (length, m; speed 0.8 m/s)"""
    kind = rng.integers(0, 3, n)
    size = np.where(kind == 0, rng.uniform(0.15, 0.8, n), np.where(kind == 1, rng.uniform(0.001, 0.012, n), rng.uniform(0.04, 0.3, n)))
    return kind, size


def passes(S, kind, size, mu=None):
    """Simulators x places: can the place be passed? ``mu`` overrides the friction place by place."""
    m, tau, lag = (S[:, [i]] for i in (1, 2, 3))
    mu = S[:, [0]] if mu is None else mu
    ramp = (np.tan(size) <= mu) & (m * G * np.sin(size) * RAD <= tau)
    phi = np.arccos(np.clip(1 - size / RAD, -1, 1))  # angle of the edge at the wheel
    step = (np.tan(phi) <= mu) & (m * G * np.sin(phi) * RAD <= tau)
    v = 0.8
    stop = v * lag + v ** 2 / (2 * mu * G) <= size
    return np.where(kind == 0, ramp, np.where(kind == 1, step, stop))


def tests_needed(M, truth):
    """Test places until all simulators that fit the results have the same map: always the place that splits them most evenly. M: maps with
    their weights."""
    maps, w = M
    alive, k = np.ones(len(maps), bool), 0
    while True:
        share = (w[alive, None] * maps[alive]).sum(0) / w[alive].sum() if alive.any() else None
        if share is None:
            return k, False
        j = int(np.abs(share - 0.5).argmin())
        if share[j] in (0.0, 1.0):  # they all agree
            return k, True
        k += 1
        alive &= maps[:, j] == truth[j]


N = 20000
print(f"1. {N} random simulators (4 numbers each), 40 random courses per row")
print(f"   {'places':>6s} {'2^places':>10s} {'maps found':>11s} {'share of the 5 commonest':>25s} {'tests to know the map':>22s} {'wrong places, middle simulator':>31s}")
found = {}
for n in (4, 8, 16, 32):
    r = []
    for _ in range(40):
        kind, size = course(n)
        S = sims(N)
        P = passes(S, kind, size)
        maps, inv, cnt = np.unique(P, axis=0, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).ravel()
        real = rng.choice(N, 20)
        t = np.mean([tests_needed((maps, cnt / N), P[i])[0] for i in real])
        mid = passes(np.median(S, 0, keepdims=True), kind, size)[0]
        r.append((len(maps), np.sort(cnt)[-5:].sum() / N, t, (P[real] != mid).mean()))
    a = np.mean(r, 0)
    found[n] = a[0]
    print(f"   {n:6d} {2.0 ** n:10.3g} {a[0]:11.0f} {a[1]:25.0%} {a[2]:22.1f} {a[3]:31.0%}")
print(f"   growth of the number of maps from 8 to 32 places: like n^{np.log(found[32] / found[8]) / np.log(4):.1f}")

print("\n2. A robot that no simulator describes: the friction differs from place to place. First the tests of (1), then 5 more at random places, where by now all remaining simulators agree")
for spread in (0.0, 0.15, 0.3):
    wrong = caught = more = 0
    for _ in range(150):
        n = 16
        kind, size = course(n)
        S = sims(N // 4)
        P = passes(S, kind, size)
        maps, cnt = np.unique(P, axis=0, return_counts=True)
        s = sims(1)
        truth = passes(s, kind, size, np.clip(s[0, 0] + rng.uniform(-spread, spread, n), 0.05, None)[None])[0]
        inside = (maps == truth).all(1).any()
        if inside:
            continue
        wrong += 1
        ok = tests_needed((maps, cnt / cnt.sum()), truth)[1]
        caught += not ok
        # five more tests at random places against the map that is left
        alive, tested = np.ones(len(maps), bool), []
        while alive.any():
            share = (cnt[alive, None] * maps[alive]).sum(0) / cnt[alive].sum()
            j = int(np.abs(share - 0.5).argmin())
            if share[j] in (0.0, 1.0):
                break
            alive &= maps[:, j] == truth[j]
        if alive.any():
            j = rng.choice(n, 5, replace=False)
            more += (maps[alive][0][j] != truth[j]).any()
    print(f"   friction +-{spread:.2f}: no simulator has the robot's map in {wrong / 150:4.0%} of the courses; "
          + (f"noticed by the tests of (1) in {caught / wrong:.0%} of these, by the five after them in {more / wrong:.0%}" if wrong else "nothing to notice"))
