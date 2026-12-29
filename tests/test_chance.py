"""The theorem with chance on worlds small enough to check by hand (maze/chance.py)."""
import pytest

from maze.chance import Worlds

HEAD = {"red": 0.75, "blue": 0.25}


def coin(sure=False, flips=True):
    """Two coins look alike; toss as often as you like, then name yours. ``sure``: red never shows tails."""
    def step(x, a, u):
        if a == "toss":
            p = 1.0 if sure and u == "red" else HEAD[u]
            return [(p, x, "head"), (1 - p, x, "tail")]
        return [(1.0, "right" if a == u else "wrong", 0)]
    return Worlds("start", list(HEAD), lambda x: ["red", "blue"] + ["toss"] * flips, step, lambda x, u: {"right": 1.0, "wrong": 0.0}.get(x))


def test_coin():
    assert coin(flips=False).free() == (False, False)
    assert coin().free() == (False, True)  # surer with every toss, never certain
    assert coin(sure=True).free() == (False, True)  # tails prove blue; heads never prove red


def rooms(kinds, practice):
    """A failed try leaves the robot where it was. Rooms 1 and 2 cannot be left again except by giving up."""
    def acts(x):
        return ["go 1", "go 2", "stop"] + [f"try {i}" for i in practice] if x == "hall" else ["pass", "stop"]

    def step(x, a, u):
        if a == "stop":
            return [(1.0, "home", 0)]
        if a[:2] == "go":
            return [(1.0, int(a[3]), 0)]
        q = kinds[u][(int(a[4]) if x == "hall" else x) - 1]
        return [(q, x if x == "hall" else "goal", 1), (1 - q, x, 0)]
    return Worlds("hall", list(kinds), acts, step, lambda x, u: {"goal": 1.0, "home": 0.3}.get(x))


def test_a_success_proves_a_failure_never_does():
    one, two = {"a": (0.5, 0), "b": (0, 0.5)}, {"a": (0.5, 0), "b": (0, 0.5), "none": (0, 0)}
    assert rooms(one, ()).free() == (False, False)
    assert rooms(one, (1,)).free() == (False, True)
    assert rooms(one, (1, 2)).free() == (True, True)
    assert rooms(two, (1, 2)).free() == (False, True)


def test_changed_world():
    """One gamble: 1 with chance 0.4, else nothing; or 0.3 for sure. The gamble is right and is certain to 'win' in the changed world."""
    W = Worlds("s", ["u"], lambda x: ["dare", "sure"], lambda x, a, u: [(0.4, "win", 0), (0.6, "zero", 0)] if a == "dare" else [(1.0, "low", 0)],
               lambda x, u: {"win": 1.0, "zero": 0.0, "low": 0.3}.get(x))
    assert W.v["u"]["s"] == pytest.approx(0.4) and W.lost["s", "dare", "u"] == 0 and W.lost["s", "sure", "u"] == pytest.approx(0.25)


def test_number_of_tests():
    """n tests, then the likeliest unknown: chance to be wrong <= sum over pairs of sqrt(odds * odds) * overlap^n."""
    from math import factorial, prod

    import numpy as np
    rng = np.random.default_rng(0)
    for _ in range(300):
        U, S, n = rng.integers(2, 5), rng.integers(2, 4), int(rng.integers(1, 9))
        q, mu = rng.dirichlet(np.ones(S), U), rng.dirichlet(np.ones(U))
        right = 0.0
        for c in np.ndindex(*[n + 1] * S):  # how often each signal came
            if sum(c) == n:
                right += factorial(n) / prod(map(factorial, c)) * (mu * (q ** np.array(c)).prod(1)).max()
        bound = sum((mu[i] * mu[j]) ** 0.5 * ((q[i] * q[j]) ** 0.5).sum() ** n
                    for i in range(U) for j in range(i))
        assert 1 - right <= bound + 1e-12
