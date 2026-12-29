"""The randomised simulators (``maze/vary.py``) and the solver for unknowns (``maze/unknown.py``)."""

from __future__ import annotations

import numpy as np

from maze import abstract as A
from maze import levels as L
from maze.unknown import solve
from maze.vary import Sims, after, draw, explore, place


def test_tools():
    """Tool j fails under u = j: any n - 1 unknowns leave a tool that never fails, all n do not."""
    n = 4
    args = (lambda x: range(n), lambda x, a, u: ("bad" if a == u else "good", 0), lambda x, u: {"good": 1.0, "bad": 0.5}.get(x))
    mu = [1 / n] * n
    for j in range(n):
        assert solve("start", [u for u in range(n) if u != j], *args, mu)[1]
    v, free, best = solve("start", range(n), *args, mu)
    assert not free and abs(v - (1 - 0.5 / n)) < 1e-9 and all(best[u]["start"] == 1 for u in range(n))


def test_a_signal_makes_it_free():
    """The same with a look that tells u first."""
    step = lambda x, a, u: (("seen", u + 1) if a == "look" else ("bad" if a == u else "good", 0))  # noqa: E731
    v, free, _ = solve("start", range(3), lambda x: [0, 1, 2] + ["look"] * (x == "start"), step,
                       lambda x, u: {"good": 1.0, "bad": 0.5}.get(x), [1 / 3] * 3)
    assert free and abs(v - 1) < 1e-9


def test_original_numbers_give_the_abstract_map():
    """With the original numbers every try does what ``abstract.succ`` says; a much weaker robot fails at a stiff flap."""
    spec = L.make_split("mtrain", 3)[2][0]
    sims = Sims(np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.2, 0.0]]))
    places = {}
    states = explore(sims, spec, np.arange(2), places, 8.0)
    first = [(s, o) for s in states if s[A.END] < 0 for o in A.options(spec, s) if place(spec, s, o) in places]
    assert any(len(set(v)) > 1 for v in places.values())
    explore(sims, spec, np.arange(2), plain := {}, 1.0)
    for s, o in first:
        q = place(spec, s, o)
        if q in plain:
            assert after(spec, s, plain[q][0]) == A.succ(spec, s, o)


def test_draw():
    u = draw(np.random.default_rng(0), 500, 2.0, 2)
    assert (u[:, :3] >= 0.5).all() and (u[:, :3] <= 2).all() and set(u[:, 3]) == {0, 1, 2}
