"""How often does not knowing the robot matter? The training levels without physics (docs/maps.md §5).

Every flap opens or not, everything else goes as intended. *Ordered*: each flap needs a strength drawn at random, robots of
every strength (one map more than flaps). *Any*: every subset of the flaps may be the one that opens. The "original" robot has
the middle strength. All six rankings of the goals.

    PYTHONPATH=. python scripts/maps_abstract.py 0 250        # levels 0-249
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
from maps_count import World  # noqa: E402

from maze import abstract as A  # noqa: E402
from maze import levels as L  # noqa: E402
from maze.vary import STALL, place  # noqa: E402


def course(spec, opens):
    """A level in the format of ``scripts/maps.py run``; ``opens``: one set of flaps per robot, the original first."""
    s0, keys = A.start(spec), {}
    seen, todo = {s0}, [s0]
    while todo:
        s = todo.pop()
        for o in A.options(spec, s):
            t = A.succ(spec, s, o)
            lk = spec.links[o[1]] if o[0] == A.GO else None
            opened = spec.links[o[1]].door if o[0] == A.OPEN else -1
            fl = 1 << lk.flap if lk is not None and lk.kind == "flap" else 0
            out = (t[0], opened, fl, 1 << o[1] if o[0] == A.GET else 0)
            keys[place(spec, s, o)] = [STALL if fl and lk.flap not in w else out for w in opens]
            if t not in seen:
                seen.add(t)
                if t[A.END] < 0:
                    todo.append(t)
    return dict(spec=spec, keys=list(keys), outs=list(keys.values()), odd=[])


def main(a, b):
    rng = np.random.default_rng(a)
    res = {"ordered": [], "any": []}
    for spec, _ in L.make_split("mtrain", b, indices=range(a, b)):
        fl = [lk.flap for lk in spec.flaps]
        if not fl:
            continue
        by = rng.permutation(fl).tolist()  # from the easiest to the hardest
        chain = [frozenset(by[:k]) for k in range(len(by) + 1)]
        subsets = [frozenset(f for i, f in enumerate(fl) if z >> i & 1) for z in range(2 ** len(fl))]
        for name, sets in (("ordered", chain), ("any", subsets)):
            r = course(spec, [chain[len(chain) // 2]] + sets)
            for rank in L.RANKS:
                W = World(dict(r, rank=rank), len(sets))
                if len(W.maps) == 1:
                    res[name].append((1, 0, 0, 0, 0, 0))
                    continue
                every = tuple(range(len(W.maps)))
                V, free, best = W.solve(every)
                known = sum(W.w[u] * best[u][W.x0] for u in every)
                lose = np.array([best[u][W.x0] - W.trust_original(W.maps[u]) for u in every])
                few = 0.0 if free else np.mean([W.tries(m, True, W.__dict__.setdefault("memo2", {}))[0] for m in W.maps])
                res[name].append((free, known - V, W.w @ lose, W.w @ (lose > 1e-9), few, 1))
    np.savez(f"runs/maps/abstract_{a}-{b}.npz", **{k: np.array(v, float) for k, v in res.items()})


def show():
    import glob
    files = [np.load(f) for f in sorted(glob.glob("runs/maps/abstract_*.npz"))]
    for name in ("ordered", "any"):
        x = np.concatenate([f[name] for f in files])
        no, lose = x[:, 0] == 0, x[:, 2] > 1e-9
        print(f"{name:8s} {len(x)} cases (level, ranking): not knowing is free in {x[:, 0].mean():.1%}; trusting the middle robot loses in {lose.mean():.1%}, there "
              f"{x[lose, 2].mean():.2f} on average and for {x[lose, 3].mean():.0%} of the robots; of these cases {(~no & lose).sum() / lose.sum():.0%} have a plan without loss and without tests")
        if no.any():
            print(f"         not free: no plan avoids a loss of {x[no, 1].mean():.2f} on average; tries until it is free: {x[no, 4].mean():.1f}")


if __name__ == "__main__":
    show() if sys.argv[1] == "show" else main(int(sys.argv[1]), int(sys.argv[2]))
