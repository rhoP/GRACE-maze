"""Maps of events under randomised simulators (docs/maps.md).

    # levels 0-3, numbers within a factor of 2, delay up to 2 ticks, stiff flaps (1) or the maze's own (0) -> runs/maps/
    PYTHONPATH=. python scripts/maps.py run mtrain 0 4 2.0 2 1
    PYTHONPATH=. python scripts/maps.py check 1.2 2 1            # the same tries in the original game (MJX)
"""

from __future__ import annotations

import os
import pickle
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

from maze import abstract as A  # noqa: E402
from maze import game as G  # noqa: E402
from maze import levels as L  # noqa: E402
from maze import oracle as O  # noqa: E402
from maze import sim  # noqa: E402
from maze.vary import K0, MAXT, Sims, after, draw, explore, springs, start_point  # noqa: E402

N_SIM, N_ROBOT = int(os.environ.get("N_SIM", 1000)), 200
OUT = "runs/maps"


def run(split, a, b, f, dmax, stiff, cap=1.2):
    """Levels a to b - 1: the outcomes of the original, N_SIM simulators, N_ROBOT fresh ones ("robots") and N_ROBOT with
    numbers within 1.5 f ("wide"); then robots whose flaps differ from the data sheet by up to 30%."""
    rng = np.random.default_rng([a, int(100 * f), int(10 * cap), dmax, int(stiff), sum(map(ord, split))])
    U = np.concatenate([[[1.0, 1.0, 1.0, 0.0]], draw(rng, N_SIM + N_ROBOT, f, dmax), draw(rng, N_ROBOT, 1.5 * f, dmax)])
    sims, robots = Sims(U, cap), Sims(U[1 + N_SIM:1 + N_SIM + N_ROBOT], cap)
    res, t0 = [], time.time()
    for li, (spec, rank) in zip(range(a, b), L.make_split(split, b, indices=range(a, b))):
        places, k = {}, springs(spec) if stiff else np.ones(sim.NF)
        explore(sims, spec, np.arange(len(U)), places, k)
        keys = list(places)
        robots.level(spec, k * np.exp(rng.uniform(-np.log(1.3), np.log(1.3), (N_ROBOT, sim.NF))))
        again, odd = [], []
        for q in keys:
            room, o, d, fl, g = q
            s = (room, 1, d, fl, g, -1)
            sp = start_point(spec, s)
            out = sims.tries(s, o, sp + rng.uniform(-0.1, 0.1, (100, 2)), np.arange(1, 101))  # starts off by up to 0.1
            again.append(np.mean([x != y for x, y in zip(out, places[q][1:101])]))
            odd.append(robots.tries(s, o, sp, np.arange(N_ROBOT)) if stiff else places[q][1 + N_SIM:1 + N_SIM + N_ROBOT])
        res.append(dict(level=li, spec=spec, rank=rank, keys=keys, outs=[places[q] for q in keys], again=again, odd=odd))
        n_maps = len({tuple(z) for z in zip(*[places[q][1:N_SIM + 1] for q in keys])})
        print(f"{split} {li}: {len(keys)} places, {n_maps} maps, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{'stiff' if stiff else 'plain'}_f{f:g}_{split}_{a}-{b}.pkl", "wb") as fh:
        pickle.dump(dict(split=split, f=f, cap=cap, dmax=dmax, stiff=stiff, n_sim=N_SIM, U=U, res=res), fh)


def check(n_sim=24, levels=2, cap=1.2, dmax=0, stiff=False):
    """The same tries in the original game (MJX), with the randomised numbers patched into its model."""
    import jax
    import jax.numpy as jnp
    fields = ["body_mass", "body_inertia", "body_invweight0", "body_subtreemass", "dof_M0", "dof_damping", "dof_invweight0", "actuator_gear", "actuator_acc0"]
    sims = Sims(np.concatenate([[[1.0, 1.0, 1.0, 0.0]], draw(np.random.default_rng(5), n_sim - 1, 2.0, dmax)]), cap)
    par = {f: jnp.asarray(np.stack([getattr(m, f) for m in sims.models]), jnp.float32) for f in fields}
    cur, orig = {}, sim.level_model
    sim.level_model = lambda *a: orig(*a).tree_replace({**cur["p"], "jnt_stiffness": cur["k"]})

    def pd(st, path, n, k):  # oracle.pd_action with the speed limit ``cap``
        pos, vel = st.qpos[:2], st.qvel[:2]
        k = jnp.where((jnp.linalg.norm(path[k] - pos) < 0.3) & (k < n - 1), k + 1, k)
        to = path[jnp.minimum(k + 1, n - 1)] - pos
        v = jnp.clip(0.3 + jnp.linalg.norm(path[n - 1] - pos), 0.3, cap) * to / (jnp.linalg.norm(to) + 1e-6)
        return jnp.clip(sim.DAMP * v / sim.GEAR + 1.5 * (v - vel), -1.0, 1.0), k

    def one(p, lag, k_flap, lv, st, path, n, use_xy, use_on):
        cur["p"], cur["k"] = p, jnp.concatenate([jnp.zeros(2), K0 * k_flap])
        s_abs = G.abstract_j(st)

        def body(c):
            st, k, t, _, sent = c
            u, k = pd(st, path, n, k)
            sent = jnp.concatenate([u[None], sent[:-1]])
            use = use_on & (jnp.linalg.norm(st.qpos[:2] - use_xy) < 0.6)
            st = G.step(lv, st, jnp.concatenate([sent[lag], jnp.where(use, 1.0, -1.0)[None]]))
            return st, k, t + 1, (G.abstract_j(st) != s_abs).any() | ~st.alive, sent
        st = jax.lax.while_loop(lambda c: ~c[3] & (c[2] < MAXT), body,
                                (st, jnp.int32(0), jnp.int32(0), jnp.asarray(False), jnp.zeros((dmax + 1, 2))))[0]
        return G.abstract_j(st), st.alive
    go = jax.jit(jax.vmap(one, in_axes=(0, 0) + (None,) * 7))
    same = total = 0
    for spec, _ in L.make_split("mtrain", levels):
        places, kf = {}, springs(spec) if stiff else np.ones(sim.NF)
        explore(sims, spec, np.arange(n_sim), places, kf)
        lv = L.to_level(spec)
        for q, outs in places.items():
            room, o, d, f, g = q
            s = (room, 1, d, f, g, -1)
            sp = start_point(spec, s)
            st = G.initial(lv)._replace(qpos=jnp.zeros(2 + sim.NF).at[:2].set(jnp.asarray(sp, jnp.float32)), room=jnp.int32(room), keys=jnp.int32(1),
                                        doors=jnp.int32(d), flaps=jnp.int32(f), gone=jnp.int32(g))
            pl = O.plan_path(spec, st, s, o)
            if pl is None:
                continue
            on = o[0] == A.OPEN
            xy = sim.gap_centre(spec.links[o[1]].edge) if on else np.zeros(2)
            ab, al = go(par, jnp.asarray(sims.delay), jnp.asarray(kf, jnp.float32), lv, st, jnp.asarray(pl[0], jnp.float32), jnp.int32(pl[1]), jnp.asarray(xy, jnp.float32), jnp.asarray(on))
            for j in range(n_sim):
                mine = after(spec, s, outs[j])
                his = tuple(int(v) for v in np.asarray(ab[j])) if bool(al[j]) else None
                same += mine == his
                total += 1
    print(f"check: {total} tries on {levels} training levels, {n_sim} simulators within a factor of 2, speed limit {cap:g}, delay up to {dmax}, {'stiff flaps' if stiff else 'own flaps'}: same outcome as the original game in {same} ({same / total:.2%})")


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "check":
        check(cap=float(a[0]), dmax=int(a[1]), stiff=bool(int(a[2])))
    else:
        run(a[0], int(a[1]), int(a[2]), float(a[3]), int(a[4]), bool(int(a[5])))
