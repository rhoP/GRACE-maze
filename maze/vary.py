"""Randomised simulators of the maze, and the map of events that each of them has (docs/maps.md).

Simulator = the maze's MuJoCo model with other mass, damping and motor strength (factors, log-uniform between 1/f and f),
and a delay of 0 to ``dmax`` control ticks between the controller and the motors.
Place = (room, option, what is closed and what is left in this room). One TRY: the robot starts at rest near the middle of
the room, and the scripted controller (``oracle``: planner + PD, tuned for the original numbers) runs the option for at
most ``MAXT`` ticks. ``cap`` is its speed limit: 1.2 in the maze's own oracle, 2.0 is the top speed of the original robot. Outcome = the first event (expected or not), death in a pit, or nothing (stall). The MAP of a
simulator = its outcomes at all places.

The model is stepped by C MuJoCo (``mujoco.rollout``), about 20 times faster on the laptop than MJX here. The rules of
``game.step`` (pits, pickups, latching flaps, doors) are repeated in numpy; ``scripts/maps.py check`` compares the
outcomes with the original game.
"""

from __future__ import annotations

import mujoco
import numpy as np
from mujoco import rollout

from maze import abstract as A
from maze import game as G
from maze import levels as L
from maze import oracle as O
from maze import sim

MAXT = O.MAXT
K0 = 0.5  # spring of a flap in sim._xml
STALL, DEAD, NO_PATH = ("stall",), ("dead",), ("no path",)


def compile_sim(mass, damp, gear):
    x = sim._xml()
    for a, b in ((f'mass="{sim.MASS}"', f'mass="{mass}"'), (f'axis="1 0 0" damping="{sim.DAMP}"', f'axis="1 0 0" damping="{damp}"'),
                 (f'axis="0 1 0" damping="{sim.DAMP}"', f'axis="0 1 0" damping="{damp}"'), (f'gear="{sim.GEAR}"', f'gear="{gear}"')):
        assert a in x
        x = x.replace(a, b)
    return mujoco.MjModel.from_xml_string(x)


def draw(rng, n, f, dmax=0):
    """n simulators: factors on mass, damping, motor strength; delay in ticks."""
    return np.c_[np.exp(rng.uniform(-np.log(f), np.log(f), (n, 3))), rng.integers(0, dmax + 1, n)]


class Sims:
    """A set of simulators and the geometry of one level."""

    def __init__(self, U, cap: float = 1.2, nthread: int = 2):
        self.U, self.cap, self.delay = U, cap, U[:, 3].astype(int)
        self.models = [compile_sim(sim.MASS * m, sim.DAMP * d, sim.GEAR * g) for m, d, g, _ in U]
        self.pool = rollout.Rollout(nthread=nthread)
        self.data = [mujoco.MjData(self.models[0]) for _ in range(nthread)]
        self.n_state = mujoco.mj_stateSize(self.models[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        assert self.n_state == 1 + 2 * self.models[0].nq

    def level(self, spec, stiff=1.0):
        """``stiff``: factor on the flaps' springs, one number, one per flap, or one per simulator and flap."""
        self.spec, self.lv = spec, G.to_np(L.to_level(spec))
        k = K0 * np.broadcast_to(stiff, (len(self.models), sim.NF))
        for m, kk in zip(self.models, k):
            m.body_pos[:], m.body_quat[:] = self.lv.body_pos, self.lv.body_quat
            m.jnt_stiffness[2:] = kk

    def geometry(self, doors, flaps):
        ids = sim.model()[3]["fill"]
        k, i = self.lv.fill_kind, np.maximum(self.lv.fill_idx, 0)
        there = (k == 0) | ((k == 2) & ((doors >> i) & 1 == 0)) | ((k == 3) & ((flaps >> i) & 1 == 1))
        gp = np.array(self.lv.geom_base, float)
        gp[ids[~there]] = sim.FAR
        for m in self.models:
            m.geom_pos[:] = gp

    def tries(self, s, o, start, who):
        """Outcome of option o from abstract state s for the simulators ``who``: what changed first."""
        room, keys, doors, flaps, gone, _ = s
        spec, lv = self.spec, self.lv
        self.geometry(doors, flaps)
        n = len(who)
        start = np.broadcast_to(np.asarray(start, float), (n, 2))
        st0 = G.State(np.r_[start.mean(0), np.zeros(sim.NF)], np.zeros(2 + sim.NF), 0, room, keys, doors, flaps, gone, -1, True)
        pl = O.plan_path(spec, st0, s, o)
        if pl is None:
            return [NO_PATH] * n
        path, npt = np.asarray(pl[0], float), pl[1]
        nq = self.models[0].nq
        x = np.zeros((n, self.n_state))
        x[:, 1:3] = start
        k, out, alive = np.zeros(n, int), [STALL] * n, np.arange(n)
        lag, sent = self.delay[who], np.zeros((n, self.delay.max() + 1, 2))  # sent[:, j]: the command of j ticks ago
        use_xy = sim.gap_centre(spec.links[o[1]].edge) if o[0] == A.OPEN else None
        still = np.zeros(n, int)
        for _ in range(MAXT):
            before = x[alive, 1:1 + nq]
            pos, vel = x[alive, 1:3], x[alive, 1 + nq:3 + nq]
            # oracle.pd_action
            kk = k[alive]
            kk = np.where((np.linalg.norm(path[kk] - pos, axis=1) < 0.3) & (kk < npt - 1), kk + 1, kk)
            k[alive] = kk
            to = path[np.minimum(kk + 1, npt - 1)] - pos
            cap = np.clip(0.3 + np.linalg.norm(path[npt - 1] - pos, axis=1), 0.3, self.cap)
            v = cap[:, None] * to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-6)
            u = np.clip(sim.DAMP * v / sim.GEAR + 1.5 * (v - vel), -1, 1)
            sent[alive, 1:] = sent[alive, :-1]
            sent[alive, 0] = u
            u = sent[alive, lag[alive]]
            # game.try_use: opening a door is an event, the try ends
            opened = np.full(len(alive), -1)
            if use_xy is not None and keys > 0:
                want = np.linalg.norm(pos - use_xy, axis=1) < 0.6
                near = (np.linalg.norm(lv.door_xy[None] - pos[:, None], axis=2) < G.USE) & lv.door_ok & ((doors >> np.arange(G.ND)) & 1 == 0)
                opened = np.where(want & near.any(1), near.argmax(1), -1)
            r = self.pool.rollout([self.models[who[i]] for i in alive], self.data, x[alive], np.repeat(u[:, None], sim.SUB, 1), skip_checks=False)
            x[alive] = r[0][:, -1]
            pos = x[alive, 1:3]
            rm = (np.clip(np.floor(pos[:, 1] / sim.R), 0, spec.gh - 1) * spec.gw + np.clip(np.floor(pos[:, 0] / sim.R), 0, spec.gw - 1)).astype(int)
            cross = lv.flap_ok & ((flaps >> np.arange(sim.NF)) & 1 == 0) & (lv.flap_from == room) & (lv.flap_to == rm[:, None]) & (rm != room)[:, None]
            need = np.maximum(0, sim.T + sim.RAD + 0.01 - ((pos[:, None] - lv.flap_xy) * lv.flap_n).sum(2))
            pos = pos + (cross[..., None] * lv.flap_n * need[..., None]).sum(1)
            pit = ((pos[:, None, 0] > lv.pit[:, 0]) & (pos[:, None, 0] < lv.pit[:, 2]) & (pos[:, None, 1] > lv.pit[:, 1]) & (pos[:, None, 1] < lv.pit[:, 3])).any(1)
            got = ((gone >> np.arange(G.NI)) & 1 == 0) & (lv.item_kind >= 0) & (np.linalg.norm(lv.item_xy - pos[:, None], axis=2) < G.PICK) & ~pit[:, None]
            still[alive] = np.where(np.abs(x[alive, 1:1 + nq] - before).max(1) < 1e-6, still[alive] + 1, 0)
            ev = pit | got.any(1) | (rm != room) | (opened >= 0)
            for j in np.flatnonzero(ev):
                out[alive[j]] = DEAD if pit[j] else (int(rm[j]), int(opened[j]), int((cross[j] << np.arange(sim.NF)).sum()), int((got[j] << np.arange(G.NI)).sum()))
            alive = alive[~ev & (still[alive] < 5)]
            if not len(alive):
                break
        return out


def after(spec, s, out):
    """The abstract state after an outcome; None if dead."""
    if out == DEAD:
        return None
    if len(out) == 1:
        return s
    room, keys, doors, flaps, gone, end = s
    rm, opened, fl, got = out
    if opened >= 0:
        doors, keys = doors | 1 << opened, keys - 1
    for i in range(len(spec.items)):
        if got >> i & 1:
            if spec.items[i][2] == G.KEY:
                keys = min(keys + 1, G.KMAX)
            elif end < 0:
                end = spec.items[i][2]
    return (rm, keys, doors, flaps | fl, gone | got, end)


def springs(spec):
    """The stiff flaps: a factor of 4 to 32 on each spring, fixed by the level's seed (range chosen on training levels)."""
    return np.exp(np.random.default_rng([spec.seed, 7]).uniform(np.log(4), np.log(32), sim.NF))


def place(spec, s, o):
    room, keys, doors, flaps, gone, _ = s
    near = [lk for lk in spec.links if room in (lk.a, lk.b)]
    d = sum(1 << lk.door for lk in near if lk.kind == "door" and doors >> lk.door & 1)
    f = sum(1 << lk.flap for lk in near if lk.kind == "flap" and flaps >> lk.flap & 1)
    g = sum(1 << i for i, it in enumerate(spec.items) if it[3] == room and gone >> i & 1)
    return (room, o, d, f, g)


def start_point(spec, s):
    """The point nearest to the middle of the room that is clear of the items left (0.6) and of pits (0.4)."""
    x0, y0, x1, y1 = spec.room_box(s[0])
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    g = np.stack(np.meshgrid(np.linspace(-1.4, 1.4, 29), np.linspace(-1.4, 1.4, 29)), -1).reshape(-1, 2)
    g = c + g[np.argsort(np.linalg.norm(g, axis=1), kind="stable")]
    for i, it in enumerate(spec.items):
        if it[3] == s[0] and not s[4] >> i & 1:
            g = g[np.linalg.norm(g - np.array(it[:2]), axis=1) > 0.6]
    for r in spec.pits:
        g = g[L.rect_dist(g[:, 0], g[:, 1], r) > 0.4]
    return g[0]


def explore(sims, spec, who, places, stiff=1.0):
    """Try every option in every abstract state that some simulator can reach."""
    sims.level(spec, stiff)
    s0 = A.start(spec)
    seen, todo = {s0}, [s0]
    while todo:
        s = todo.pop()
        for o in A.options(spec, s):
            q = place(spec, s, o)
            if q not in places:
                places[q] = sims.tries(s, o, start_point(spec, s), who)
            for out in set(places[q]):
                t = after(spec, s, out)
                if t is not None and t not in seen:
                    seen.add(t)
                    if t[A.END] < 0:
                        todo.append(t)
    return seen


__all__ = ["Sims", "draw", "compile_sim", "after", "place", "start_point", "explore", "springs", "STALL", "DEAD", "NO_PATH", "MAXT"]
