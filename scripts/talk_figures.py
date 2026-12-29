"""Talk GIFs, as for the bomber (``../GRACE-bomber/scripts/talk_figures.py``): the learned hierarchy (G+lv) against
flat PPO (A) on the same level. The level is the first in the split where flat A makes a mistake (a Φmax drop) and
still reaches a goal while G+lv reaches the best goal still possible; among those, the one with the largest payoff gap.

    PYTHONPATH=. python scripts/talk_figures.py --out <talk>/figures/grace_maze --run runs/final2/seed5
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from maze import abstract as A
from maze import envs as E
from maze import game as G
from maze import hier as Hh
from maze import levels as L
from maze import manager as M
from maze import oracle as O
from maze import render as R
from maze import sim
from maze.ppo import ActorCritic

sys.path.insert(0, str(Path(__file__).parent))
from figures import skill_episode  # noqa: E402

BUDGET = {"mtest": 1500, "mpref": 1500, "mbig": 2500}


def load(path: Path):
    with open(path, "rb") as f:
        return jax.tree_util.tree_map(jnp.asarray, pickle.load(f))


def flat_episode(spec, p, params, width: int, budget: int):
    """Flat A tick by tick (mean action, no check), as in ``hier.eval_flat``."""
    lv = L.to_level(spec)
    net = ActorCritic(n_actions=G.N_ACT, width=width)
    pj = jnp.asarray(p, jnp.float32)
    step = jax.jit(lambda st: G.step(lv, st, net.apply(params, E.flat_obs(lv, st, pj))[0][0]))
    st = G.initial(lv)
    states = [st]
    while not bool(G.done(st)) and len(states) <= budget:
        st = step(st)
        states.append(st)
    return states


def account(spec, p, g, states):
    """Φmax drops (tick indices), the end goal and the payoff."""
    drops, prev = [], g.phi(A.start(spec), p)
    for i, st in enumerate(states):
        s = O.abstract_of(st)
        v = g.phi(s, p) if s is not None else 0.0
        if v < prev - 1e-9:
            drops.append(i)
        prev = v
    end = int(states[-1].end)
    return {"ticks": len(states) - 1, "drops": drops, "end": "ABC"[end] if end >= 0 else None,
            "payoff": float(p[end]) if end >= 0 else 0.0, "alive": bool(states[-1].alive)}


def gif(spec, states, path: Path, label: str, scale: int = 3, every: int = 2, fps: int = 20):
    font = ImageFont.load_default(size=13 * scale // 2)
    bold = ImageFont.load_default(size=16 * scale // 2)
    head = 22 * scale // 2
    trail, frames = [], []
    for i, st in enumerate(states):
        trail.append(np.asarray(st.qpos)[:2])
        if i % every and i != len(states) - 1:
            continue
        img = Image.fromarray(R.frame(spec, st, trail))
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
        canvas = Image.new("RGB", (img.width, img.height + head), (255, 255, 255))
        canvas.paste(img, (0, head))
        d = ImageDraw.Draw(canvas)
        d.text((6, head // 2), f"{label}   t = {i / 10:.1f} s", fill=(30, 30, 30), font=font, anchor="lm")
        top = spec.gh * sim.R
        for j, (x, y, k, _) in enumerate(spec.items):  # goal letters next to the goals still there
            if k != G.KEY and not (int(st.gone) >> j) & 1:
                d.text((x / R.PX * scale, (top - y - 0.3) / R.PX * scale + head), "ABC"[k], fill=(20, 20, 20),
                       font=bold, anchor="mb", stroke_width=2, stroke_fill=(255, 255, 255))
        frames.append(canvas)
    frames += [frames[-1]] * fps  # hold the last frame for a second
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="mpref")
    ap.add_argument("--n", type=int, default=50, help="evaluation levels to search")
    ap.add_argument("--index", type=int, default=-1, help="a fixed level instead of the search")
    a = ap.parse_args()
    out, run = Path(a.out), Path(a.run)
    out.mkdir(parents=True, exist_ok=True)
    width = json.loads((run / "result.json").read_text())["args"]["width"]
    skill, flat = load(run / "skill.pkl"), load(run / "flat.pkl")
    mgr = M.Manager(0)
    mgr.params = load(run / "manager.pkl")
    budget = BUDGET[a.split]

    pairs = L.make_split(a.split, a.n)
    if a.index >= 0:
        cands = [a.index]
    else:
        res = Hh.eval_flat(flat, pairs, False, budget, width=width)
        cands = [i for i, r in enumerate(res) if r["mistake"] and r["success"]]
        print("flat mistakes that still reach a goal:", cands)
    best = None
    for idx in cands:
        spec, rank = pairs[idx]
        p = L.payoff(rank)
        g = A.Graph(spec)
        v0 = g.phi(A.start(spec), p)
        hs = skill_episode(spec, p, skill, mgr, width, budget)
        h = account(spec, p, g, hs)
        if a.index < 0 and (h["drops"] or h["payoff"] < v0 - 1e-9):
            continue
        fs = flat_episode(spec, p, flat, width, budget)
        f = account(spec, p, g, fs)
        print(idx, "best", v0, "hierarchy", h["end"], h["payoff"], "flat", f["end"], f["payoff"])
        if best is None or h["payoff"] - f["payoff"] > best[0]:
            best = (h["payoff"] - f["payoff"], idx, spec, p, v0, hs, h, fs, f)
    if best is None:
        print("no level found where the hierarchy is right and flat A is wrong")
        return
    _, idx, spec, p, v0, hs, h, fs, f = best
    pay = "  ".join(f"{'ABC'[k]} = {p[k]:.1f}" for k in range(3))
    gif(spec, hs, out / "hierarchy.gif", f"hierarchy: reaches {h['end']} = {h['payoff']:.1f}   ({pay})")
    gif(spec, fs, out / "flat.gif", f"flat PPO: reaches {f['end']} = {f['payoff']:.1f}   ({pay})")
    summary = {"split": a.split, "index": idx, "run": str(run), "payoff": [float(v) for v in p],
               "best_possible": float(v0), "hierarchy": h, "flat": f}
    (out / "episodes.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
