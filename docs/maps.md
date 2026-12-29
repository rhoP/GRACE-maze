# Maps of events under randomised simulators

Started 2026-12-29 (laptop). Question: how much of a map learned or computed in simulation holds on a robot whose numbers
are not known? Direction: "Few maps, many simulators" in `05_directions/04_robotics_and_control`.

## 1. Setup (`maze/vary.py`, `scripts/maps.py`)

- **Simulator:** the maze's MuJoCo model with other mass, damping and motor strength (log-uniform between 1/f and f times
  the original) and a delay of 0, 1 or 2 control ticks (0.1 s each) before the motors.
- **Place:** (room, option, what is closed and what is left in the room). One **try** starts at rest near the middle of the
  room; the maze's own scripted controller, tuned for the original numbers, runs the option for at most 240 ticks. The
  outcome is the first event (expected or not), death in a pit, or nothing.
- **Map** of a simulator: its outcomes at all places.
- **Two courses:** *plain* (the maze as it is) and *stiff* (the spring of each flap is 4 to 32 times the original, fixed by
  the level's seed and known to every simulator, as from a data sheet).
- **Physics:** the same model in C MuJoCo, with the game's rules repeated in numpy. `maps.py check` against the original game
  (MJX, numbers patched in): 1,632 of 1,632 tries on two training levels have the same outcome, on both courses, and also
  with speed limit 2.0.

## 2. Fixed before the test levels were run (2026-12-29)

- **From the training levels (`mtrain` 0–3):** on the plain course nearly every simulator has the same map, even at f = 3 or
  with twice the speed. So the old pass mark (1,000 simulators, fewer than 50 maps, fewer than 10 tries) is met there but
  says nothing: it has no lower limit. The stiff course was added for this reason. Its spring range was chosen on `mtrain`
  so that some simulators open a flap and others do not (2 to 6 maps on these four levels).
- **Test runs:** plain, f = 2, levels 0–4 of `mtest`, `mpref`, `mbig`; stiff, f = 1.5 and f = 2, levels 0–9 of each.
  1,000 simulators, 200 fresh ones as robots, 200 with numbers within 1.5 f.
- **Pass mark:** as before, on the stiff course; and at least half of the stiff levels at f = 2 have more than one map.
- **Expected:** plain: one map in at least 12 of 15 levels. Stiff, f = 2: median 3 to 8 maps, at most 4 tries.
- **Also counted:** in how many levels not knowing the simulator is free (theorem, §3), what the plan of the original
  simulator loses, how many tries it takes until not knowing is free, and whether tries notice that no simulator fits when
  the flaps differ from the data sheet by up to 30%.

## 3. Theorem (`maze/unknown.py`, `scripts/free.py`)

best_u(x) is the best payoff that can still be reached from x under simulator u; B is the set of simulators that fit everything
seen so far. (x, B) is **free** if some strategy ends under every u in B and takes only steps that keep best_u for every u still
possible. If best_u(start) > 0 for all u, the best average payoff without knowing u equals the one with knowing it exactly if
the start is free. Only the maps count: simulators with the same map are one unknown. Proof, prior work and the other readings
(late wish, hidden condition, late rule): `05_directions/04_robotics_and_control/11_when_not_knowing_is_free.md`.

`scripts/free.py` (about 20 s): no violation in 6,000 random worlds; the deadline of GRACE's F5 and the late rule come out as
special cases on 700 of 700 random graphs each; the weakest and the strongest robot decide for all between only if the strategy
never tells these two apart (0 failures in 2,805 worlds, otherwise 26 in 540); the question is NP-hard already without chance (600
of 600 formulas).

**With chance** (`maze/chance.py`, `scripts/free_chance.py`, about 100 s with 4 processes): change the probabilities of world u to
P(y | x, a) best_u(y) / best_u(x). Then the payoff of any strategy under u is best_u(start) times its chance to reach an end in the changed world. So not knowing
costs *nothing* if one strategy ends with probability 1 in all changed worlds, and *as little as one likes* if this holds up to every e > 0; the two differ, because a
robot can test for ever without being certain. Checks: 0 differences from the old solver on 3,000 worlds without chance, from trying all strategies on 1,500 small
worlds, from the losses after 800 steps on 1,500 worlds with two unknowns, and from whole histories on 3,000 worlds with bounded runs.

In a level the robot may always give up (payoff 0.01), death pays 0, goals pay 1 / 0.6 / 0.3.

## 4. Results on the test levels

Run on 2026-12-29, 75 runs (`scripts/maps_count.py`; `-v` lists the levels). The two stiff rows are the same 30 levels and springs.

| Course, numbers within a factor of | plain, 2 | stiff, 1.5 | stiff, 2 |
|---|---|---|---|
| Levels | 15 | 30 | 30 |
| Places per level; where simulators differ | 33; 0.3 | 35; 1.7 | 35; 2.6 |
| Levels with one map only | **13** | 10 | 5 |
| Maps among 1,000 simulators: median, most | 1, 2 | 2, 5 | **3, 6** |
| Tries until the map is known: mean, most | 0.1, 1 | 1.0, 3 | **1.4, 3** |
| Fresh robots (200 per level) whose map no simulator has | 0 | 0 | 0 |
| Levels in which not knowing the simulator is free | 15 | 30 | **30** |
| Levels with several maps, all six rankings: cases, free | 12, 12 | 120, 120 | 150, **150** |
| Of these, trusting the original simulator loses in | 0 | 27 (23%) | **31 (21%)** |
| There: mean loss, share of the simulators | – | 0.08, 15% | 0.14, 25% |
| Outcome changes if the start is off by up to 0.1 | 0.02% | 0.6% | 0.7% |

- **Pass mark met** (fewer than 50 maps, fewer than 10 tries, more than one map in at least half of the stiff levels: 25 of 30), and the numbers
  written down before the runs held: one map in at least 12 of 15 plain levels, a median of 3 to 8 maps, at most 4 tries.
- **On the plain course the plan carries over as it is.** The scripted skill brakes and corrects, so the numbers of the robot do not show.
- **On the stiff course the maps differ, and still no test is needed:** in every case some plan loses nothing on any of the robots. Planning on
  the original simulator, with corrections after every surprise, loses in about a fifth of the cases.
- The value without knowing and the free test agree in all 75 runs.
- The maps are ordered from the weakest to the strongest robot in 69 of 75 runs.
- **Are all simulators wrong? Hardly tested.** With flaps up to 30% off the data sheet only 30 of 12,000 robots have a map that no simulator has. The tries that
  find the map notice none of them, five more at random places 4, five more at places where simulators with a wider range disagree all 30. This
  is a hint for where to look, no more.
- No try ended in a pit, so the only danger here is being trapped behind a flap.
- The six rankings, the order of the maps and the share of pits were added after the first runs had come in.

## 5. Without physics: 974 training levels (`scripts/maps_abstract.py`)

Not planned before the runs; added because 30 levels are few. Every flap opens or not, everything else goes as intended; all six
rankings of the goals, so 5,844 cases. *Ordered*: each flap needs some strength, one robot per strength. *Any*: every subset of
the flaps may be the one that opens. "Trusting" = plan on the map of the middle robot, correct it after every surprise, plan
again.

| | Not knowing the robot is free | Trusting the middle robot loses | there: mean loss, share of robots | of these cases, a plan without loss and without tests exists |
|---|---|---|---|---|
| ordered | 98.6% | 18.6% | 0.19, 30% | **92%** |
| any | 97.1% | 22.9% | 0.27, 43% | **87%** |

Where it is not free, no plan avoids a loss of about 0.1, and 1.4 (ordered) or 1.8 (any) tries make it free.

- **So on these levels the gain lies in the right plan, not in testing.** That plan is the best average plan over all robots; ideal
  domain randomisation with memory would find it too. New here is the exact answer whether it loses anything.
- The mazes were made for late wishes, not for this question. A course that needs tests has to be designed.

## 6. A rough wheeled robot (`scripts/maps_toy.py`)

Ramps, steps and short platforms with formulas instead of a simulator; 20,000 random robots with four numbers each.

| Places | Maps | Tries until the map is known | Places the middle robot gets wrong |
|---|---|---|---|
| 8 | 18 | 3.8 | 23% |
| 16 | 53 | 5.2 | 23% |
| 32 | 178 | 6.8 | 22% |

If friction differs from place to place by ±0.15, no simulator has the robot's map on 21% of the courses. The tries that find the map notice
this in 0% of these, five more tries at places where all simulators left agree in 39%.
