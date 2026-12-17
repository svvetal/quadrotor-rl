# Learning to Fly Under Uncertainty

Adaptive end-to-end control of a 3D Crazyflie-scale quadrotor (27 g, 100 Hz) with PPO and SAC, built on the
CMU 16-665 Air Mobility course simulator (3D quadrotor only). Learned policies are compared head to head with the
course's classical controllers (cascaded PD, PD + integral) plus L1 adaptive and Neural-Fly-style control, on a
fixed suite of 5 tasks x 9 conditions (wind, random physics, payload, weak motors, delay).

**Status:** complete (Stages 0-6). **Report:** [paper/corl/report.pdf](paper/corl/report.pdf) (CoRL format) ·
**Full robustness table:** [results/summary_final.md](results/summary_final.md)

**Headline results**
- Under randomised physics (mass, inertia, motors, lag, delay, wind), the history-only RMA students crash in 10% of
  flights vs 20% for cascaded PD and 30% for L1 adaptive, with median tracking error 0.12 m vs 0.29-0.41 m.
- The deployable RMA student, which sees only 0.5 s of state-action history, matches its privileged teacher.
- An end-to-end PPO racer laps a 7-gate course in **3.88 s**, 35% faster than the fastest spline + cascaded PD (5.93 s).
- Honest limits: nominal-only RL is *less* robust than PD; every controller fails on the fast figure-8, helix take-off
  with a 1.4x payload, and delays beyond the training range; racers trained without randomisation are brittle.

## Videos

**Gate racing: PPO racer (3.88 s/lap) vs spline + cascaded PD (5.93 s/lap)**

![Gate racing](results/figures/stage5_race_ppo_ctbr_vs_spline_pd.gif)

**Figure-8 with a 1.4x payload: PPO + L1 input stays on track (0.086 m) while cascaded PD drifts (0.508 m)**

![Figure-8 with payload](results/figures/stage3_figure8_payload_ppo_l1_vs_classical.gif)

**Random trajectory in strong wind: RMA student (history only) vs cascaded PD**

![RMA student in wind](results/figures/stage3_random_wind_rma_student.gif)

**Nominal conditions: PPO (thrust + body rates) vs the course's cascaded PD**

| Helix | Figure-8 |
|---|---|
| ![Helix](results/figures/stage1_helix_ppo_ctbr_vs_cascaded.gif) | ![Figure-8](results/figures/stage1_figure8.gif) |

Full-resolution MP4s are in [`results/videos/`](results/videos/).

## MeshCat videos

The same five scenes rendered in MeshCat with the Crazyflie 2 mesh from the course simulator
(`course_sim/crazyflie2.stl`, drawn 3x size so it stays visible). Click a GIF for the MP4.
Rendered by [`scripts/render_meshcat.py`](scripts/render_meshcat.py) (headless Chrome capture).

Interactive 3D replays (orbit, zoom, scrub) of the same flights: open any `results/meshcat/*.html` in a browser after downloading it. Re-render with `scripts/meshcat_video.py`.

| | |
|---|---|
| [![MeshCat gate racing](results/figures/meshcat/stage5_race_ppo_ctbr_vs_spline_pd.gif)](results/videos/meshcat/stage5_race_ppo_ctbr_vs_spline_pd.mp4) | [![MeshCat figure-8 with payload](results/figures/meshcat/stage3_figure8_payload_ppo_l1_vs_classical.gif)](results/videos/meshcat/stage3_figure8_payload_ppo_l1_vs_classical.mp4) |
| **Gate racing:** PPO racer (blue) vs spline + cascaded PD (red) | **Figure-8, 1.4x payload:** PPO + L1 input vs cascaded PD and L1 adaptive |
| [![MeshCat RMA student in wind](results/figures/meshcat/stage3_random_wind_rma_student.gif)](results/videos/meshcat/stage3_random_wind_rma_student.mp4) | [![MeshCat helix](results/figures/meshcat/stage1_helix_ppo_ctbr_vs_cascaded.gif)](results/videos/meshcat/stage1_helix_ppo_ctbr_vs_cascaded.mp4) |
| **Random trajectory, strong wind:** RMA student (history only) vs cascaded PD | **Helix, nominal:** PPO thrust + rates vs cascaded PD |
| [![MeshCat figure-8](results/figures/meshcat/stage1_figure8.gif)](results/videos/meshcat/stage1_figure8.mp4) | |
| **Figure-8, nominal:** cascaded PD vs PPO (thrust + rates, rotor thrusts) | |

## How it works

```
course_sim/quadrotor.py     original 16-665 3D dynamics + cascaded PD (as submitted)
        │  ported, batched (matches to 1e-9)
        ▼
quadrl/dynamics.py          N drones in numpy, randomisable mass / inertia / motors / lag / delay / wind
        │
        ▼
quadrl/env.py               SB3 VecEnv, 256 drones; actions: 4 rotor thrusts (srt) or thrust + body rates (ctbr)
        │                   obs: base | + L1 disturbance estimate (l1) | + privileged params (priv, RMA teacher)
        ▼
scripts/train.py            PPO (CPU) / SAC (GPU)  →  runs/<name>/best_model.zip
scripts/train_adaptation.py RMA phase 2: 1-D CNN on 0.5 s history → latent z (student)
scripts/train_race.py       gate-racing PPO
        │
        ▼
quadrl/evaluate.py          fixed suite: {helix, figure-8, random} × {nominal, wind, payload, weak motor, delay, DR}
scripts/evaluate_*.py       → results/*.json → results/summary_*.md, results/videos/
```

**Stages:**

0. Batched simulator port and classical baselines: cascaded PD, PD + integral, L1 adaptive,
   and Neural-Fly-style.
1. PPO and SAC under nominal conditions, comparing the two action spaces.
2. Domain randomisation of mass, inertia, motors, lag and wind.
3. Adaptation. One approach is a DATT-style L1 disturbance-estimate input. The other is RMA,
   which trains a privileged teacher and then a history-only student.
4. Robustness stress tests.
5. Gate racing.
6. Report.

## Layout

| Path | What |
| --- | --- |
| `course_sim/` | Original course sim as submitted: `quadrotor.py` (dynamics, cascaded PD, PD + integral), `math_utils.py`, `crazyflie2.stl` |
| `docs/WORKFLOW.md` | Project plan: stages, deliverables, review gates |
| `quadrl/dynamics.py` | Batched numpy version of the course dynamics (matches `course_sim` to 1e-9, see `tests/`), plus randomisable mass/inertia/motors/lag/delay and wind |
| `quadrl/trajectories.py` | Hover, course helix, figure-8, random smooth references with analytic v, a |
| `quadrl/controllers.py` | Batched baselines: cascaded PD, PD + integral, L1 adaptive |
| `quadrl/env.py` | SB3 VecEnv: N drones, actions = 4 rotor thrusts (`srt`) or thrust + body rates (`ctbr`) |
| `quadrl/evaluate.py` | Fixed evaluation suite (tasks x conditions) shared by all controllers |
| `scripts/train.py` | PPO / SAC training |
| `scripts/evaluate_baselines.py` | Classical baseline table |
| `scripts/run_queue.py` | Resource-capped job queue for the laptop |

## Results

Report: [`paper/corl/report.pdf`](paper/corl/report.pdf) ·
robustness summary: [`results/summary_final.md`](results/summary_final.md) · videos: `results/videos/`.

| Controller | Nominal crash / median RMSE | Stress (6 conditions) | Random physics |
|---|---|---|---|
| Cascaded PD (course) | 0% / 0.099 m | 24% / 0.310 m | 20% / 0.410 m |
| L1 adaptive | 0% / 0.098 m | 30% / 0.237 m | 30% / 0.286 m |
| Neural-Fly-style | 0% / 0.098 m | 32% / 0.272 m | 33% / 0.344 m |
| PPO thrust+rates, nominal only | 0% / 0.098 m | 52% / 0.429 m | 45% / 0.397 m |
| PPO thrust+rates, DR | 0% / 0.085 m | 25% / 0.155 m | 25% / 0.153 m |
| PPO thrust+rates, DR + L1 input | 0% / 0.095 m | 24% / 0.135 m | 15% / 0.115 m |
| RMA student (history only), rotor thrusts | 0% / 0.104 m | 31% / 0.161 m | 10% / 0.120 m |
| RMA student (history only), thrust+rates | 0% / 0.125 m | 16% / 0.203 m | 10% / 0.147 m |

Gate racing (50 two-lap races, `results/race/racers.json`): PPO thrust+rates 3.88 s/lap, PPO rotor thrusts 4.65 s,
fastest spline + cascaded PD that completes the course 5.93 s. Racers were trained without randomisation and finish
only 54% of races under random physics.

Limits: every controller crashes on the fast figure-8 and on helix take-off with a 1.4x payload; 30 ms delay + 40 ms
lag (outside the training range) breaks most policies.

Stages 0-6 are complete. Use `best_model.zip` (many PPO runs oscillate late in training). Reproduce tables with
`scripts/evaluate_policies.py --all --conditions all`, `scripts/aggregate.py`, `scripts/evaluate_race.py`.

`course_sim/quadrotor.py` is kept exactly as submitted (its `cascaded_control` gains are commented
out, so `python quadrotor.py 2` raises `NameError: K_P`); the working, batched port is in `quadrl/`.

Course handout PDF is kept locally only (git-ignored).

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/train.py --algo ppo --action ctbr --dr --wind random --obs l1 --steps 60000000 --name ppo_ctbr_l1_s0
.venv/bin/python scripts/evaluate_policies.py --all --conditions all
.venv/bin/python scripts/aggregate.py
.venv/bin/python scripts/evaluate_race.py
```

The full list of training jobs is in `jobs/laptop_v7.txt`. Training ran on a laptop
(16 cores, RTX 3050) through `scripts/run_queue.py`, which caps the number of jobs, memory
and CPU priority. PPO 60M steps takes about 2.5 to 3.5 h on 2 threads, and SAC 3M steps
about 1.5 h on the GPU.
