# quadrotor-rl

Learning-based control of a 3D Crazyflie-scale quadrotor with PPO and SAC, built on the
CMU 16-665 Air Mobility course simulator (3D quadrotor only; the 2D drone is not used).

Working title: **Learning to fly under uncertainty: adaptive end-to-end quadrotor control with PPO and SAC.**

## Layout

| Path | What |
| --- | --- |
| `course_sim/` | Original course sim as submitted: `quadrotor.py` (dynamics, cascaded PD, PD + integral), `math_utils.py`, `crazyflie2.stl` |
| `docs/WORKFLOW.md` | Project plan: stages, deliverables, review gates |
| `quadrl/` | (Stage 0) Gymnasium env, batched PyTorch sim, trajectories, baselines |
| `scripts/` | (Stage 0+) training, evaluation, video recording, job queue |

## Status

- Stage 0 (sim port and baselines): not started. Waiting for go-ahead.

Known issue in `course_sim/quadrotor.py`: the gains in `cascaded_control` are commented out,
so `python quadrotor.py 2` raises `NameError: K_P`. Fixed in Stage 0.

Course handout PDF is kept locally only (git-ignored).
