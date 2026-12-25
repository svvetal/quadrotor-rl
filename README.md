# Learning to Fly Under Uncertainty

**One neural network flies a 27 g quadrotor whose mass, motors, delay and wind it has never been told.**
It is trained with reinforcement learning in simulation, works out the hidden physics from its last 0.3 s of flight,
and crashes less than half as often as four classical controllers.

[Project page with videos](https://svvetal.github.io/quadrotor-rl/) · [Report (PDF)](https://svvetal.github.io/quadrotor-rl/project-report.pdf) · [References](#references)

![100 drones with random physics: cascaded PD on the left, the RL policy on the right](docs/gifs/swarm_figure8.gif)

*100 drones fly the same figure-8, each with its own random mass, inertia, motors, delay and wind. These are the first 100
flights of the test, not a selection.*

| | Best RL policy | Best classical | Tested on |
|---|---|---|---|
| **Crash rate, random physics** | **9.5%** (RMA student) | 24.3% (cascaded PD) | 1,500 flights per controller |
| **Tracking error, random physics** | **10.1 cm** (PPO + L1 input, 11.2% crashes) | 12.1 cm (Neural-Fly-style, 24.9% crashes) | median of completed flights |
| **Gate racing, lap time** | **3.88 s** | 5.93 s (spline + PD) | 1,000 two-lap races |

A crash means drifting more than 2 m off the path, flipping over, or spinning faster than 35 rad/s. Everything is in simulation.

## The problem

A classical quadrotor controller [[1, 2]](#references) is designed around one model of the drone. Add a payload, wear out a motor or delay the
commands, and that model is wrong. The controller has no way to know.

![Classical cascade compared with the learned policy](docs/figures/diagram_control_stack.svg)

I replaced the position and attitude loops with a policy trained on thousands of different simulated drones, and compared
it with four classical controllers: cascaded PD, PD with integral action, L1 adaptive control [[3]](#references) and a simplified
Neural-Fly [[4]](#references). Learned policies have flown quadrotors before [[5, 6]](#references); the question here is when they are safer.

## How it works

![Workflow: simulate, randomise, train, adapt, stress test](docs/figures/diagram_workflow.svg)

**The training loop.** The policy sees where it is, where it should be and what it last did, and outputs total thrust and
body rates 100 times a second. Every training flight draws new physics (domain randomisation [[7, 8]](#references)). Policies are trained with
PPO [[9]](#references) or SAC [[10]](#references) in Stable-Baselines3 [[11]](#references).

![Training loop: observation, policy, action, simulator, reward](docs/figures/diagram_rl_loop.svg)

**Adapting without being told.** This is Rapid Motor Adaptation (RMA) [[12]](#references). A teacher policy trains with access to the true
physics. A student then learns to estimate the same information from flight history alone, so it needs no extra sensors. It learns from flights it flies itself, as in DAgger [[13]](#references).

![RMA: teacher with true physics, student with history only](docs/figures/diagram_rma.svg)

## Results

### 1. Adaptation cuts crashes by more than half

![Crash rate and tracking error for nine controllers](docs/figures/robustness.svg)

- The history-only student crashes as rarely as the teacher that is told the true physics: 9.5% each.
- Classical adaptive control (L1, Neural-Fly-style) fixes tracking error but not crashes.
- PPO with an L1 disturbance estimate as an extra input [[14]](#references) is the best all-rounder. On flights both finish, it is more
  accurate than L1 adaptive control 78% of the time.
- The RMA student trades accuracy for safety: at 14.4 cm it tracks slightly worse than L1 adaptive control (12.7 cm).

### 2. It reacts to a payload in mid-air

![A payload is attached in flight](docs/gifs/payload_pickup.gif)

![Tracking error and adaptation latent while a payload is attached](docs/figures/payload_pickup.svg)

A 25% payload appears at 4 s and disappears at 9 s. The student's internal estimate covers 90% of its shift within 0.24 s.
Steady error under load is 3 cm, against 6 cm for L1 adaptive control and 32 cm for cascaded PD.

### 3. It races 35% faster than a spline tracker

![Gate race: PPO racer against spline and cascaded PD](docs/gifs/race.gif)

![Racing lines coloured by speed](docs/figures/race_lines.svg)

The racer gets a reward for progress towards the next gate, and no reference path [[15, 16]](#references). The baseline is a cubic spline through
the gate centres, sped up until cascaded PD can only just follow it.

### 4. Where it breaks

![Payload sweep](docs/figures/payload_sweep.svg)

- **Heavy payloads.** Past about 1.4 times the design mass, every controller starts to fail, because the motors run out of thrust.
- **Racing with random physics.** This is the main weakness. The racer trained on fixed physics and finishes only 51% of races when the physics
  varies. A slower spline (6.99 s per lap) finishes all of them.
- **Training on fixed physics.** Without randomisation, PPO crashes in 43.9% of random-physics flights, worse than PD.
- **Very aggressive paths.** Every controller crashes on the fast figure-8.
- **Simulation only, one training seed per policy.** Nothing here has flown on hardware.

## Future work

1. **A racer that adapts.** Train it on randomised physics and give it the student's history encoder, the two things that made
   the tracking policies safe. Then measure how much lap time the added robustness costs.
2. **Real flights** on a Crazyflie.
3. **Several training seeds** per method, to show how stable the ranking is.

## What I learned

1. **What the policy commands decides what it can learn.** With randomised physics alone, PPO crashed in 42.8% of flights when
   commanding rotor thrusts and 24.7% when commanding thrust and body rates, in line with an earlier benchmark [[17]](#references). The L1
   input helped clearly only with body rates; RMA helped with both.
2. **A plateau is not a failure.** The rotor-thrust RMA teacher crashed on nearly everything for about 17 million steps, then
   solved the task within three million more.
3. **Keep the best checkpoint, not the last.** PPO scores swing widely late in training.
4. **RL and classical control work well together.** Feeding a classical disturbance estimate into the policy gave the best balance of accuracy and safety.
5. **Small tests mislead.** My first suite used 10 to 20 flights per case. Re-testing on 1,500 flights confirmed the
   crash-rate gap but showed a much smaller accuracy gap over L1 adaptive control.

![Learning curves for two action spaces](docs/figures/learning_curves.svg)

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# test the saved policies: about 4 minutes on 4 CPU cores, no training needed
.venv/bin/python scripts/robustness_study.py montecarlo   # 1,500 random-physics flights per controller
.venv/bin/python scripts/robustness_study.py sweeps       # payload and delay sweeps
.venv/bin/python scripts/robustness_study.py pickup       # payload attached in flight
.venv/bin/python scripts/robustness_study.py race         # 1,000 races per racer

# earlier 5 task x 8 condition suite (appendix of the report)
.venv/bin/python scripts/evaluate_policies.py --all --conditions all && .venv/bin/python scripts/aggregate.py

# train one policy from scratch: about 3 hours on 2 CPU threads
.venv/bin/python scripts/train.py --algo ppo --action ctbr --dr --wind random --obs l1 --steps 60000000 --name my_policy
```

The full list of training jobs is in [`jobs/training_runs.txt`](jobs/training_runs.txt). All training ran on one laptop (16 cores, RTX 3050).

| Path | What it holds |
|---|---|
| `quadrl/` | batched simulator, RL environments, classical controllers, RMA, racing |
| `scripts/` | training, evaluation and the robustness study |
| `paper/corl/` | the report and its sources; figures come from `scripts/make_paper_figures.py` |
| `scripts/showcase/` | figures, diagrams and 3D videos on this page |
| `runs/` | trained policies, configs and learning curves |
| `results/` | every number quoted here, as JSON |
| `course_sim/` | the original single-drone simulator, which the batched version matches to 1e-9 |
| `docs/` | the project page |

## References

1. [Minimum Snap Trajectory Generation and Control for Quadrotors](https://doi.org/10.1109/ICRA.2011.5980409). D. Mellinger, V. Kumar. ICRA 2011.
2. [Geometric Tracking Control of a Quadrotor UAV on SE(3)](https://doi.org/10.1109/CDC.2010.5717652). T. Lee, M. Leok, N. H. McClamroch. CDC 2010.
3. [L1 Adaptive Control Theory: Guaranteed Robustness with Fast Adaptation](https://doi.org/10.1137/1.9780898719376). N. Hovakimyan, C. Cao. SIAM 2010.
4. [Neural-Fly Enables Rapid Learning for Agile Flight in Strong Winds](https://arxiv.org/abs/2205.06908). M. O'Connell, G. Shi, X. Shi, et al. Science Robotics 2022.
5. [Control of a Quadrotor with Reinforcement Learning](https://arxiv.org/abs/1707.05110). J. Hwangbo, I. Sa, R. Siegwart, M. Hutter. IEEE RA-L 2017.
6. [Sim-to-(Multi)-Real: Transfer of Low-Level Robust Control Policies to Multiple Quadrotors](https://arxiv.org/abs/1903.04628). A. Molchanov, T. Chen, W. Hönig, et al. IROS 2019.
7. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). J. Tobin, R. Fong, A. Ray, et al. IROS 2017.
8. [Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537). X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel. ICRA 2018.
9. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. arXiv 2017.
10. [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://arxiv.org/abs/1801.01290). T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. ICML 2018.
11. [Stable-Baselines3: Reliable Reinforcement Learning Implementations](https://jmlr.org/papers/v22/20-1364.html). A. Raffin, A. Hill, A. Gleave, et al. JMLR 2021.
12. [RMA: Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034). A. Kumar, Z. Fu, D. Pathak, J. Malik. RSS 2021.
13. [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686). S. Ross, G. Gordon, D. Bagnell. AISTATS 2011.
14. [DATT: Deep Adaptive Trajectory Tracking for Quadrotor Control](https://arxiv.org/abs/2310.09053). K. Huang, R. Rana, A. Spitzer, G. Shi, B. Boots. CoRL 2023.
15. [Reaching the Limit in Autonomous Racing: Optimal Control versus Reinforcement Learning](https://arxiv.org/abs/2310.10943). Y. Song, A. Romero, M. Müller, V. Koltun, D. Scaramuzza. Science Robotics 2023.
16. [Champion-Level Drone Racing Using Deep Reinforcement Learning](https://doi.org/10.1038/s41586-023-06419-4). E. Kaufmann, L. Bauersfeld, A. Loquercio, et al. Nature 2023.
17. [A Benchmark Comparison of Learned Control Policies for Agile Quadrotor Flight](https://arxiv.org/abs/2202.10796). E. Kaufmann, L. Bauersfeld, D. Scaramuzza. ICRA 2022.

The base simulator comes from CMU 16-665 Air Mobility.
