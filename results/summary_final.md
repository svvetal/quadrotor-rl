Crash rate averaged over tasks helix, figure-8 and random (10/10/20 flights) and median position RMSE over
(task, condition) cells. Stress = dr_random, course_tv_wind, strong_wind, payload_1.4x, weak_motor_0.7, delay_30ms_lag_40ms. Fast figure-8 is excluded (everything crashes).

| controller | nominal: crash / median RMSE | stress (6 conditions): crash / median RMSE | random physics (DR): crash / median RMSE |
|---|---|---|---|
| cascaded_pd (classical) | 0% / 0.099 m | 24% / 0.310 m | 20% / 0.410 m |
| cascaded_pid (classical) | 0% / 0.106 m | 25% / 0.268 m | 23% / 0.330 m |
| l1_adaptive (classical) | 0% / 0.098 m | 30% / 0.237 m | 30% / 0.286 m |
| neural_fly (classical) | 0% / 0.098 m | 32% / 0.272 m | 33% / 0.344 m |
| PPO thrust+rates, nominal (`ppo_ctbr_s0`) | 0% / 0.098 m | 52% / 0.429 m | 45% / 0.397 m |
| SAC rotor thrusts, nominal (`sac_srt_s0`) | 0% / 0.169 m | 37% / 0.271 m | 42% / 0.256 m |
| PPO rotor thrusts, DR (`ppo_srt_dr_s0`) | 37% / 0.114 m | 45% / 0.177 m | 43% / 0.147 m |
| PPO thrust+rates, DR (`ppo_ctbr_dr_s0`) | 0% / 0.085 m | 25% / 0.155 m | 25% / 0.153 m |
| SAC rotor thrusts, DR (`sac_srt_dr_s0`) | 20% / 0.196 m | 28% / 0.238 m | 32% / 0.230 m |
| SAC rotor thrusts, DR + L1 input (`sac_srt_l1_s0`) | 2% / 0.190 m | 34% / 0.189 m | 40% / 0.190 m |
| PPO rotor thrusts, DR + L1 input (`ppo_srt_l1_s0`) | 0% / 0.113 m | 43% / 0.196 m | 42% / 0.162 m |
| PPO thrust+rates, DR + L1 input (`ppo_ctbr_l1_s0`) | 0% / 0.095 m | 24% / 0.135 m | 15% / 0.115 m |
| RMA teacher (privileged), rotor thrusts (`ppo_srt_rma_s0`) | 0% / 0.108 m | 27% / 0.157 m | 13% / 0.122 m |
| RMA teacher (privileged), thrust+rates (`ppo_ctbr_rma_s0`) | 0% / 0.124 m | 17% / 0.164 m | 10% / 0.148 m |
| RMA student (history only), rotor thrusts (`ppo_srt_rma_student_s0`) | 0% / 0.104 m | 31% / 0.161 m | 10% / 0.120 m |
| RMA student (history only), thrust+rates (`ppo_ctbr_rma_student_s0`) | 0% / 0.125 m | 16% / 0.203 m | 10% / 0.147 m |
