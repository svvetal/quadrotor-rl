"""Fly the saved checkpoints and write the flights that scene.html draws (one JSON per video).

    python scripts/showcase/dump_flights.py --out /tmp/flights

Flights are not hand-picked: single-drone scenes use flight 0, swarm scenes use the first 100 flights of the
Monte Carlo study (scripts/robustness_study.py), so the crash counts on screen can be checked against it.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import robustness_study as rs  # noqa: E402

GREY, ORANGE, BLUE, GREEN = "#6b7280", "#d9822b", "#1f6feb", "#0f8a6d"
EVERY = 4  # 100 Hz simulation -> 25 fps video


def pack(P, Q, **kw):
    return dict(p=np.asarray(P)[::EVERY].round(4).tolist(), q=np.asarray(Q)[::EVERY].round(4).tolist(), **kw)


def tracks(r):
    P, Q, D = (np.array([x[i] for x in r["pos"]]) for i in range(3))
    return P, Q, D


def race():
    from race_video import race_series
    s, ref, gates = race_series(ROOT / "runs" / "race_ppo_ctbr_s0")
    (_, P1, Q1), (_, P2, Q2) = s
    lab = [f"PPO racer, {len(P1) * .01 / 2:.2f} s per lap", f"Spline + cascaded PD, {len(P2) * .01 / 2:.2f} s per lap"]
    return dict(panels=[dict(drones=[pack(P1, Q1, color=BLUE, label=lab[0]), pack(P2, Q2, color=ORANGE, label=lab[1])],
                             ref=ref.tolist(), gates=[[*map(float, g), float(y)] for g, y in gates])],
                title="Two laps, seven gates, real time", cam=dict(at=[0, .1, .7], dist=7.6, elev=33, azim=-75, spin=1.5), scale=5)


def pickup():
    names = [("cascaded_pd", "Cascaded PD", GREY), ("l1_adaptive", "L1 adaptive control", ORANGE),
             ("ppo_ctbr_rma_student_s0", "RL policy (RMA student)", BLUE)]
    panels, lines = [], []
    for n, lab, c in names:
        r = rs.pickup_rollout(n, "figure8")
        P, Q, D = tracks(r)
        panels.append(dict(title=lab, ref=D[:, 0][:: 5].tolist(), drones=[pack(P[:, 0], Q[:, 0], color=c, payload=[rs.T_PICK, rs.T_DROP])]))
        lines.append(dict(color=c, label=lab, y=(r["trace"][:, 0] * 100)[::EVERY].round(2).tolist()))
    return dict(panels=panels, title="A 25% payload is attached at 4 s and released at 9 s. No controller is told.",
                chart=dict(label="tracking error (cm)", lines=lines, ymax=45, span=[rs.T_PICK, rs.T_DROP], note="payload attached"),
                cam=dict(at=[0, 0, -.2], dist=4.7, elev=24, azim=-80, spin=0), scale=4)


def swarm(task, title, cam):
    names = [("cascaded_pd", "Cascaded PD", GREY), ("ppo_ctbr_rma_student_s0", "RL policy (RMA student)", BLUE)]
    panels = []
    P0 = rs.sample_params(np.random.default_rng(rs.SEED), 500, rs.DR_RANGES, True)
    for n, lab, c in names:
        r = rs.fly(n, task, P0, rs.DR_WIND)
        P, Q, D = tracks(r)
        tr = r["trace"]
        dr = []
        for i in range(100):
            bad = np.flatnonzero(np.isnan(tr[:, i]))
            dr.append(pack(P[:, i], Q[:, i], color=c, crash=float(bad[0] * .01) if len(bad) else None))
        print(task, n, "crashes in first 100:", int(r["crash"][:100].sum()), "of 500:", int(r["crash"].sum()))
        panels.append(dict(title=lab, count=True, ref=D[::5, 0].tolist(), drones=dr))
    return dict(panels=panels, title=title, cam=cam, scale=1.6, swarm=True)


def wind():
    from quadrl.dynamics import Params
    from quadrl.evaluate import CONDITIONS
    names = [("cascaded_pd", "Cascaded PD", GREY), ("ppo_ctbr_l1_s0", "RL policy + L1 input", GREEN)]
    dr, lines = [], []
    for n, lab, c in names:
        r = rs.fly(n, "random", Params.nominal(20), CONDITIONS["strong_wind"].wind)
        P, Q, D = tracks(r)
        dr.append(pack(P[:, 0], Q[:, 0], color=c, label=lab))
        lines.append(dict(color=c, label=lab, y=(r["trace"][:, 0] * 100)[::EVERY].round(2).tolist()))
    a = D[:, 0]
    ce = ((a.min(0) + a.max(0)) / 2).tolist()
    return dict(panels=[dict(drones=dr, ref=a[::5].tolist())], title="Random trajectory in wind beyond the training range",
                chart=dict(label="tracking error (cm)", lines=lines, ymax=float(np.ceil(max(max(v for v in l["y"] if v == v) for l in lines) / 20) * 20)),
                cam=dict(at=ce, dist=1.55 * float((a.max(0) - a.min(0)).max()), elev=26, azim=-60, spin=4), scale=4)


SCENES = {
    "race": race, "payload_pickup": pickup, "strong_wind": wind,
    "swarm_figure8": lambda: swarm("figure8", "100 drones, each with its own random mass, inertia, motors, delay and wind",
                                   dict(at=[0, 0, -.3], dist=3.5, elev=30, azim=-80, spin=0)),
    "swarm_helix": lambda: swarm("helix", "The hardest task: helix take-off from rest, 100 random drones",
                                 dict(at=[0, -1, 1.5], dist=10.2, elev=10, azim=-80, spin=0, floor=-2.4)),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.scenes:
        d = SCENES[s]()
        d["frames"] = max(len(x["p"]) for p in d["panels"] for x in p["drones"])
        (a.out / f"{s}.json").write_text(json.dumps(d))
        print("wrote", s, d["frames"], "frames", flush=True)
