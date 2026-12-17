"""Record MeshCat videos of the flights, with the course's Crazyflie mesh (course_sim/crazyflie2.stl).

Each controller's drone is a coloured Crazyflie (scaled up so it is visible at room scale) with a trail,
the reference is grey, and racing gates are orange rings. Frames are captured from a headless Chromium
looking at the MeshCat server and encoded with ffmpeg. An interactive static HTML scene is saved too.

    python scripts/meshcat_video.py --task figure8 --cond payload_1.4x --runs runs/ppo_ctbr_l1_s0 \
        --baselines cascaded_pd --out results/meshcat/figure8_payload.mp4
    python scripts/meshcat_video.py --race runs/race_ppo_ctbr_s0 --out results/meshcat/race.mp4
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import meshcat  # noqa: E402
import meshcat.geometry as g  # noqa: E402
import meshcat.transformations as tf  # noqa: E402

from quadrl.dynamics import NOM  # noqa: E402

STL = ROOT / "course_sim" / "crazyflie2.stl"
COLORS = [0x1F77B4, 0xD62728, 0x2CA02C, 0x9467BD]
CSS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def pretty(name):
    return {"cascaded_pd": "cascaded PD (course)", "cascaded_pid": "PD + integral", "l1_adaptive": "L1 adaptive",
            "neural_fly": "Neural-Fly-style", "ppo_ctbr_l1_s0": "PPO + L1 input", "ppo_ctbr_dr_s0": "PPO + DR",
            "ppo_ctbr_s0": "PPO (thrust + rates)", "ppo_srt_rma_student_s0": "RMA student (history only)",
            "ppo_ctbr_rma_student_s0": "RMA student (history only)"}.get(name, name)


def gate_ring(r=0.5, n=48):
    t = np.linspace(0, 2 * np.pi, n + 1)
    return np.stack([np.zeros_like(t), r * np.cos(t), r * np.sin(t)])  # ring in the gate's y-z plane


def build(vis, series, ref, gates, scale):
    vis.delete()
    vis["/Background"].set_property("top_color", [0.93, 0.95, 0.98])
    vis["/Background"].set_property("bottom_color", [0.80, 0.84, 0.90])
    vis["/Grid"].set_property("visible", True)
    vis["/Axes"].set_property("visible", False)
    vis["ref"].set_object(g.Line(g.PointsGeometry(ref.T.astype(np.float32)),
                                 g.LineBasicMaterial(color=0x777777, linewidth=2)))
    for i, (c, yaw) in enumerate(gates or []):
        vis[f"gates/{i}"].set_object(g.Line(g.PointsGeometry(gate_ring().astype(np.float32)),
                                            g.LineBasicMaterial(color=0xFF9900, linewidth=6)))
        vis[f"gates/{i}"].set_transform(tf.translation_matrix(c).dot(tf.rotation_matrix(yaw, [0, 0, 1])))
    mesh = g.StlMeshGeometry.from_file(str(STL))
    for k, _ in enumerate(series):
        vis[f"drone{k}/body"].set_object(mesh, g.MeshLambertMaterial(color=COLORS[k]))
        vis[f"drone{k}/body"].set_transform(tf.scale_matrix(scale))


def set_frame(vis, series, t, trail=300):
    for k, (_, P, Q) in enumerate(series):
        i = min(t, len(P) - 1)
        if not np.all(np.isfinite(P[i])):
            continue
        vis[f"drone{k}"].set_transform(tf.translation_matrix(P[i]).dot(tf.quaternion_matrix(Q[i])))
        seg = P[max(0, i - trail):i + 1]
        seg = seg[np.all(np.isfinite(seg), 1)]
        if len(seg) > 1:
            vis[f"trail{k}"].set_object(g.Line(g.PointsGeometry(seg.T.astype(np.float32)),
                                               g.LineBasicMaterial(color=COLORS[k], linewidth=3)))


def camera(vis, center, dist, elev=30, azim=-60):
    e, a = np.radians(elev), np.radians(azim)
    # MeshCat's camera looks along -x of /Cameras/default/rotated (y-up); place it via the default frame
    vis["/Cameras/default"].set_transform(tf.translation_matrix(center))
    pos = dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    # the rotated frame is y-up: (x, y, z)_world -> (x, z, -y)
    vis["/Cameras/default/rotated/<object>"].set_property("position", [pos[0], pos[2], -pos[1]])


def static_html(vis, series, path, stride=2):
    anim = meshcat.animation.Animation(default_framerate=int(1 / (NOM.dt * stride)))
    T = max(len(s[1]) for s in series)
    for f, t in enumerate(range(0, T, stride)):
        with anim.at_frame(vis, f) as fr:
            for k, (_, P, Q) in enumerate(series):
                i = min(t, len(P) - 1)
                if np.all(np.isfinite(P[i])):
                    fr[f"drone{k}"].set_transform(tf.translation_matrix(P[i]).dot(tf.quaternion_matrix(Q[i])))
    for k in range(len(series)):
        vis[f"trail{k}"].delete()
    vis.set_animation(anim, play=True, repetitions=0)
    path.write_text(vis.static_html())


def legend_html(title, series):
    rows = "".join(f'<div><span style="color:{CSS[k]};font-size:22px">&#9632;</span> {n}</div>'
                   for k, (n, _, _) in enumerate(series))
    return (f'<div id="lg" style="position:fixed;left:14px;top:10px;font:15px sans-serif;background:#ffffffcc;'
            f'padding:8px 12px;border-radius:6px;z-index:10"><b>{title}</b><div id="tt"></div>{rows}'
            '<div><span style="color:#777;font-size:22px">&#8212;</span> reference</div></div>')


def record(series, ref, gates, title, out, scale, center, dist, fps=25, elev=30, azim=-60):
    from playwright.sync_api import sync_playwright  # noqa: PLC0415
    vis = meshcat.Visualizer()
    build(vis, series, ref, gates, scale)
    camera(vis, center, dist, elev, azim)
    stride = int(round(1 / (fps * NOM.dt)))
    T = max(len(s[1]) for s in series)
    tmp = pathlib.Path(tempfile.mkdtemp())
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 960, "height": 720})
        pg.goto(vis.url())
        pg.wait_for_timeout(3000)
        pg.evaluate("h => document.body.insertAdjacentHTML('beforeend', h)", legend_html(title, series))
        pg.evaluate("() => { const c = document.querySelector('.dg.main'); if (c) c.style.display = 'none'; }")
        camera(vis, center, dist, elev, azim)
        pg.wait_for_timeout(500)
        for f, t in enumerate(range(0, T, stride)):
            set_frame(vis, series, t)
            pg.evaluate("s => document.getElementById('tt').textContent = s", f"t = {t * NOM.dt:4.2f} s")
            time.sleep(0.03)
            pg.wait_for_timeout(40)
            (tmp / f"{f:05d}.jpg").write_bytes(pg.screenshot(type="jpeg", quality=90))  # canvas + HTML legend
        b.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(tmp / "%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)], check=True)
    static_html(vis, series, out.with_suffix(".html"))
    print("wrote", out, "and", out.with_suffix(".html"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="helix")
    ap.add_argument("--cond", default="nominal")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--baselines", nargs="*", default=["cascaded_pd"])
    ap.add_argument("--race", default=None)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--scale", type=float, default=3.0, help="drone mesh scale-up for visibility")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.race:
        from race_video import race_series  # noqa: PLC0415
        series, ref, gates = race_series(pathlib.Path(a.race))
        record(series, ref, gates, a.title or "Gate racing (2 laps)", a.out, max(a.scale, 4.0),
               center=[0, 0, 0.8], dist=7.5, elev=40)
        return
    from render_flight import rollout_tracking  # noqa: PLC0415
    res = rollout_tracking(a.task, a.cond, a.runs, a.baselines, a.seed)
    n = int(a.seconds / NOM.dt)
    series = [(pretty(name), r["traj"]["p"][0, :n], r["traj"]["q"][0, :n]) for name, r in res]
    ref = res[0][1]["traj"]["p_d"][0, :n]
    allp = np.concatenate([ref] + [s[1] for s in series])
    allp = allp[np.all(np.isfinite(allp), 1)]
    c = (allp.min(0) + allp.max(0)) / 2
    span = float(np.max(allp.max(0) - allp.min(0)))
    record(series, ref, None, a.title or f"{a.task} / {a.cond}", a.out, a.scale, center=c, dist=max(1.5, 1.05 * span), elev=35)


if __name__ == "__main__":
    main()
