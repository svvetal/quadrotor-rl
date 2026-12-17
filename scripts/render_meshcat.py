"""Render a flight or race as a MeshCat video (Crazyflie STL mesh, as in the course simulator).

Same rollouts as scripts/render_flight.py, drawn in MeshCat and captured frame by frame from a
headless Chrome, then written to mp4.

    python scripts/render_meshcat.py --task helix --cond nominal --runs runs/ppo_ctbr_s0 \
        --baselines cascaded_pd --out results/videos/meshcat/helix.mp4
    python scripts/render_meshcat.py --race runs/race_ppo_ctbr_s0 --out results/videos/meshcat/race.mp4

Needs `pip install playwright` (Python package only) and a Chrome/Chromium binary (--chrome).
The drone mesh is drawn --mesh-scale times its real size (default 3) so it stays visible.
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import imageio.v2 as imageio  # noqa: E402
import meshcat  # noqa: E402
import meshcat.geometry as g  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from quadrl.dynamics import NOM  # noqa: E402
from quadrl.rotations import qtoR  # noqa: E402

COLORS = [0x1F77B4, 0xD62728, 0x2CA02C, 0x9467BD, 0xFF7F0E]
STL = ROOT / "course_sim" / "crazyflie2.stl"


def hexrgb(c):
    return ((c >> 16) & 255, (c >> 8) & 255, c & 255)


def pose(p, q, scale):
    T = np.eye(4)
    T[:3, :3] = qtoR(q) * scale
    T[:3, 3] = p
    return T


def line(points, color, width=2.0):
    pts = np.asarray(points, dtype=np.float32).T
    return g.Line(g.PointsGeometry(pts), g.LineBasicMaterial(color=color, linewidth=width))


def set_camera(vis, center, span):
    """Shift the scene (and grid) so its center sits at the orbit target, then place the camera."""
    shift = meshcat.transformations.translation_matrix(-np.asarray(center))
    vis["world"].set_transform(shift)
    vis["/Grid"].set_transform(shift)
    vis["/Axes"].set_property("visible", False)
    d = 0.85 * span
    # the 'rotated' frame is y-up: x right, y up, z toward the viewer
    vis["/Cameras/default/rotated/<object>"].set_property(
        "position", [0.45 * d, 0.45 * d, 0.95 * d])


def font(size):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"]:
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def annotate(img, title, t, series_names):
    d = ImageDraw.Draw(img)
    f, fs = font(22), font(18)
    d.text((16, 12), f"{title}   t = {t:4.1f} s", fill=(20, 20, 20), font=f)
    for j, name in enumerate(series_names):
        y = 46 + 26 * j
        d.rectangle([16, y + 4, 40, y + 18], fill=hexrgb(COLORS[j % len(COLORS)]))
        d.text((48, y), name, fill=(20, 20, 20), font=fs)
    return img


def render(series, ref, out, title, gates=None, stride=4, fps=25, size=(960, 720), chrome=None,
           mesh_scale=3.0, trail=150):
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    vis = meshcat.Visualizer()
    vis.delete()
    vis["/Background"].set_property("top_color", [0.93, 0.95, 0.98])
    vis["/Background"].set_property("bottom_color", [0.80, 0.84, 0.90])
    allp = np.concatenate([ref] + [s[1] for s in series], 0)
    lo, hi = np.nanmin(allp, 0), np.nanmax(allp, 0)
    center, span = (lo + hi) / 2, float(np.max(hi - lo)) + 0.5
    vis["world/ref"].set_object(line(ref, 0x555555, 1.5))
    if gates is not None:
        th = np.linspace(0, 2 * np.pi, 48)
        for i, (gp, yaw) in enumerate(gates):
            nrm = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            side = np.array([-nrm[1], nrm[0], 0.0])
            ring = gp + 0.5 * (np.cos(th)[:, None] * side + np.sin(th)[:, None] * np.array([0, 0, 1.0]))
            vis[f"world/gates/{i}"].set_object(line(ring, 0xFFA500, 4.0))
    for j, (name, P, Q) in enumerate(series):
        vis[f"world/drone{j}"].set_object(g.StlMeshGeometry.from_file(str(STL)),
                                    g.MeshLambertMaterial(color=COLORS[j % len(COLORS)]))
    set_camera(vis, center, span)

    T = max(len(s[1]) for s in series)
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [s[0] for s in series]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chrome, headless=True,
                                     args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": size[0], "height": size[1]})
        page.goto(vis.url())
        page.wait_for_timeout(1500)
        writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=8)
        for k in range(0, T, stride):
            for j, (name, P, Q) in enumerate(series):
                kk = min(k, len(P) - 1)
                vis[f"world/drone{j}"].set_transform(pose(P[kk], Q[kk], mesh_scale))
                tr = P[max(0, kk - trail):kk + 1]
                if len(tr) >= 2:
                    vis[f"world/trail{j}"].set_object(line(tr, COLORS[j % len(COLORS)], 3.0))
            img = vis.get_image()  # round-trips through the browser, so all updates above are drawn
            img = annotate(img.convert("RGB"), title, k * NOM.dt, names)
            writer.append_data(np.asarray(img))
        writer.close()
        browser.close()
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="helix")
    ap.add_argument("--cond", default="nominal")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--baselines", nargs="*", default=["cascaded_pd"])
    ap.add_argument("--race", default=None, help="race run dir: renders the race vs the spline baseline")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--mesh-scale", type=float, default=3.0)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.race:
        from race_video import race_series  # noqa: PLC0415
        series, ref, gates = race_series(pathlib.Path(a.race))
        render(series, ref, a.out, a.title or "gate racing", gates=gates, chrome=a.chrome,
               mesh_scale=a.mesh_scale)
        return
    from render_flight import rollout_tracking  # noqa: PLC0415
    res = rollout_tracking(a.task, a.cond, a.runs, a.baselines, a.seed)
    n = int(a.seconds / NOM.dt)
    series = [(name, r["traj"]["p"][0, :n], r["traj"]["q"][0, :n]) for name, r in res]
    ref = res[0][1]["traj"]["p_d"][0, :n]
    render(series, ref, a.out, a.title or f"{a.task} / {a.cond}", chrome=a.chrome, mesh_scale=a.mesh_scale)


if __name__ == "__main__":
    main()
