"""Block diagrams for the README and the project page (plain SVG, no dependencies).

    python scripts/showcase/make_diagrams.py     # writes docs/figures/diagram_*.svg
"""
import pathlib

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "figures"
STYLE = {"plain": ("#ffffff", "#aeb6c1"), "learn": ("#eaf1fd", "#1f6feb"), "sim": ("#f3f4f6", "#aeb6c1"), "key": ("#e8f5f1", "#0f8a6d")}


class D:
    def __init__(self, w, h, title):
        self.w, self.h = w, h
        self.s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{title}" '
                  'font-family="Inter, Helvetica Neue, Arial, sans-serif"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" '
                  'markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#57606a"/></marker></defs>'
                  f'<rect width="{w}" height="{h}" fill="#fff"/>']

    def text(self, x, y, t, size=14, col="#57606a", wt=400, anchor="middle"):
        self.s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{wt}" text-anchor="{anchor}">{t}</text>')

    def box(self, x, y, w, h, head, lines=(), kind="plain"):
        f, e = STYLE[kind]
        self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{f}" stroke="{e}" stroke-width="1.5"/>')
        y0 = y + h / 2 - (len(lines) * 19) / 2 + 5
        self.text(x + w / 2, y0, head, 16, "#1b1f24", 600)
        for i, t in enumerate(lines):
            self.text(x + w / 2, y0 + 21 + 19 * i, t, 13.5)

    def arrow(self, *pts, dash=False):
        d = "M" + "L".join(f"{x} {y}" for x, y in pts)
        self.s.append(f'<path d="{d}" fill="none" stroke="#57606a" stroke-width="1.6" stroke-linejoin="round" marker-end="url(#a)"'
                      + (' stroke-dasharray="5 4"' if dash else "") + "/>")

    def save(self, n):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"diagram_{n}.svg").write_text("\n".join(self.s + ["</svg>\n"]))


def workflow():
    d = D(1000, 230, "Project workflow: simulate, randomise, train, adapt, stress test")
    steps = [("1. Simulate", ["256 drones in parallel", "100 Hz rigid-body", "physics"], "sim"),
             ("2. Randomise", ["mass, inertia, motors,", "delay, noise, wind", "new for every flight"], "sim"),
             ("3. Train", ["PPO or SAC learns to", "track paths and", "race through gates"], "learn"),
             ("4. Adapt", ["student infers the", "hidden physics from", "0.3 s of flight history"], "key"),
             ("5. Stress test", ["same flights for", "learned and classical", "controllers"], "plain")]
    for i, (h, t, k) in enumerate(steps):
        d.box(14 + 198 * i, 24, 178, 118, h, t, k)
        if i:
            d.arrow((14 + 198 * i - 20, 83), (14 + 198 * i - 2, 83))
    d.arrow((895, 142), (895, 186), (499, 186), (499, 145), dash=True)
    d.text(697, 210, "failures found here decide what to train next")
    d.save("workflow")


def loop():
    d = D(1000, 330, "Reinforcement learning loop: observation, policy, action, simulator, reward")
    d.box(20, 60, 250, 130, "Observation (34 numbers)", ["position and velocity error", "attitude, body rates", "next 0.4 s of the path", "last action"])
    d.box(375, 60, 250, 130, "Policy network", ["2 hidden layers of 256", "trained with PPO (40-60M steps)", "or SAC (2-3M steps)"], "learn")
    d.box(730, 60, 250, 130, "Action, 100 times a second", ["total thrust + 3 body rates", "or 4 rotor thrusts directly"])
    d.box(730, 238, 250, 72, "Drone simulator", ["random physics and wind"], "sim")
    d.box(375, 238, 250, 72, "Reward", ["stay close, fly smoothly, don't crash"], "key")
    d.arrow((270, 125), (372, 125))
    d.arrow((625, 125), (727, 125))
    d.arrow((855, 190), (855, 235))
    d.arrow((730, 274), (628, 274))
    d.arrow((500, 238), (500, 193))
    d.text(512, 220, "improves the policy", anchor="start")
    d.arrow((855, 310), (855, 322), (145, 322), (145, 193))
    d.text(157, 220, "new state", anchor="start")
    d.text(20, 36, "The training loop", 17, "#1b1f24", 600, "start")
    d.save("rl_loop")


def stack():
    d = D(1000, 300, "Classical cascaded controller compared with the learned policy")
    d.text(20, 32, "Classical: hand-designed stages, one fixed model of the drone", 16, "#1b1f24", 600, "start")
    d.text(20, 176, "Learned: one network, trained on thousands of different drones", 16, "#1b1f24", 600, "start")
    for x, w, h, t in [(20, 150, "Target path", []), (215, 175, "Position PD", ["tuned gains"]), (435, 175, "Attitude PD", ["tuned gains"]),
                       (655, 150, "Motor mixer", ["nominal model"]), (850, 130, "Drone", [])]:
        d.box(x, 50, w, 72, h, t, "sim" if h == "Drone" else "plain")
    for a, b in [(170, 212), (390, 432), (610, 652), (805, 847)]:
        d.arrow((a, 86), (b, 86))
    d.box(20, 194, 150, 72, "Target path", ["+ flight history"])
    d.box(215, 194, 395, 72, "Neural policy", ["adapts to mass, motors, delay and wind on its own"], "learn")
    d.box(655, 194, 150, 72, "Rate loop", ["+ motor mixer"])
    d.box(850, 194, 130, 72, "Drone", [], "sim")
    for a, b in [(170, 212), (610, 652), (805, 847)]:
        d.arrow((a, 230), (b, 230))
    d.save("control_stack")


def rma():
    d = D(1000, 420, "Rapid Motor Adaptation: teacher with true physics, student with history only")
    d.text(20, 32, "Phase 1, in simulation: the teacher is told the true physics", 16, "#1b1f24", 600, "start")
    d.box(20, 52, 210, 84, "True physics", ["mass, inertia, motors,", "delay, disturbance (14)"], "sim")
    d.box(290, 52, 170, 84, "Encoder", ["small network"], "learn")
    d.box(520, 52, 150, 84, "Latent z", ["8 numbers"], "key")
    d.box(760, 52, 220, 84, "Policy", ["trained with PPO"], "learn")
    for a, b in [(230, 287), (460, 517), (670, 757)]:
        d.arrow((a, 94), (b, 94))
    d.text(20, 236, "Phase 2, deployable: the student infers it from flight history", 16, "#1b1f24", 600, "start")
    d.box(20, 256, 210, 84, "Last 0.3 s of flight", ["states and actions", "no true physics"])
    d.box(290, 256, 170, 84, "1-D CNN", ["trained by regression"], "learn")
    d.box(520, 256, 150, 84, "Estimate of z", ["8 numbers"], "key")
    d.box(760, 256, 220, 84, "Same policy", ["weights frozen"], "learn")
    for a, b in [(230, 287), (460, 517), (670, 757)]:
        d.arrow((a, 298), (b, 298))
    d.arrow((595, 136), (595, 253), dash=True)
    d.text(607, 192, "training target", anchor="start")
    d.arrow((870, 136), (870, 253), dash=True)
    d.text(882, 192, "copied", anchor="start")
    d.text(500, 386, "The student collects its own flights while it learns, so it is trained on the mistakes it actually makes.")
    d.save("rma")


for f in (workflow, loop, stack, rma):
    f()
