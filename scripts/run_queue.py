"""Run a list of training commands on a shared desktop/laptop without freezing it.

    setsid nohup python scripts/run_queue.py jobs/training_runs.txt > logs/queue.log 2>&1 &

``jobs/training_runs.txt`` holds one shell command per line (``#`` comments allowed). A line
``after <run_name>: <command>`` waits until ``runs/<run_name>/final_model.zip`` exists. The queue

* runs at most ``--max-jobs`` commands at a time, each at the lowest CPU priority
  (``nice 19``) so the desktop always wins the CPU;
* starts a job only when there is ``--min-free-gb`` of available memory;
* puts each job in its own systemd scope with a hard ``MemoryMax`` when
  ``systemd-run --user`` is available, so a runaway job is killed by the kernel
  instead of pushing the whole machine into swap;
* watches memory every few seconds, and if available memory drops below
  ``--kill-below-gb`` it stops the newest job and puts it back at the end of the queue;
* skips jobs whose run already has a ``final_model.zip`` (safe to restart the queue).

Each job's output goes to ``logs/<name>.log`` where ``name`` comes from ``--name`` in the
command, or the line number. ``logs/queue_status.txt`` always shows what is running.
"""

import argparse
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    return 0.0


def job_name(cmd: str, i: int) -> str:
    m = re.search(r"--name\s+(\S+)", cmd)
    if m:
        return m.group(1)
    algo = re.search(r"--algo\s+(\S+)", cmd)
    return f"job{i:02d}_{algo.group(1) if algo else 'cmd'}"


def run_name(cmd: str) -> str | None:
    """Best-effort run directory name, mirroring scripts/train.py's naming."""
    m = re.search(r"--name\s+(\S+)", cmd)
    return m.group(1) if m else None


def external_runs(own_pids) -> set[str]:
    """--name values of scripts/train*.py processes not started by this queue (e.g. an older queue)."""
    out = subprocess.run(["pgrep", "-af", "scripts/train"], capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        if int(pid) in own_pids or "pgrep" in cmd or "run_queue" in cmd:
            continue
        m = re.search(r"--name\s+(\S+)", cmd)
        if m:
            names.add(m.group(1))
    return names


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", type=pathlib.Path)
    p.add_argument("--max-jobs", type=int, default=2)
    p.add_argument("--min-free-gb", type=float, default=5.0)
    p.add_argument("--kill-below-gb", type=float, default=2.0)
    p.add_argument("--settle-s", type=float, default=60.0, help="wait after starting a job before the next")
    p.add_argument("--job-mem-gb", type=float, default=3.5, help="MemoryMax per job (systemd scope)")
    args = p.parse_args()

    lines = [ln.strip() for ln in args.jobs.read_text().splitlines()]
    queue = [(i, ln) for i, ln in enumerate(lines) if ln and not ln.startswith("#")]
    use_scope = shutil.which("systemd-run") is not None and subprocess.run(
        ["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True, check=False).returncode == 0
    log(f"{len(queue)} jobs, max {args.max_jobs} at a time, memory caps via systemd: {use_scope}")
    (ROOT / "logs").mkdir(exist_ok=True)
    running: dict[str, tuple[subprocess.Popen, int, str]] = {}

    def stop_all(*_):
        for name, (proc, _, _) in running.items():
            log(f"stopping {name}")
            os.killpg(proc.pid, signal.SIGTERM)
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)

    while queue or running:
        if queue and not running and all(c.startswith("after ") for _, c in queue) and not any(
                (ROOT / "runs" / c.split()[1].rstrip(":") / "final_model.zip").exists() for _, c in queue):
            log("only jobs waiting on runs that will never finish are left; stopping")
            break
        # reap finished jobs
        for name, (proc, _i, _cmd) in list(running.items()):
            if proc.poll() is not None:
                log(f"finished {name} (exit {proc.returncode})")
                del running[name]
        # memory watchdog
        free = mem_available_gb()
        if free < args.kill_below_gb and running:
            newest = max(running, key=lambda n: running[n][0].pid)
            proc, i, cmd = running.pop(newest)
            log(f"LOW MEMORY ({free:.1f} GB free): stopping {newest} and re-queueing it")
            os.killpg(proc.pid, signal.SIGTERM)
            queue.append((i, cmd))
            time.sleep(10)
            continue
        # start new jobs
        ready = [k for k, (_, c) in enumerate(queue) if not c.startswith("after ")
                 or (ROOT / "runs" / c.split()[1].rstrip(":") / "final_model.zip").exists()]
        own = set()
        for proc, _, _ in running.values():
            own.add(proc.pid)
            try:
                own.update(int(x) for x in subprocess.run(["pgrep", "-g", str(proc.pid)], capture_output=True,
                                                          text=True).stdout.split())
            except ValueError:
                pass
        ext = external_runs(own)
        # never start a run that is already running elsewhere
        ready = [k for k in ready if run_name(queue[k][1]) not in ext]
        if ready and len(running) + len(ext) < args.max_jobs and free >= args.min_free_gb:
            i, cmd = queue.pop(ready[0])
            if cmd.startswith("after "):
                cmd = cmd.split(":", 1)[1].strip()
            name = job_name(cmd, i)
            rn = run_name(cmd)
            if rn and ((ROOT / "runs" / rn / "final_model.zip").exists() or (ROOT / "runs" / rn / "DONE").exists()):
                log(f"skip {name}: already finished")
                continue
            full = f"nice -n 19 {cmd}"
            if use_scope:
                full = (f"systemd-run --user --scope --quiet -p MemoryMax={args.job_mem_gb}G "
                        f"-p MemorySwapMax=0 {full}")
            out = open(ROOT / "logs" / f"{name}.log", "a")  # noqa: SIM115 (owned by the child process)
            proc = subprocess.Popen(shlex.split(full), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            running[name] = (proc, i, cmd)
            log(f"started {name} (pid {proc.pid}, {free:.1f} GB free)")
            time.sleep(args.settle_s)  # let it allocate before judging memory again
        (ROOT / "logs" / "queue_status.txt").write_text(
            f"{time.strftime('%H:%M:%S')} free={free:.1f}GB running={list(running)} queued={len(queue)}\n")
        time.sleep(5)
    log("queue empty")


if __name__ == "__main__":
    main()
