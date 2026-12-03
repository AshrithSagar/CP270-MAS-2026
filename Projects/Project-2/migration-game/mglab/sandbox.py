"""Run the agent processes under (approximately) the official resource limits.

Official tournament (rules.md): every agent runs in its own container: 1 CPU, 1 GB RAM,
no network, read-only file system except /tmp, submission folder mounted read-only.
Locally the course code runs agents as normal processes without any limit.

The course code starts every agent with `subprocess.Popen(...)` in agent_worker.AgentProcess.
During a sandboxed run we replace `agent_worker.subprocess` (only that module's reference, only
while the run lasts) by a shim whose Popen starts the agent under limits. Everything else (the
protocol, time limits, restarts, error counting) is the unchanged course code.

Modes:
  off      the course default: normal processes.
  limits   cross-platform approximation:
             * 1 compute thread per agent (OMP / OpenBLAS / MKL / Accelerate thread variables),
               and on Linux each agent is pinned to its own CPU core;
             * memory: resident memory of every agent is watched; above the limit the agent is
               killed, like the OOM killer in a container (= a crash: d = 0 for the rest of the game);
             * the submission folder is a read-only copy (writes into it fail, as officially).
             No network isolation.
  docker   faithful: every agent runs in a Docker container with exactly the official limits
             (--cpus 1 --memory 1g --network none --read-only --tmpfs /tmp, submission read-only).
             Needs Docker and the image:  python -m mglab sandbox-build
"""

import contextlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import uuid

import agent_worker as course_worker  # noqa: E402  (course module)

from . import GAME_DIR, PACKAGE_DIR

MODES = ("off", "limits", "docker")
IMAGE = "mglab-agent"
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


# ---------------------------------------------------------------- memory watcher (limits mode)
class Monitor:
    """Polls the resident memory of the agent processes; kills those above the limit."""

    def __init__(self, memory_mb, interval=0.1):
        self.memory_mb = memory_mb
        self.interval = interval
        self.procs = {}  # pid -> (agent name, Popen)
        self.peak_mb = {}  # agent name -> peak resident memory (MB)
        self.killed = {}  # agent name -> number of memory kills
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def add(self, name, proc):
        with self.lock:
            self.procs[proc.pid] = (name, proc)
            self.peak_mb.setdefault(name, 0.0)

    def _rss_mb(self, pids):
        """Resident memory of the given pids in MB (works on Linux and macOS)."""
        if sys.platform.startswith("linux"):
            out = {}
            for pid in pids:
                try:
                    with open(f"/proc/{pid}/statm") as f:
                        out[pid] = (
                            int(f.read().split()[1])
                            * os.sysconf("SC_PAGE_SIZE")
                            / 2**20
                        )
                except (OSError, ValueError, IndexError):
                    pass
            return out
        try:
            text = subprocess.run(
                ["ps", "-o", "pid=,rss=", "-p", ",".join(map(str, pids))],
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return {}
        out = {}
        for line in text.split("\n"):
            parts = line.split()
            if len(parts) == 2:
                out[int(parts[0])] = int(parts[1]) / 1024  # ps reports KB
        return out

    def _run(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                live = {pid: v for pid, v in self.procs.items() if v[1].poll() is None}
                self.procs = live
            if not live:
                continue
            for pid, mb in self._rss_mb(list(live)).items():
                name, proc = live[pid]
                self.peak_mb[name] = max(self.peak_mb.get(name, 0.0), mb)
                if mb > self.memory_mb and proc.poll() is None:
                    proc.kill()  # like the OOM killer
                    self.killed[name] = self.killed.get(name, 0) + 1
                    print(
                        f"[sandbox] {name} used {mb:.0f} MB > {self.memory_mb} MB: killed",
                        flush=True,
                    )

    def report(self):
        return {
            "peak_memory_mb": {k: round(v, 1) for k, v in sorted(self.peak_mb.items())},
            "memory_kills": dict(sorted(self.killed.items())),
        }


# ---------------------------------------------------------------- docker process wrapper
class DockerProcess:
    """A Popen-like handle for `docker run -i ...` that also stops the container on kill()."""

    def __init__(self, command, name, **kwargs):
        self.name = name
        self.proc = subprocess.Popen(command, **kwargs)
        self.stdin, self.stdout, self.pid = (
            self.proc.stdin,
            self.proc.stdout,
            self.proc.pid,
        )

    def poll(self):
        return self.proc.poll()

    def wait(self, timeout=None):
        return self.proc.wait(timeout)

    def kill(self):
        subprocess.run(["docker", "kill", self.name], capture_output=True, timeout=30)
        if self.proc.poll() is None:
            self.proc.kill()


# ---------------------------------------------------------------- the shim
class _SubprocessShim:
    """Stands in for the `subprocess` module inside agent_worker; only Popen is changed."""

    def __init__(self, mode, cpus, memory_mb, image, monitor, workdir):
        self.mode, self.cpus, self.memory_mb, self.image = mode, cpus, memory_mb, image
        self.monitor, self.workdir = monitor, workdir
        self.copies = {}
        self.next_core = 0
        self.lock = threading.Lock()
        try:
            self.cores = sorted(os.sched_getaffinity(0))  # Linux only
        except AttributeError:
            self.cores = None

    def __getattr__(self, attr):  # PIPE, TimeoutExpired, ...
        return getattr(subprocess, attr)

    def _readonly_copy(self, folder):
        """Read-only copy of the submission folder (made once per run)."""
        with self.lock:
            if folder not in self.copies:
                dest = os.path.join(self.workdir, os.path.basename(folder))
                shutil.copytree(
                    folder, dest, ignore=shutil.ignore_patterns("__pycache__")
                )
                for root, dirs, files in os.walk(dest):
                    for f in files:
                        os.chmod(os.path.join(root, f), stat.S_IRUSR | stat.S_IRGRP)
                    os.chmod(
                        root, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP
                    )
                self.copies[folder] = dest
            return self.copies[folder]

    def Popen(self, command, **kwargs):  # noqa: N802  (same name as subprocess.Popen)
        folder = command[-1]
        name = os.path.basename(folder)
        if self.mode == "docker":
            cname = f"mglab-{name}-{uuid.uuid4().hex[:8]}"
            env_args = [
                a
                for var in ("MG_TIME_BUDGET",)
                if var in os.environ
                for a in ("-e", var)
            ]
            docker_cmd = [
                "docker",
                "run",
                "--rm",
                "-i",
                "--name",
                cname,
                "--cpus",
                str(self.cpus),
                "--memory",
                f"{self.memory_mb}m",
                "--memory-swap",
                f"{self.memory_mb}m",
                "--network",
                "none",
                "--read-only",
                "--tmpfs",
                "/tmp",
                *env_args,
                "-v",
                f"{os.path.abspath(folder)}:/submission:ro",
                "-v",
                f"{os.path.join(GAME_DIR, 'agent_wrapper.py')}:/runner/agent_wrapper.py:ro",
                self.image,
                "python",
                "-u",
                "/runner/agent_wrapper.py",
                "/submission",
            ]
            return DockerProcess(docker_cmd, cname, **kwargs)

        # limits mode
        env = dict(os.environ, **{v: "1" for v in THREAD_VARS})
        core = None
        if self.cores:
            with self.lock:
                core = self.cores[self.next_core % len(self.cores)]
                self.next_core += 1

        def limit():  # runs in the child before exec
            if core is not None:
                os.sched_setaffinity(0, {core})

        command = list(command[:-1]) + [self._readonly_copy(folder)]
        proc = subprocess.Popen(command, env=env, preexec_fn=limit, **kwargs)
        self.monitor.add(name, proc)
        return proc


@contextlib.contextmanager
def sandbox(mode="off", cpus=1, memory_mb=1024, image=IMAGE):
    """Context manager: agents started inside it run under the given mode.

    Yields a dict that is filled with a report (peak memory, kills) when the block ends.
    """
    if mode not in MODES:
        raise ValueError(f"sandbox mode must be one of {MODES}")
    report = {"sandbox": mode}
    if mode == "off":
        yield report
        return
    if mode == "docker":
        check_docker(image)
        report.update(cpus=cpus, memory_mb=memory_mb, image=image)
    monitor = Monitor(memory_mb)
    workdir = tempfile.mkdtemp(prefix="mglab-sandbox-")
    shim = _SubprocessShim(mode, cpus, memory_mb, image, monitor, workdir)
    original = course_worker.subprocess
    course_worker.subprocess = shim
    if mode == "limits":
        monitor.thread.start()
        report.update(
            memory_mb=memory_mb,
            pinned_cores=bool(shim.cores),
            cores_available=len(shim.cores) if shim.cores else os.cpu_count(),
        )
    try:
        yield report
    finally:
        course_worker.subprocess = original
        monitor.stop.set()
        if mode == "limits":
            report.update(monitor.report())
        for root, dirs, files in os.walk(workdir):  # make the copies deletable again
            os.chmod(root, stat.S_IRWXU)
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------- docker image
def check_docker(image=IMAGE):
    if shutil.which("docker") is None:
        raise RuntimeError(
            "docker not found: install Docker (Desktop) or use --sandbox limits"
        )
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"docker image {image!r} not found: run  python -m mglab sandbox-build"
        )


def build_image(image=IMAGE):
    """Build the agent image: the course Python version + requirements.txt."""
    if shutil.which("docker") is None:
        raise RuntimeError("docker not found")
    dockerfile = os.path.join(PACKAGE_DIR, "sandbox.Dockerfile")
    subprocess.run(
        ["docker", "build", "-f", dockerfile, "-t", image, GAME_DIR], check=True
    )
    return image


def jobs_note():
    """Hint printed for jobs > 1 with a sandbox: CPUs are then shared between matches."""
    return (
        "note: with --jobs > 1 several matches share the machine's cores, so the 1-CPU limit per "
        "agent no longer means a whole core per agent; use --jobs 1 for realistic timing"
    )
