#!/usr/bin/python3
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
import errno
import grp
import json
import logging
import os
from pathlib import Path
import pwd
import re
import socket
import socketserver
import sqlite3
import stat
import struct
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

SOCKET = Path("/run/gpuq/queue.sock")
STATE = Path("/var/lib/gpuq")
CGROUP = Path("/sys/fs/cgroup")
SMI = "/usr/bin/nvidia-smi"
SHARED_DEVICES = ("/dev/nvidiactl", "/dev/nvidia-uvm")
LIMIT = 128 * 1024
ACTIVE = ("starting", "running", "stopping")
FIELDS = ("id, owner, status, gpu, gpus, mem_mb, begin_at, after_at, time_s, deadline, reason, "
          "exit_code")
END_STATES = ("done", "failed", "cancelled", "idle", "lost", "over-memory", "timeout")
MAX_ADVANCE = 60 * 86400  # How far ahead a reservation may be booked.
# Stopping a job and starting the next takes a few scheduler ticks. Projections add this
# much to every job so that such delays cannot push queued jobs behind a reservation.
SLACK = 120
JOB_CGROUP = re.compile(r"/gpuq\.slice/gpuq-job-([0-9]+)\.service(?:/|$)")
TELEMETRY_ERRORS = (OSError, RuntimeError, ValueError, KeyError, ET.ParseError,
                    subprocess.SubprocessError)


def command(*args, timeout=10):
    return subprocess.run(args, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def checked(*args, timeout=10):
    result = command(*args, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"{args[0]}: exit {result.returncode}")
    return result.stdout


def unit(job_id):
    return f"gpuq-job-{job_id}.service"


def mib(text):
    match = re.fullmatch(r"\s*([0-9]+)\s*MiB\s*", text or "")
    return int(match.group(1)) if match else None


def parse_mem(text):
    """Parse a memory request such as 20G, 20GB, 12.5G or 8000M into MiB."""
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([GgMm]?)(?:i?[Bb])?", text.strip())
    if not match:
        raise argparse.ArgumentTypeError("use a size such as 20G or 8000M")
    value = float(match.group(1))
    size = int(value) if match.group(2).upper() == "M" else int(value * 1024)
    if size <= 0:
        raise argparse.ArgumentTypeError("memory must be positive")
    return size


def gib(value):
    return f"{value / 1024:.1f}G"


def parse_duration(text):
    """Parse 4h, 90m, 1d, 2h30m, 1.5 (hours) or 2:30 into seconds."""
    text = text.strip().lower()
    clock = re.fullmatch(r"([0-9]+):([0-9]{2})", text)
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text):
        seconds = float(text) * 3600
    elif clock:
        seconds = int(clock.group(1)) * 3600 + int(clock.group(2)) * 60
    else:
        parts = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*([dhm])", text)
        if not parts or re.sub(r"[0-9.]+\s*[dhm]", "", text).strip():
            raise argparse.ArgumentTypeError("use a duration such as 4h, 90m, 1d or 2h30m")
        seconds = sum(float(value) * {"d": 86400, "h": 3600, "m": 60}[suffix]
                      for value, suffix in parts)
    if seconds < 60:
        raise argparse.ArgumentTypeError("duration must be at least one minute")
    return int(seconds)


def parse_begin(text, now=None):
    """Parse '2026-12-05 09:00', '12-05 09:00', '09:00' (next occurrence) or '+2h'."""
    now = time.time() if now is None else now
    text = text.strip()
    if text.startswith("+"):
        return now + parse_duration(text[1:])
    current = datetime.fromtimestamp(now)
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%m-%d %H:%M", "%H:%M"):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if fmt == "%H:%M":
            value = current.replace(hour=parsed.hour, minute=parsed.minute, second=0, microsecond=0)
            if value <= current:
                value += timedelta(days=1)
        elif fmt == "%m-%d %H:%M":
            value = parsed.replace(year=current.year)
            if value <= current:
                value = value.replace(year=current.year + 1)
        else:
            value = parsed
        return value.timestamp()
    raise argparse.ArgumentTypeError("use a time such as '2026-12-05 09:00', '12-05 09:00', "
                                     "'09:00' or '+2h'")


def clock(value, base=None):
    """Short local time; omit the date when it matches base."""
    stamp = time.localtime(value)
    if base is not None and time.localtime(base)[:3] == stamp[:3]:
        return time.strftime("%H:%M", stamp)
    return time.strftime("%m-%d %H:%M", stamp)


def span(seconds):
    hours, minutes = divmod(int(seconds) // 60, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"


class System:
    def __init__(self, state):
        self.state = state
        self.device_gid = grp.getgrnam("gpuq-device").gr_gid

    def configure_devices(self):
        helper = "/usr/bin/nvidia-modprobe"
        if os.stat(helper).st_mode & (stat.S_ISUID | stat.S_ISGID):
            raise RuntimeError("remove set-ID bits from nvidia-modprobe before starting gpuq")
        checked("/usr/sbin/modprobe", "nvidia")
        driver = dict(line.split(": ", 1) for line in
                      Path("/proc/driver/nvidia/params").read_text().splitlines() if ": " in line)
        expected = {"DeviceFileUID": "0", "DeviceFileGID": str(self.device_gid),
                    "DeviceFileMode": str(0o660)}
        if any(driver.get(key) != value for key, value in expected.items()):
            raise RuntimeError("NVIDIA has not loaded the gpuq module options; rebuild initramfs "
                               "if needed and reboot before starting gpuq")
        if not all(Path(path).exists() for path in (SHARED_DEVICES[1], "/dev/nvidia-uvm-tools")):
            checked(helper, "-u")
        gpus, _ = self.parse_xml(checked(SMI, "-q", "-x", timeout=10))
        paths = [gpu["path"] for gpu in gpus.values()] + [*SHARED_DEVICES, "/dev/nvidia-uvm-tools"]
        for path in paths:
            if not stat.S_ISCHR(os.lstat(path).st_mode):
                raise RuntimeError(f"{path} is not a character device")
            try:
                os.removexattr(path, "system.posix_acl_access")
            except OSError as exc:
                if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                    raise
            os.chown(path, 0, self.device_gid)
            os.chmod(path, 0o660)
        self.check_devices(paths)
        if any(gpu["util"] is None for gpu in gpus.values()):
            raise RuntimeError("every GPU must expose utilization metrics with MIG disabled")

    def sample(self):
        """Return {"gpus": {uuid: info}, "procs": [process info]} for the whole host."""
        gpus, procs = self.parse_xml(checked(SMI, "-q", "-x", timeout=10))
        index = self.parse_index(checked(SMI, "--query-gpu=index,uuid",
                                         "--format=csv,noheader", timeout=10))
        for uuid, gpu in gpus.items():
            gpu["index"] = index[uuid]
        try:
            usage = self.parse_pmon(checked(SMI, "pmon", "-c", "1", "-s", "u", timeout=15))
        except TELEMETRY_ERRORS as exc:
            logging.warning("per-process GPU utilization unavailable: %s", exc)
            usage = None
        for proc in procs:
            proc["job"] = self.job_of(proc["pid"])
        return {"gpus": gpus, "procs": self.merge(gpus, procs, usage)}

    @staticmethod
    def parse_xml(output):
        gpus, procs, minors = {}, [], set()
        for gpu in ET.fromstring(output).findall("gpu"):
            uuid = gpu.findtext("uuid", "").strip()
            minor = gpu.findtext("minor_number", "").strip()
            if not re.fullmatch(r"GPU-[a-fA-F0-9-]+", uuid) or not re.fullmatch(r"[0-9]+", minor):
                raise ValueError("nvidia-smi returned an invalid GPU UUID or minor number")
            if uuid in gpus or minor in minors:
                raise ValueError("nvidia-smi returned duplicate GPUs")
            minors.add(minor)
            util = System.activity(gpu.findtext("utilization/gpu_util", ""),
                                   gpu.findtext("utilization/memory_util", ""))
            if gpu.findtext("mig_mode/current_mig", "").strip() == "Enabled":
                util = None
            total = mib(gpu.findtext("fb_memory_usage/total"))
            if total is None:
                raise ValueError("nvidia-smi did not report GPU memory size")
            reserved = mib(gpu.findtext("fb_memory_usage/reserved")) or 0
            gpus[uuid] = dict(path=f"/dev/nvidia{minor}", total=total - reserved, util=util)
            for info in gpu.findall("processes/process_info"):
                pid = info.findtext("pid", "").strip()
                if pid.isdigit():
                    procs.append(dict(pid=int(pid), gpu=uuid,
                                      mem=mib(info.findtext("used_memory")) or 0))
        if not gpus:
            raise RuntimeError("no NVIDIA GPUs found")
        return gpus, procs

    @staticmethod
    def activity(compute, memory):
        try:
            values = (int(compute.strip().removesuffix("%")), int(memory.strip().removesuffix("%")))
        except ValueError:
            return None
        return any(values) if all(0 <= value <= 100 for value in values) else None

    @staticmethod
    def parse_index(output):
        index = {}
        for line in output.splitlines():
            if line.strip():
                number, uuid = (part.strip() for part in line.split(",", 1))
                index[uuid] = int(number)
        return index

    @staticmethod
    def parse_pmon(output):
        """Map (GPU index, PID) to whether the process used SMs or memory bandwidth."""
        columns, usage = None, {}
        for line in output.splitlines():
            if line.startswith("#"):
                columns = columns or line[1:].split()
                continue
            if columns is None:
                continue
            row = dict(zip(columns, line.split()))
            if not row.get("gpu", "").isdigit() or not row.get("pid", "").isdigit():
                continue
            values = [row.get(key, "-") for key in ("sm", "mem")]
            usage[(int(row["gpu"]), int(row["pid"]))] = any(
                value not in ("-", "0") for value in values)
        if columns is None or "sm" not in columns:
            raise ValueError("unexpected nvidia-smi pmon output")
        return usage

    @staticmethod
    def merge(gpus, procs, usage):
        for proc in procs:
            proc["active"] = (None if usage is None else
                              usage.get((gpus[proc["gpu"]]["index"], proc["pid"]), False))
        # Some GPUs do not report per-process utilization. If the device is busy but no
        # process is credited for it, treat its processes as unknown rather than idle.
        for uuid, gpu in gpus.items():
            mine = [proc for proc in procs if proc["gpu"] == uuid]
            if gpu["util"] and not any(proc["active"] for proc in mine):
                for proc in mine:
                    proc["active"] = None
        return procs

    @staticmethod
    def job_of(pid):
        try:
            match = JOB_CGROUP.search(Path(f"/proc/{pid}/cgroup").read_text())
        except OSError:
            return None
        return int(match.group(1)) if match else None

    def check_devices(self, paths):
        for path in paths:
            info = os.stat(path)
            if (not stat.S_ISCHR(info.st_mode) or info.st_uid != 0
                    or info.st_gid != self.device_gid or stat.S_IMODE(info.st_mode) != 0o660):
                raise RuntimeError(f"{path} must be a root:gpuq-device character device with mode 0660")
            try:
                os.getxattr(path, "system.posix_acl_access")
            except OSError as exc:
                if exc.errno not in (errno.ENODATA, errno.ENOTSUP):
                    raise
            else:
                raise RuntimeError(f"{path} has an unexpected access ACL")

    def prepare(self, job, gpus):
        account = pwd.getpwuid(job["uid"])
        if account.pw_name != job["owner"]:
            raise ValueError("the submitting account changed")
        groups = set(os.getgrouplist(account.pw_name, account.pw_gid))
        if self.device_gid in groups:
            raise ValueError("remove the submitting account from gpuq-device before using the queue")
        uuids = job["gpu"].split(",")
        allowed = [gpus[uuid]["path"] for uuid in uuids]
        denied = [gpu["path"] for uuid, gpu in gpus.items() if uuid not in uuids]
        self.check_devices((*allowed, *denied, *SHARED_DEVICES))
        payload = json.loads(job["payload"])
        payload.update(id=job["id"], uuids=uuids, allowed=allowed, denied=denied,
                       mem_mb=job["mem_mb"], log=job["log"], deadline=job["deadline"])
        data_path = self.state / f'{job["id"]}.json'
        data_path.write_text(json.dumps(payload), encoding="utf-8")
        # Keep the user's own supplementary groups so shared data directories stay readable.
        return data_path, allowed, sorted(groups - {account.pw_gid})

    def start(self, job, data_path, allowed, groups):
        groups = " ".join(str(gid) for gid in (self.device_gid, *groups))
        checked("/usr/bin/systemd-run", f'--unit={unit(job["id"])}', "--slice=gpuq.slice",
                "--service-type=exec", f'--uid={job["uid"]}',
                f"--property=SupplementaryGroups={groups}",
                "--property=DevicePolicy=closed",
                *(f"--property=DeviceAllow={path} rw" for path in (*allowed, *SHARED_DEVICES)),
                "--property=KillMode=control-group", "--property=TimeoutStartSec=15s",
                "--property=TimeoutStopSec=15s", "--property=NoNewPrivileges=yes",
                # The job holds gpuq-device; stop it from minting a set-GID program
                # that would let the user open GPUs outside the queue later.
                "--property=RestrictSUIDSGID=yes",
                "--property=LimitNOFILE=65536",
                "--property=RemainAfterExit=yes", f"--property=StandardInput=file:{data_path}",
                "--property=StandardOutput=journal",
                "--property=StandardError=inherit",
                "--", "/usr/bin/python3", str(Path(__file__).resolve()), "worker", timeout=20)

    def state_of(self, job_id):
        result = command("/usr/bin/systemctl", "show", "--no-pager",
                         "--property=LoadState,ActiveState,SubState,ExecMainCode,ExecMainStatus",
                         unit(job_id))
        properties = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if properties.get("LoadState") == "not-found":
            return "missing", "dead", None
        if result.returncode or not {"ActiveState", "SubState"} <= properties.keys():
            raise RuntimeError(result.stderr.strip() or "could not read job unit state")
        code = properties.get("ExecMainCode")
        status = properties.get("ExecMainStatus", "0")
        exit_code = (int(status) if code == "1" else -int(status)) if code in ("1", "2", "3") else None
        return properties["ActiveState"], properties["SubState"], exit_code

    def stop(self, job_id):
        active, _, _ = self.state_of(job_id)
        if active != "missing":
            checked("/usr/bin/systemctl", "stop", unit(job_id), timeout=20)
        active, _, _ = self.state_of(job_id)
        if active not in ("inactive", "failed", "missing"):
            raise RuntimeError("job unit has not stopped")
        events = CGROUP / "gpuq.slice" / unit(job_id) / "cgroup.events"
        try:
            if "populated 0" not in events.read_text().splitlines():
                raise RuntimeError("job cgroup still contains processes")
        except FileNotFoundError:
            pass
        # Failed transient units otherwise stay loaded in systemd forever.
        command("/usr/bin/systemctl", "reset-failed", unit(job_id))
        (self.state / f"{job_id}.json").unlink(missing_ok=True)


class Queue:
    def __init__(self, state, system, idle_seconds, interval, max_time=None):
        self.system = system
        self.idle_seconds = idle_seconds
        self.interval = interval
        self.max_time = max_time
        self.zeros = {}
        self.last = None
        self.lock = threading.Lock()
        self.db = sqlite3.connect(state / "queue.sqlite", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uid INTEGER NOT NULL,
                owner TEXT NOT NULL,
                payload TEXT NOT NULL,
                gpus INTEGER NOT NULL DEFAULT 1,
                mem_mb INTEGER,
                log TEXT,
                begin_at REAL,
                after_at REAL,
                time_s INTEGER,
                deadline REAL,
                status TEXT NOT NULL DEFAULT 'queued',
                gpu TEXT,
                reason TEXT,
                exit_code INTEGER
            );
            CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, id);
            DROP INDEX IF EXISTS active_gpu;
        """)
        # Upgrade databases written by earlier versions in place.
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(jobs)")}
        for name, kind in (("gpus", "INTEGER NOT NULL DEFAULT 1"), ("mem_mb", "INTEGER"),
                           ("log", "TEXT"), ("begin_at", "REAL"), ("time_s", "INTEGER"),
                           ("deadline", "REAL"), ("after_at", "REAL")):
            if name not in columns:
                self.db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
        # Every job needs a time limit; give one to jobs queued before that was required.
        self.db.execute("UPDATE jobs SET time_s=? WHERE time_s IS NULL AND status='queued'",
                        (max_time or 7 * 86400,))
        self.db.commit()

    @contextmanager
    def transaction(self):
        with self.lock, self.db:
            yield self.db

    def request(self, uid, data):
        if not isinstance(data, dict):
            raise ValueError("invalid request")
        action = data.get("action")
        if action == "submit":
            return self.submit(uid, data)
        with self.transaction() as db:
            if action == "status":
                active = db.execute(
                    f"SELECT {FIELDS} FROM jobs WHERE status IN "
                    "('queued', 'starting', 'running', 'stopping') ORDER BY id"
                ).fetchall()
                history = db.execute(
                    f"SELECT {FIELDS} FROM jobs WHERE status NOT IN "
                    "('queued', 'starting', 'running', 'stopping') AND (uid=? OR ?=0) "
                    "ORDER BY id DESC LIMIT 20", (uid, uid)
                ).fetchall()
                return {"gpus": self.summary(db), "jobs": [dict(row) for row in (*active, *history)]}
            job_id = data.get("id")
            if type(job_id) is not int or not 0 < job_id < 2**63:
                raise ValueError("invalid job ID")
            job = db.execute("SELECT uid, status, log FROM jobs WHERE id=?", (job_id,)).fetchone()
            if job is None or uid not in (0, job["uid"]):
                raise ValueError("job does not exist or belongs to another user")
            if action == "cancel":
                changed = db.execute(
                    "UPDATE jobs SET status=CASE WHEN status='queued' THEN 'cancelled' "
                    "ELSE 'stopping' END, reason='cancelled', "
                    "payload=CASE WHEN status='queued' THEN '' ELSE payload END "
                    "WHERE id=? AND status IN ('queued', 'starting', 'running')", (job_id,)
                ).rowcount
                return "Cancellation requested" if changed else f'Job is {job["status"]}'
            if action == "logs":
                # The client reads the file itself, with the user's own permissions.
                return job["log"]
            raise ValueError("unknown action")

    def submit(self, uid, data):
        if uid == 0:
            raise ValueError("submit as the regular user who will run the job")
        argv, cwd, env = data.get("argv"), data.get("cwd"), data.get("env")
        gpus, mem_mb, log = data.get("gpus", 1), data.get("mem_mb"), data.get("log")

        def clean(value):
            return isinstance(value, str) and "\0" not in value

        if (not isinstance(argv, list) or not argv or not all(map(clean, argv)) or not argv[0]
                or not clean(cwd) or not os.path.isabs(cwd)
                or not (log is None or (clean(log) and os.path.isabs(log)))
                or not isinstance(env, dict) or not all(
                    clean(key) and key and "=" not in key and clean(value)
                    for key, value in env.items())):
            raise ValueError("invalid command, working directory, log file or environment")
        with self.lock:
            sample = self.last
        if sample is None:
            raise ValueError("the scheduler has no GPU data yet; retry in a few seconds")
        sizes = sorted((gpu["total"] for gpu in sample["gpus"].values()), reverse=True)
        if type(gpus) is not int or not 1 <= gpus <= len(sizes):
            raise ValueError(f"--gpus must be between 1 and {len(sizes)}")
        if mem_mb is not None and (type(mem_mb) is not int or not 0 < mem_mb <= sizes[gpus - 1]):
            raise ValueError(f"--mem must be at most {gib(sizes[gpus - 1])} per GPU")
        time_s, begin_at = data.get("time_s"), data.get("begin_at")
        if type(time_s) is not int or time_s < 60:
            raise ValueError("--time is required (at least one minute), e.g. --time 4h")
        if self.max_time and time_s > self.max_time:
            raise ValueError(f"--time may be at most {span(self.max_time)} on this server")
        now = time.time()
        if begin_at is not None and (type(begin_at) not in (int, float)
                                     or not now < begin_at <= now + MAX_ADVANCE):
            raise ValueError("--begin must be in the future and within 60 days")
        owner = pwd.getpwuid(uid).pw_name
        # Keep only active payloads. Finished jobs need just their status and log path.
        payload = json.dumps(dict(argv=argv, cwd=cwd, env=env))
        with self.transaction() as db:
            after_at = estimate = None
            if begin_at is not None:
                estimate = self.check_booking(db, sample, now, dict(
                    id=2**62, gpus=gpus, mem_mb=mem_mb, begin_at=begin_at, after_at=None,
                    time_s=time_s))
                if estimate is not None:
                    # The slot is not free: wait in the queue instead, not before that time.
                    begin_at, after_at = None, begin_at
            job_id = db.execute("INSERT INTO jobs(uid, owner, payload, gpus, mem_mb, time_s, "
                                "begin_at, after_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                (uid, owner, payload, gpus, mem_mb, time_s, begin_at,
                                 after_at)).lastrowid
            db.execute("UPDATE jobs SET log=? WHERE id=?",
                       (log or os.path.join(cwd, f"gpuq-{job_id}.log"), job_id))
        if data.get("detail"):
            return dict(id=job_id, begin_at=begin_at, after_at=after_at, estimate=estimate)
        return job_id

    def check_booking(self, db, sample, now, new):
        """Decide whether a reservation can be guaranteed without delaying any queued job.

        Every job has a time limit, so the queue can be projected in the worst case. The
        reservation must start on time in that projection, and no queued job (including
        earlier reservations) may start later than it would without the reservation.
        Returns None if the slot is guaranteed. Otherwise the job has to wait in the queue
        like any other job (not before the requested time), and the return value is its
        worst-case start time.
        """
        gpus = sample["gpus"]
        outside = [proc for proc in sample["procs"] if proc["job"] is None]
        active = [dict(row) for row in
                  db.execute("SELECT * FROM jobs WHERE status IN (?, ?, ?)", ACTIVE)]
        queued = [dict(row) for row in
                  db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id")]
        before, ends = self.project(gpus, outside, active, queued, now, SLACK)

        def acceptable(begin):
            trial = dict(new, begin_at=begin)
            after, _ = self.project(gpus, outside, active, [*queued, trial], now, SLACK)
            if after.get(trial["id"]) != begin:
                return False
            return all(after.get(job_id, float("inf")) <= start + 1e-6
                       for job_id, start in before.items())

        if acceptable(new["begin_at"]):
            return None
        trial = dict(new, begin_at=None, after_at=new["begin_at"])
        after, _ = self.project(gpus, outside, active, [*queued, trial], now, SLACK)
        return after.get(trial["id"], float("inf"))

    def project(self, gpus, outside, active, queued, now, slack=0):
        """Worst-case schedule: assume every job runs to its time limit plus slack.

        Returns ({job id: projected start}, [projected end times]).
        """
        # Reservations end at a fixed time; only ordinary jobs drift with scheduling delays.
        def pad(job):
            return 0 if job["begin_at"] is not None else slack

        running = [dict(job, deadline=None if job["deadline"] is None
                        else job["deadline"] + pad(job)) for job in active]
        waiting = [dict(job) for job in queued]
        starts, ends, moment = {}, [], now
        ends += [job["deadline"] for job in running if job["deadline"] is not None]
        for _ in range(10000):
            running = [job for job in running
                       if job["deadline"] is None or job["deadline"] > moment]
            launched, failed = self.decide(gpus, outside, running, waiting, moment)
            done = {job["id"] for job, _ in failed}
            for job, uuids, end in launched:
                starts[job["id"]] = moment
                ends.append(end + pad(job))
                running.append(dict(job, gpu=",".join(uuids), deadline=end + pad(job)))
                done.add(job["id"])
            waiting = [job for job in waiting if job["id"] not in done]
            if not waiting:
                break
            events = [job["deadline"] for job in running
                      if job["deadline"] is not None and job["deadline"] > moment]
            events += [start for job in waiting
                       for start in (job["begin_at"], job["after_at"])
                       if start and start > moment]
            if not events:
                break
            moment = min(events)
        return starts, ends

    def decide(self, gpus, outside, active, queued, now):
        """Scheduling policy: which queued jobs start now, and which can never run.

        Reservations whose time has come go first, then everything else in submission
        order. If a job must wait for a reservation, or for its own "not before" time,
        later jobs may use idle GPUs only when their time limit ends before that moment.
        """
        book = self.ledger(dict(gpus=gpus, procs=outside), active)
        empty = self.ledger(dict(gpus=gpus, procs=[]), [])
        future = sorted((job for job in queued if job["begin_at"] and job["begin_at"] > now),
                        key=lambda job: (job["begin_at"], job["id"]))
        ready = sorted((job for job in queued if not job["begin_at"] or job["begin_at"] <= now),
                       key=lambda job: (job["begin_at"] is None, job["begin_at"] or 0, job["id"]))
        active, launched, failed, horizon = list(active), [], [], None
        for job in ready:
            end = self.end_of(job, now)
            if job["begin_at"] and end <= now:
                failed.append((job, "reservation expired"))
                continue
            if self.place(job, gpus, empty) is None:
                failed.append((job, "request exceeds GPU capacity"))
                continue
            if horizon is not None and (end is None or end > horizon):
                continue
            if job["after_at"] and job["after_at"] > now:
                horizon = job["after_at"] if horizon is None else min(horizon, job["after_at"])
                continue
            uuids = self.place(job, gpus, book)
            if uuids is None:
                if horizon is None:
                    break  # Strict submission order: later jobs never jump ahead.
                continue
            blocker = self.blocking(gpus, outside, active, future, job, uuids, end)
            if blocker is not None:
                horizon = blocker if horizon is None else min(horizon, blocker)
                continue
            launched.append((job, uuids, end))
            active.append(dict(job, gpu=",".join(uuids), deadline=end))
            for uuid in uuids:
                self.book_job(book[uuid], gpus[uuid], job["mem_mb"])
        return launched, failed

    @staticmethod
    def end_of(job, now):
        """When a queued job would release its GPUs if started now (None = unknown)."""
        if job["begin_at"] is not None:
            return job["begin_at"] + job["time_s"]
        return now + job["time_s"] if job["time_s"] else None

    def fits_at(self, gpus, outside, jobs, future, target):
        """Can reservation target start on time, given jobs that may still run then?"""
        moment = target["begin_at"]
        running = [job for job in jobs if job["deadline"] is None or job["deadline"] > moment]
        book = self.ledger(dict(gpus=gpus, procs=outside), running)
        for job in future:
            if job is target:
                return self.place(job, gpus, book) is not None
            if job["begin_at"] <= moment < job["begin_at"] + job["time_s"]:
                for uuid in self.place(job, gpus, book) or []:
                    self.book_job(book[uuid], gpus[uuid], job["mem_mb"])
        return True

    def blocking(self, gpus, outside, active, future, job, uuids, end):
        """Return the start of the first reservation that starting job now would break."""
        candidate = dict(job, gpu=",".join(uuids), deadline=end)
        for target in future:
            if end is not None and end <= target["begin_at"]:
                break
            if not self.fits_at(gpus, outside, [*active, candidate], future, target):
                return target["begin_at"]
        return None

    @staticmethod
    def ledger(sample, jobs):
        """Per GPU: memory promised to queue jobs, exclusivity and memory used outside the queue."""
        gpus = sample["gpus"]
        book = {uuid: dict(reserved=0, exclusive=False, external=0, used=0) for uuid in gpus}
        for job in jobs:
            for uuid in (job["gpu"] or "").split(","):
                if uuid in book:
                    Queue.book_job(book[uuid], gpus[uuid], job["mem_mb"])
        for proc in sample["procs"]:
            entry = book.get(proc["gpu"])
            if entry is not None:
                entry["used"] += proc["mem"]
                if proc["job"] is None:
                    entry["external"] += proc["mem"]
        return book

    @staticmethod
    def book_job(entry, gpu, mem_mb):
        if mem_mb is None:
            entry["exclusive"] = True
            entry["reserved"] += gpu["total"]
        else:
            entry["reserved"] += mem_mb

    @staticmethod
    def place(job, gpus, book):
        """Best fit: pack shared jobs onto the fullest GPU that still has room."""
        fits = []
        for uuid, entry in book.items():
            free = gpus[uuid]["total"] - entry["reserved"] - entry["external"]
            if job["mem_mb"] is None:
                ok = entry["reserved"] == 0
            else:
                ok = not entry["exclusive"] and free >= job["mem_mb"]
            if ok:
                fits.append((free, gpus[uuid]["index"], uuid))
        if len(fits) < job["gpus"]:
            return None
        return [uuid for _, _, uuid in sorted(fits)[:job["gpus"]]]

    def summary(self, db):
        sample = self.last
        if sample is None:
            return []
        jobs = db.execute("SELECT gpu, mem_mb FROM jobs WHERE status IN (?, ?, ?)", ACTIVE).fetchall()
        book = self.ledger(sample, jobs)
        return [dict(uuid=uuid, index=gpu["index"], total=gpu["total"],
                     reserved=min(book[uuid]["reserved"], gpu["total"]),
                     used=book[uuid]["used"], busy=gpu["util"])
                for uuid, gpu in sorted(sample["gpus"].items(), key=lambda item: item[1]["index"])]

    def reserve(self, job_id, uuids, deadline=None):
        with self.transaction() as db:
            changed = db.execute("UPDATE jobs SET status='starting', gpu=?, deadline=? "
                                 "WHERE id=? AND status='queued'",
                                 (",".join(uuids), deadline, job_id)).rowcount
            if not changed:
                return None
            return dict(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def transition(self, job_id, previous, status, reason=None, code=None):
        with self.transaction() as db:
            db.execute("UPDATE jobs SET status=?, reason=?, exit_code=?, "
                       "payload=CASE WHEN ? IN ('starting', 'running', 'stopping') "
                       "THEN payload ELSE '' END WHERE id=? AND status=?",
                       (status, reason, code, status, job_id, previous))

    def retire(self, job):
        job_id = job["id"]
        self.zeros.pop(job_id, None)
        self.system.stop(job_id)
        reason = job["reason"]
        status = reason if reason in END_STATES else "failed"
        self.transition(job_id, "stopping", status, reason, job["exit_code"])
        logging.info("job %s released %s (%s)", job_id, job["gpu"], reason)

    def reconcile(self, job, sample, now, wall):
        job_id, status = job["id"], job["status"]
        if status == "stopping":
            self.retire(job)
            return
        active, substate, code = self.system.state_of(job_id)
        if active == "active" and substate == "running":
            if status == "starting":
                self.transition(job_id, status, "running")
                status = "running"
            if job["deadline"] is not None and wall >= job["deadline"]:
                self.transition(job_id, status, "stopping", "timeout")
                return
            if sample is None:
                self.zeros.pop(job_id, None)
                return
            procs = [proc for proc in sample["procs"] if proc["job"] == job_id]
            if job["mem_mb"] is not None:
                for uuid in job["gpu"].split(","):
                    used = sum(proc["mem"] for proc in procs if proc["gpu"] == uuid)
                    if used > job["mem_mb"]:
                        logging.info("job %s uses %s MiB on %s, over its %s MiB request",
                                     job_id, used, uuid, job["mem_mb"])
                        self.transition(job_id, status, "stopping", "over-memory")
                        return
            states = [proc["active"] for proc in procs]
            if None in states or any(states):
                self.zeros.pop(job_id, None)
                return
            start, last = self.zeros.get(job_id, (now, now))
            if now - last > 2 * self.interval:
                start = now
            self.zeros[job_id] = (start, now)
            if now - start < self.idle_seconds:
                return
            reason = "idle"
        elif active in ("activating", "deactivating", "reloading"):
            self.zeros.pop(job_id, None)
            return
        elif active == "missing":
            reason = "lost"
        else:
            reason = "done" if code == 0 and active != "failed" else "failed"
        self.transition(job_id, status, "stopping", reason, code)

    def schedule(self, sample, now):
        gpus = sample["gpus"]
        outside = [proc for proc in sample["procs"] if proc["job"] is None]
        with self.transaction() as db:
            active = [dict(row) for row in
                      db.execute("SELECT * FROM jobs WHERE status IN (?, ?, ?)", ACTIVE)]
            queued = [dict(row) for row in
                      db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id")]
        launched, failed = self.decide(gpus, outside, active, queued, now)
        for job, reason in failed:
            self.transition(job["id"], "queued", "failed", reason)
        for job, uuids, end in launched:
            job = self.reserve(job["id"], uuids, end)
            if job is None:
                continue
            try:
                data_path, allowed, groups = self.system.prepare(job, gpus)
                self.system.start(job, data_path, allowed, groups)
            except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                self.transition(job["id"], "starting", "stopping", f"launch failed: {exc}")
                logging.warning("job %s launch failed: %s", job["id"], exc)
            else:
                self.transition(job["id"], "starting", "running")
                logging.info("job %s assigned %s", job["id"], job["gpu"])

    def tick(self):
        try:
            sample = self.system.sample()
        except TELEMETRY_ERRORS as exc:
            logging.warning("GPU telemetry unavailable: %s", exc)
            sample = None
        with self.lock:
            self.last = sample or self.last
        now, wall = time.monotonic(), time.time()
        with self.transaction() as db:
            jobs = db.execute("SELECT * FROM jobs WHERE status IN (?, ?, ?)", ACTIVE).fetchall()
        for job in jobs:
            try:
                self.reconcile(job, sample, now, wall)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                logging.warning("job %s: %s", job["id"], exc)
        if sample is None:
            return
        try:
            self.system.check_devices(
                (*[gpu["path"] for gpu in sample["gpus"].values()], *SHARED_DEVICES))
        except (OSError, RuntimeError) as exc:
            logging.warning("GPU provisioning paused: %s", exc)
            return
        self.schedule(sample, wall)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(5)
        _, uid, _ = struct.unpack("3i", self.request.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        try:
            line = self.rfile.readline(LIMIT + 1)
            if len(line) > LIMIT or not line.endswith(b"\n"):
                raise ValueError("invalid or oversized request")
            response = {"result": self.server.queue.request(uid, json.loads(line))}
        except (ValueError, KeyError, RecursionError) as exc:
            response = {"error": str(exc)}
        except (OSError, RuntimeError, sqlite3.Error, subprocess.SubprocessError):
            logging.exception("queue request failed")
            response = {"error": "queue request failed"}
        try:
            self.wfile.write(json.dumps(response).encode() + b"\n")
        except OSError:
            pass


def daemon(idle_seconds, interval, max_time=None):
    if os.geteuid() != 0 or not (CGROUP / "cgroup.controllers").is_file():
        raise RuntimeError("daemon requires root and unified cgroup v2")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    os.umask(0o077)
    queue = Queue(STATE, System(STATE), idle_seconds, interval, max_time)
    SOCKET.unlink(missing_ok=True)
    with socketserver.UnixStreamServer(str(SOCKET), Handler) as server:
        server.queue = queue
        os.chown(SOCKET, 0, grp.getgrnam("gpuq-submit").gr_gid)
        os.chmod(SOCKET, 0o660)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        while True:
            before = time.monotonic()
            queue.tick()
            time.sleep(max(0, interval - (time.monotonic() - before)))


def worker():
    if os.geteuid() == 0:
        raise RuntimeError("refusing to run a job as root")
    data = json.load(sys.stdin)
    with open("/dev/null", "rb") as null:
        os.dup2(null.fileno(), 0)
    # Verify actual device isolation before running any user-controlled code.
    for path in (*SHARED_DEVICES, *data["allowed"]):
        os.close(os.open(path, os.O_RDWR | os.O_CLOEXEC))
    for path in data["denied"]:
        try:
            other = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except PermissionError:
            continue
        os.close(other)
        raise RuntimeError("GPU isolation failed: the job can open a GPU it was not given")
    os.chdir(data["cwd"])
    log = os.open(data["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)
    limit = f', GPU memory limit {data["mem_mb"]} MiB' if data["mem_mb"] else ""
    if data.get("deadline"):
        limit += f', ends by {time.strftime("%Y-%m-%d %H:%M", time.localtime(data["deadline"]))}'
    os.write(log, f'[gpuq] job {data["id"]} started {time.strftime("%Y-%m-%d %H:%M:%S")} '
                  f'on {",".join(data["uuids"])}{limit}\n'.encode())
    os.dup2(log, 1)
    os.dup2(log, 2)
    env = data["env"]
    env["CUDA_VISIBLE_DEVICES"] = ",".join(data["uuids"])
    env["GPUQ_JOB_ID"] = str(data["id"])
    env.pop("GPUQ_MEM_MB", None)
    if data["mem_mb"]:
        env["GPUQ_MEM_MB"] = str(data["mem_mb"])
    env.pop("GPUQ_END_TIME", None)
    if data.get("deadline"):
        env["GPUQ_END_TIME"] = str(int(data["deadline"]))
    os.execvpe(data["argv"][0], data["argv"], env)


def call(data):
    message = json.dumps(data).encode() + b"\n"
    if len(message) > LIMIT:
        raise ValueError("command and environment are too large")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(8)
        client.connect(str(SOCKET))
        client.sendall(message)
        with client.makefile("rb") as stream:
            response = json.loads(stream.readline())
    if "error" in response:
        raise ValueError(response["error"])
    return response["result"]


def show_status(result):
    gpus = result["gpus"]
    names = {gpu["uuid"]: str(gpu["index"]) for gpu in gpus}
    if gpus:
        print(f'{"GPU":<4} {"RESERVED/TOTAL":<16} {"USED":<8} BUSY')
        for gpu in gpus:
            busy = "?" if gpu["busy"] is None else ("yes" if gpu["busy"] else "no")
            print(f'{gpu["index"]:<4} {gib(gpu["reserved"]) + "/" + gib(gpu["total"]):<16} '
                  f'{gib(gpu["used"]):<8} {busy}')
        print()
    now = time.time()
    print(f'{"ID":>6}  {"USER":<12}  {"STATUS":<12}  {"GPU":<5}  {"MEM/GPU":<7}  '
          f'{"TIME":<24}  RESULT')
    for job in result["jobs"]:
        result_text = job["reason"] or ""
        if job["exit_code"] is not None:
            result_text += f' (exit {job["exit_code"]})'
        placed = ",".join(names.get(uuid, "?") for uuid in job["gpu"].split(",")) \
            if job["gpu"] else f'({job["gpus"]})'
        mem = gib(job["mem_mb"]) if job["mem_mb"] else "whole"
        print(f'{job["id"]:>6}  {job["owner"]:<12}  {job["status"]:<12}  {placed:<5}  '
              f'{mem:<7}  {when(job, now):<24}  {result_text}')


def when(job, now):
    if job["status"] == "queued" and job["begin_at"]:
        begin = job["begin_at"]
        return f'booked {clock(begin)}-{clock(begin + job["time_s"], begin)}'
    if job["status"] in ACTIVE and job["deadline"]:
        return f'until {clock(job["deadline"], now)}'
    if job["status"] == "queued" and job["after_at"] and job["after_at"] > now:
        return f'after {clock(job["after_at"], now)}, max {span(job["time_s"])}'
    if job["status"] == "queued" and job["time_s"]:
        return f'max {span(job["time_s"])}'
    return "-"


def main():
    parser = argparse.ArgumentParser(description="Request GPUs and run a queued command.")
    actions = parser.add_subparsers(dest="action", required=True)
    submit = actions.add_parser("submit", help="queue a command")
    submit.add_argument("--gpus", type=int, default=1, help="number of GPUs (default 1)")
    submit.add_argument("--mem", type=parse_mem, metavar="SIZE",
                        help="GPU memory per GPU, e.g. 20G; omit to take whole GPUs")
    submit.add_argument("--log", help="output file (default ./gpuq-<id>.log)")
    submit.add_argument("--time", type=parse_duration, metavar="DURATION", required=True,
                        help="required: maximum run time, e.g. 4h, 90m, 1d; "
                             "the job is stopped after it")
    submit.add_argument("--begin", type=parse_begin, metavar="TIME",
                        help="start at this time, e.g. '12-05 09:00', '09:00', '+2h'; "
                             "if the slot is taken the job queues and starts later")
    submit.add_argument("argv", nargs=argparse.REMAINDER)
    actions.add_parser("status", help="show GPUs, the queue and recent personal history")
    logs = actions.add_parser("logs", help="show the end of a job's output")
    logs.add_argument("-f", "--follow", action="store_true")
    logs.add_argument("id", type=int)
    actions.add_parser("cancel", help="cancel a queued or running job").add_argument("id", type=int)
    daemon_parser = actions.add_parser("daemon")
    daemon_parser.add_argument("--idle-seconds", type=int, default=7200)
    daemon_parser.add_argument("--interval", type=float, default=5)
    daemon_parser.add_argument("--max-time", type=parse_duration, metavar="DURATION",
                               default=7 * 86400, help="largest --time a user may ask for "
                                                       "(default 7d)")
    actions.add_parser("configure-devices")
    actions.add_parser("worker")
    args = parser.parse_args()
    try:
        if args.action == "daemon":
            if not (0.2 <= args.interval < args.idle_seconds):
                raise ValueError("require 0.2 <= interval < idle-seconds")
            daemon(args.idle_seconds, args.interval, args.max_time)
        elif args.action == "worker":
            worker()
        elif args.action == "configure-devices":
            if os.geteuid() != 0:
                raise RuntimeError("configuring NVIDIA device permissions requires root")
            System(STATE).configure_devices()
        elif args.action == "submit":
            argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
            if not argv:
                raise ValueError("usage: gpuq submit --time 4h [--gpus N] [--mem 20G] "
                                 "[--begin '12-05 09:00'] -- COMMAND [ARG ...]")
            log = os.path.abspath(args.log) if args.log else None
            job = call(dict(action="submit", argv=argv, cwd=os.getcwd(), env=dict(os.environ),
                            gpus=args.gpus, mem_mb=args.mem, log=log,
                            time_s=args.time, begin_at=args.begin, detail=True))
            print(job["id"])
            if job["begin_at"]:
                print(f'reserved from {clock(job["begin_at"])}', file=sys.stderr)
            elif job["after_at"]:
                latest = job["estimate"]
                print(f'{clock(job["after_at"])} is not free, so job {job["id"]} waits in the '
                      "queue and starts when its turn comes"
                      + (f', at the latest around {clock(latest)}' if latest != float("inf")
                         else ""), file=sys.stderr)
        elif args.action == "status":
            show_status(call(dict(action="status")))
        elif args.action == "logs":
            path = call(dict(action="logs", id=args.id))
            os.execvp("tail", ["tail", "-n", "50", *(["-F"] if args.follow else []), "--", path])
        else:
            print(call(dict(action=args.action, id=args.id)))
    except (OSError, RuntimeError, ValueError, KeyError, ET.ParseError, subprocess.SubprocessError) as exc:
        sys.exit(f"gpuq: {exc}")


if __name__ == "__main__":
    main()
