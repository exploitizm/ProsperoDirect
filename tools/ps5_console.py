#!/usr/bin/env python3
"""Put the probe title on a console with an FTP server, choose its steps, start it and read its log.

  python3 tools/ps5_console.py HOST look                 what is there (changes nothing)
  python3 tools/ps5_console.py HOST put                  upload build/ps5/PPSA99190 to /data/homebrew
  python3 tools/ps5_console.py HOST run "hello submit"   write the steps, start the title, follow the log until it ends
  python3 tools/ps5_console.py HOST log
  python3 tools/ps5_console.py HOST images DIR           fetch the pictures of the step `image`
  python3 tools/ps5_console.py HOST send FILE            put a file into /data/pagc, such as build/compute/compute.bin
  python3 tools/ps5_console.py HOST fetch NAME DIR       and get one from there

`run` starts the title through a control service on port 9031 that takes "launch|status TITLE" lines. Without one, start the
title from the home screen. Only this title's folder and /data/pagc are ever written.
"""
import ftplib
import hashlib
import io
import re
import socket
import sys
import threading
import time
from pathlib import Path

TITLE = "PPSA99190"
LOCAL = Path(__file__).resolve().parents[1] / "build/ps5" / TITLE
REMOTE, WORK = f"/data/homebrew/{TITLE}", "/data/pagc"


def ftp(host):
    f = ftplib.FTP()
    f.connect(host, 2121, 10)
    f.login()
    return f


def read(f, path):
    b = io.BytesIO()
    try:
        f.retrbinary(f"RETR {path}", b.write)
    except ftplib.error_perm:
        return None
    return b.getvalue()


def mkdir(f, path):
    try:
        f.mkd(path)
    except ftplib.error_perm:
        pass


def names(f, path):
    try:
        lines = []
        f.dir(path, lines.append)
        return [x.split(None, 8)[-1] for x in lines]
    except ftplib.error_perm:
        return []


def store(f, path, data):
    if read(f, path) is not None:
        f.delete(path)                                  # some servers refuse to overwrite
    f.storbinary(f"STOR {path}", io.BytesIO(data))
    if hashlib.sha256(read(f, path) or b"").digest() != hashlib.sha256(data).digest():
        raise SystemExit(f"{path}: what the console holds is not what was sent")


def send_large(host, path, local):
    """Streams a file and streams it back on a second connection for its hash; fails if they differ."""
    f = ftp(host)
    try:
        f.delete(path)
    except ftplib.error_perm:
        pass
    sent, got = hashlib.sha256(), hashlib.sha256()
    with open(local, "rb") as g:
        f.storbinary(f"STOR {path}", g, 1 << 20, sent.update)
    f.close()
    f = ftp(host)
    f.retrbinary(f"RETR {path}", got.update, 1 << 20)
    if sent.digest() != got.digest():
        raise SystemExit(f"{path}: what the console holds is not what was sent")
    f.close()
    print(local.name, local.stat().st_size, sent.hexdigest()[:16])


def ctl(host, line, timeout=60):
    try:
        with socket.create_connection((host, 9031), 5) as s:
            s.settimeout(timeout)
            s.sendall(line.encode() + b"\n")
            return s.makefile().readline().strip()
    except OSError as e:
        return f"no answer ({e})"


class SystemLog(threading.Thread):
    """The console's system log (port 3232) while a run lasts: the only place that says why a title was refused."""

    def __init__(self, host):
        super().__init__(daemon=True)
        self.data, self.sock = b"", None
        try:
            self.sock = socket.create_connection((host, 3232), 3)
            self.sock.settimeout(1)
            self.start()
        except OSError:
            pass

    def run(self):
        while self.sock:
            try:
                part = self.sock.recv(65536)
            except TimeoutError:
                continue
            except (OSError, AttributeError):
                return
            if not part:
                return
            self.data += part

    def text(self):
        return self.data.decode(errors="replace")

    def crash(self, pid):
        """The kernel's report for this process, once there is one."""
        t = self.text()
        if not pid or f"App Crash : PID={int(pid):#x}," not in t:
            return None
        keep = re.findall(r"^# (?:exception|=== |Refer|r[a-z0-9]+ ?:|[0-9a-f]{16}|/).*|^.*(?:GPU|Gfx|gfx).*(?:[Ff]ault|hang|HANG|error).*", t, re.M)
        return "\n".join(keep[-60:])

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None


def look(host):
    for port, what in ((2121, "FTP"), (9021, "ELF loader"), (9031, "title control"), (3232, "system log")):
        try:
            socket.create_connection((host, port), 3).close()
            print(f"port {port} {what}: open")
        except OSError as e:
            print(f"port {port} {what}: {e}")
    f = ftp(host)
    print("/data/homebrew:", names(f, "/data/homebrew"))
    print(f"{REMOTE}:", names(f, REMOTE), f"{WORK}:", names(f, WORK))
    print("registered:", TITLE in names(f, "/user/app"))
    print("control:", ctl(host, "ping"), "|", ctl(host, f"status {TITLE}"))


def put(host):
    f = ftp(host)
    old = read(f, f"{REMOTE}/sce_sys/param.json")
    if (old and b" probes" not in old) or (not old and names(f, REMOTE)):
        raise SystemExit(f"{REMOTE} belongs to another title")
    if ctl(host, f"status {TITLE}").startswith("ok running"):
        raise SystemExit("the title is running")
    for d in ("", *sorted(str(p.relative_to(LOCAL)) for p in LOCAL.rglob("*") if p.is_dir())):
        mkdir(f, f"{REMOTE}/{d}".rstrip("/"))
    for p in sorted(LOCAL.rglob("*")):
        if p.is_file():
            store(f, f"{REMOTE}/{p.relative_to(LOCAL)}", p.read_bytes())
            print(p.relative_to(LOCAL), p.stat().st_size)


def run(host, steps, limit):
    if not re.fullmatch(r"[a-z0-9: ]+", steps):
        raise SystemExit("steps: names and numbers only")
    f = ftp(host)
    if ctl(host, f"status {TITLE}").startswith("ok running"):
        raise SystemExit("the title is running")
    mkdir(f, WORK)
    store(f, f"{WORK}/steps.txt", steps.encode() + b"\n")
    store(f, f"{WORK}/stay.txt", b"the title waits for the PC to close it\n")
    if read(f, f"{WORK}/log.txt") is not None:
        f.delete(f"{WORK}/log.txt")
    f.close()
    klog = SystemLog(host)
    answer = ctl(host, f"launch {TITLE}")
    pid = (re.findall(r"pid=(\d+)", answer) or [None])[0]
    print("launch:", answer, flush=True)
    seen, end = 0, time.time() + limit
    while time.time() < end:
        f = ftp(host)
        log = (read(f, f"{WORK}/log.txt") or b"").decode(errors="replace")
        f.close()
        print(log[seen:], end="", flush=True)
        seen = len(log)
        if re.search(r"^done, \d+ failed$|^unknown step|^the GPU is not idle", log, re.M):
            time.sleep(1)
            print("closed:", ctl(host, f"kill {TITLE}"))
            break
        if klog.crash(pid) is not None:
            time.sleep(2)
            print("-- the console reports a crash\n" + klog.crash(pid))
            print("closed:", ctl(host, f"kill {TITLE}"))
            break
        if not ctl(host, f"status {TITLE}").startswith("ok running") and seen:
            print("-- the title is not running any more")
            break
        time.sleep(2)
    else:
        print("-- no end within the time limit")
        print("closed:", ctl(host, f"kill {TITLE}"))
    klog.close()
    (LOCAL.parent / "klog.txt").write_text(klog.text())
    print("status:", ctl(host, f"status {TITLE}"))


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[1] in ("look", "put"):
        {"look": look, "put": put}[a[1]](a[0])
    elif len(a) in (3, 4) and a[1] == "run":
        run(a[0], a[2], float(a[3]) if len(a) == 4 else 60)
    elif len(a) == 2 and a[1] == "log":
        print((read(ftp(a[0]), f"{WORK}/log.txt") or b"no log\n").decode(errors="replace"), end="")
    elif len(a) == 3 and a[1] == "images":
        Path(a[2]).mkdir(parents=True, exist_ok=True)
        for name in ("clear.raw", "triangle.raw", "gears.raw"):
            (Path(a[2]) / name).write_bytes(read(ftp(a[0]), f"{WORK}/{name}") or b"")
    elif len(a) == 3 and a[1] == "send":
        f = ftp(a[0])
        mkdir(f, WORK)
        if Path(a[2]).stat().st_size > 64 << 20:
            f.close()
            send_large(a[0], f"{WORK}/{Path(a[2]).name}", Path(a[2]))
        else:
            store(f, f"{WORK}/{Path(a[2]).name}", Path(a[2]).read_bytes())
    elif len(a) == 4 and a[1] == "fetch" and re.fullmatch(r"[a-z0-9.]+", a[2]):
        (Path(a[3]) / a[2]).write_bytes(read(ftp(a[0]), f"{WORK}/{a[2]}") or b"")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
