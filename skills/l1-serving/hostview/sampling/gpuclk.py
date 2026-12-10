# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""gpuclk.py OUTDIR STOP_FILE [--with-pid PID]: each GPU's clocks, power and temperatures, 1 Hz, until STOP_FILE.

The node sampler (atom_sysprof_node.py) starts it beside itself with the same OUTDIR and STOP
file and the node sampler's pid: it stops on STOP_FILE or when that pid is gone. Host side,
stdlib only, Python >= 3.10 (the nodes' python3). Every tick, each amdgpu card that the node
sampler samples (card<N> with gpu_busy_percent), from its hwmon:

  gpuclk-<host>.csv  epoch,gpu,sclk_mhz,mclk_mhz,power_w,power_cap_w,temp_junction_c,temp_mem_c
                     gpu = PCI address (as gpu-<host>.csv); an unreadable value is empty.
                     hwmon freq1/2_input Hz (labels sclk / mclk), power1_input uW (PPT;
                     power1_average where there is no input), power1_cap uW, temp2/3_input
                     m°C (labels junction / mem); a label found elsewhere wins over the index.

Once at start (the KFD gpu_id of kfdvram-<host>.csv -> the PCI address):

  gpumap-<host>.csv  gpu,card,kfd_node,kfd_gpu_id from /sys/class/kfd/kfd/topology/nodes/N
                     (properties: location_id = bus << 8 | device << 3 | function, domain)
  gpuclk-<host>.log  what it found, pauses, the first error of each file, and at exit its own cost

None while OUTDIR/GPU_PAUSE exists (node_sampler.py's G1 pause stops every GPU read).
Each file is opened once and re-read with pread at offset 0 (sysfs re-runs show()).
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import socket
import sys
import time
import traceback
from pathlib import Path

HEADER = "epoch,gpu,sclk_mhz,mclk_mhz,power_w,power_cap_w,temp_junction_c,temp_mem_c"
MAP_HEADER = "gpu,card,kfd_node,kfd_gpu_id"
# column -> (hwmon label, file when no file has the label, fallback file, divisor, decimals)
FIELDS = (
    ("sclk_mhz", "sclk", "freq1_input", None, 1e6, 0),
    ("mclk_mhz", "mclk", "freq2_input", None, 1e6, 0),
    ("power_w", "PPT", "power1_input", "power1_average", 1e6, 1),
    ("power_cap_w", None, "power1_cap", None, 1e6, 0),
    ("temp_junction_c", "junction", "temp2_input", None, 1e3, 0),
    ("temp_mem_c", "mem", "temp3_input", None, 1e3, 0),
)
REOPEN_S = 30.0  # a file that failed is reopened at most this often


def pci_of(domain: int, location_id: int) -> str:
    """A KFD topology node's PCI address, as /sys/class/drm/cardN/device names it."""
    bus, dev, fn = location_id >> 8, (location_id >> 3) & 0x1F, location_id & 0x7
    return f"{domain:04x}:{bus:02x}:{dev:02x}.{fn:x}"


def read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def hwmon_files(hw: Path) -> dict[str, Path | None]:
    """Column -> the hwmon file it reads: by label (``*_label``) first, else the index."""
    labels = {}
    for f in hw.glob("*_label"):
        labels.setdefault(read_text(f), hw / f.name.replace("_label", "_input"))
    out: dict[str, Path | None] = {}
    for col, label, name, alt, _, _ in FIELDS:
        found = (labels.get(label), hw / name, hw / alt if alt else None)
        out[col] = next((p for p in found if p is not None and p.exists()), None)
    return out


def find_gpus(sysfs: Path) -> list[tuple[str, str, dict[str, Path | None]]]:
    """(PCI address, card, files) of every card node_sampler.py samples that has a hwmon."""
    out = []
    for d in sorted((sysfs / "class/drm").glob("card*")):
        dev = d / "device"
        if not re.fullmatch(r"card\d+", d.name) or not (dev / "gpu_busy_percent").exists():
            continue
        hws = sorted((dev / "hwmon").glob("hwmon*"))
        hw = next((h for h in hws if read_text(h / "name") == "amdgpu"), hws[0] if hws else None)
        if hw is not None:
            out.append((dev.resolve().name, d.name, hwmon_files(hw)))
    return sorted(out)


def kfd_map(sysfs: Path, cards: dict[str, str]) -> list[tuple[str, str, str, str]]:
    """(PCI, card, KFD node, KFD gpu_id) of every KFD GPU node, plus cards KFD does not list."""
    rows, seen = [], set()
    nodes = (sysfs / "class/kfd/kfd/topology/nodes").glob("*")
    for n in sorted(nodes, key=lambda p: int(p.name) if p.name.isdigit() else -1):
        gid = read_text(n / "gpu_id")
        if not n.name.isdigit() or not gid.isdigit() or gid == "0":
            continue  # a CPU node
        props = dict(line.split()[:2] for line in read_text(n / "properties").splitlines() if " " in line)
        try:
            pci = pci_of(int(props.get("domain", "0")), int(props["location_id"]))
        except (KeyError, ValueError):
            continue
        rows.append((pci, cards.get(pci, ""), n.name, gid))
        seen.add(pci)
    rows += [(pci, card, "", "") for pci, card in sorted(cards.items()) if pci not in seen]
    return rows


class Reader:
    """One sysfs attribute, opened once, re-read with pread; reopened after a failure."""

    __slots__ = ("errors", "failed_at", "fd", "path")

    def __init__(self, path: Path | None):
        self.path, self.fd, self.failed_at, self.errors = path, None, -REOPEN_S, 0

    def value(self, now: float) -> int | None:
        if self.path is None:
            return None
        try:
            if self.fd is None:
                if now - self.failed_at < REOPEN_S:
                    return None
                self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            return int(os.pread(self.fd, 64, 0).split()[0])
        except (OSError, ValueError, IndexError):
            self.errors += 1
            self.failed_at = now
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
            return None

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def start_ticks(proc: Path, pid: int) -> str | None:
    """Field 22 of /proc/<pid>/stat (start time): a pid reused by another process differs."""
    s = read_text(proc / str(pid) / "stat")
    return s[s.rindex(")") + 2 :].split()[19] if ")" in s else None


def sample(readers, t: float, log) -> str:
    """One tick's rows: a line per GPU, every column read once."""
    lines = []
    for pci, rs in readers:
        vals = []
        for r, (col, _, _, _, div, digits) in zip(rs, FIELDS):
            v = r.value(t)
            if v is None and r.errors == 1 and r.path is not None:
                log.write(f"{t:.3f} {pci} {col}: {r.path} unreadable (retried every {REOPEN_S:g} s)\n")
            vals.append("" if v is None else f"{v / div:.{digits}f}")
        lines.append(f"{t:.3f},{pci}," + ",".join(vals) + "\n")
    return "".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("stop", type=Path)
    ap.add_argument("--with-pid", type=int, help="stop when this process (the node sampler) is gone")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--sys", type=Path, default=Path("/sys"))
    ap.add_argument("--proc", type=Path, default=Path("/proc"))
    ap.add_argument("--host", default=socket.gethostname())
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f"gpuclk-{a.host}.log", "a", buffering=1) as log:
        try:
            return run(a, log)
        except Exception:  # noqa: BLE001 - the wrapper sends stderr to /dev/null: the log keeps why
            log.write(f"{time.time():.3f} failed:\n{traceback.format_exc()}")
            return 1


def run(a: argparse.Namespace, log) -> int:
    """Sample until STOP or the watched pid is gone; 0 also when there is no GPU."""
    gpus = find_gpus(a.sys)
    if not gpus:
        log.write(f"{time.time():.3f} no amdgpu card with a hwmon under {a.sys}/class/drm: nothing to sample\n")
        return 0
    with open(a.out / f"gpumap-{a.host}.csv", "w") as f:
        f.write(MAP_HEADER + "\n")
        f.writelines(",".join(row) + "\n" for row in kfd_map(a.sys, {pci: card for pci, card, _ in gpus}))
    readers = [(pci, [Reader(files[col]) for col, *_ in FIELDS]) for pci, _, files in gpus]
    missing = sorted({col for _, _, files in gpus for col, p in files.items() if p is None})
    cards = ", ".join(f"{c}={p}" for p, c, _ in gpus)
    log.write(f"{time.time():.3f} start: {len(gpus)} GPUs ({cards}); missing: {', '.join(missing) or 'none'}; "
              f"pid {os.getpid()}\n")
    watch = start_ticks(a.proc, a.with_pid) if a.with_pid else None
    why, ticks, paused, wall_s, wall_max, cpu_s = "", 0, False, 0.0, 0.0, 0.0
    with open(a.out / f"gpuclk-{a.host}.csv", "a", buffering=1) as out:
        if out.tell() == 0:
            out.write(HEADER + "\n")
        due = time.monotonic()
        while True:
            w0, c0 = time.monotonic(), time.process_time()
            if a.stop.exists():
                why = "STOP"
            elif a.with_pid and (watch is None or start_ticks(a.proc, a.with_pid) != watch):
                why = f"pid {a.with_pid} gone"
            if why:
                break
            t = time.time()
            pause = (a.out / "GPU_PAUSE").exists()
            if pause != paused:
                paused = pause
                log.write(f"{t:.3f} gpu sampling {'paused' if pause else 'resumed'}\n")
            if not pause:
                out.write(sample(readers, t, log))
                ticks += 1
                wall = time.monotonic() - w0
                wall_s, wall_max, cpu_s = wall_s + wall, max(wall_max, wall), cpu_s + time.process_time() - c0
            due = max(due + a.every, time.monotonic())  # a slow tick does not pile up
            time.sleep(max(due - time.monotonic(), 0.0))
    for _, rs in readers:
        for r in rs:
            r.close()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    n = max(ticks, 1)
    log.write(f"{time.time():.3f} stop ({why}): {ticks} ticks of {len(gpus)} GPUs; per tick {1e3 * cpu_s / n:.3f} ms "
              f"CPU, {1e3 * wall_s / n:.3f} ms wall (max {1e3 * wall_max:.2f}); whole process "
              f"{ru.ru_utime + ru.ru_stime:.3f} s CPU, max RSS {ru.ru_maxrss / 1024:.1f} MiB\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
