"""Race-safe process metadata supervision; not a research execution authority.

Historical launchers/bindings keep their bytes. A future launcher must bind this
module explicitly before using it with research payloads. There is no retry.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]


def process_rss(pid, *, proc_root=Path('/proc')):
    """Sum a snapshot of process-tree RSS, tolerating only vanished processes.

    Path.glob('[0-9]*/stat') can stat entries *before* yielding to its caller;
    ESRCH there escapes a try block inside the caller's loop. Enumerate names
    without per-entry stat, then do every racy read inside its own handler.
    Permission, I/O, directory-enumeration and malformed-stat errors still stop.
    """
    if type(pid) is not int or pid <= 0:
        raise ValueError('positive integer process ID required')
    with os.scandir(proc_root) as entries:
        names = [entry.name for entry in entries
                 if entry.name.isascii() and entry.name.isdecimal()]
    table = {}
    page_size = os.sysconf('SC_PAGE_SIZE')
    for name in names:
        try:
            text = (Path(proc_root) / name / 'stat').read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = text[text.rindex(')') + 2:].split()
        parent, rss_pages = int(fields[1]), int(fields[21])
        if parent < 0 or rss_pages < 0:
            raise ValueError('invalid process parent or RSS')
        table[int(name)] = (parent, rss_pages * page_size)
    chosen = {pid}
    while True:
        expanded = chosen | {p for p, (parent, _) in table.items() if parent in chosen}
        if expanded == chosen:
            break
        chosen = expanded
    return sum(table[p][1] for p in chosen if p in table)


def _terminate(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def launch(command, *, console, environment, seconds, rss_limit):
    """Launch once, retaining the original watchdog failure during cleanup."""
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds <= 0
            or type(rss_limit) is not int or rss_limit <= 0):
        raise ValueError('finite positive wall/RSS caps required')
    start = time.monotonic()
    peak = 0
    with Path(console).open('x') as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                peak = max(peak, process_rss(process.pid))
                if peak > rss_limit:
                    raise RuntimeError('process-tree RSS cap')
                if time.monotonic() - start > seconds:
                    raise RuntimeError('stage watchdog wall cap')
                time.sleep(.25)
            if process.returncode != 0:
                raise RuntimeError('stage failed; inspect ' + str(console))
        except BaseException as error:
            try:
                _terminate(process)
            except Exception as cleanup_error:
                # Re-raise the original exception; retain cleanup failure too.
                raise error from cleanup_error
            raise
    console = Path(console).resolve()
    return dict(command=command, pid=process.pid, exit_code=process.returncode,
                seconds=time.monotonic() - start, peak_process_tree_RSS_bytes=peak,
                console=dict(path=str(console), sha256=hashlib.sha256(console.read_bytes()).hexdigest()))
