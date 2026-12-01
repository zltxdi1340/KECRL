"""Invented /proc metadata and small child processes; no research payloads."""
from __future__ import annotations

import errno
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from experiments import libero_process_watchdog_v2 as w


def stat_text(pid, parent, pages):
    # Linux stat fields 3..24, including comm with spaces and parentheses.
    fields = ['S', str(parent)] + ['0'] * 19 + [str(pages)]
    return f'{pid} (worker (test)) ' + ' '.join(fields)


def make_proc(root, pid, parent, pages):
    folder = root / str(pid)
    folder.mkdir()
    (folder / 'stat').write_text(stat_text(pid, parent, pages))


def test_tree_sum_includes_grandchildren_and_excludes_unrelated(tmp_path):
    for record in [(10, 1, 3), (11, 10, 4), (12, 11, 5), (90, 1, 100)]:
        make_proc(tmp_path, *record)
    (tmp_path / 'self').mkdir()
    assert w.process_rss(10, proc_root=tmp_path) == 12 * os.sysconf('SC_PAGE_SIZE')


@pytest.mark.parametrize('failure', [FileNotFoundError(errno.ENOENT, 'gone'),
                                   ProcessLookupError(errno.ESRCH, 'gone')])
def test_process_vanishing_during_stat_read_does_not_abort_tree(tmp_path, monkeypatch, failure):
    make_proc(tmp_path, 10, 1, 3)
    make_proc(tmp_path, 11, 10, 4)
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path == tmp_path / '11/stat':
            raise failure
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', read)
    assert w.process_rss(10, proc_root=tmp_path) == 3 * os.sysconf('SC_PAGE_SIZE')


def test_entry_enumeration_never_stats_before_the_guard(tmp_path, monkeypatch):
    make_proc(tmp_path, 10, 1, 3)

    class Entry:
        name = '10'

        def is_dir(self):
            raise ProcessLookupError('must never stat while enumerating')

    class Scan:
        def __enter__(self):
            return iter([Entry()])

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(w.os, 'scandir', lambda root: Scan())
    assert w.process_rss(10, proc_root=tmp_path) == 3 * os.sysconf('SC_PAGE_SIZE')


@pytest.mark.parametrize('error', [PermissionError(errno.EACCES, 'denied'),
                                 OSError(errno.EIO, 'I/O failure')])
def test_non_disappearance_read_error_remains_fail_closed(tmp_path, monkeypatch, error):
    make_proc(tmp_path, 10, 1, 3)

    def read(*args, **kwargs):
        raise error

    monkeypatch.setattr(Path, 'read_text', read)
    with pytest.raises(type(error)):
        w.process_rss(10, proc_root=tmp_path)


def test_proc_directory_error_is_not_treated_as_zero_rss(tmp_path):
    with pytest.raises(FileNotFoundError):
        w.process_rss(10, proc_root=tmp_path / 'absent')


@pytest.mark.parametrize('bad', ['truncated', '10 (worker) S', stat_text(10, 1, -1)])
def test_bad_stat_cannot_silently_undercount_rss(tmp_path, bad):
    make_proc(tmp_path, 10, 1, 3)
    (tmp_path / '10/stat').write_text(bad)
    with pytest.raises((ValueError, IndexError)):
        w.process_rss(10, proc_root=tmp_path)


@pytest.mark.parametrize('pid', [True, 0, -1, 1.5, '10'])
def test_bad_pid_is_rejected(pid):
    with pytest.raises(ValueError):
        w.process_rss(pid)


class Child:
    pid = 123456
    returncode = None

    def __init__(self):
        self.polls = 0
        self.waits = 0

    def poll(self):
        self.polls += 1
        return self.returncode

    def wait(self, timeout=None):
        self.waits += 1
        self.returncode = -signal.SIGTERM
        return self.returncode


@pytest.mark.parametrize('kind', ['rss', 'wall', 'read', 'cleanup_race', 'cleanup_error'])
def test_watchdog_stops_once_and_retains_the_real_reason(tmp_path, monkeypatch, kind):
    child = Child()
    launches, signals = [], []

    def popen(*args, **kwargs):
        launches.append((args, kwargs))
        return child

    monkeypatch.setattr(w.subprocess, 'Popen', popen)
    moments = iter([0, 2])
    monkeypatch.setattr(w.time, 'monotonic', lambda: next(moments))

    def rss(pid):
        if kind == 'read':
            raise PermissionError('metadata denied')
        return 101 if kind != 'wall' else 100

    def kill(pid, sig):
        signals.append((pid, sig))
        if kind == 'cleanup_race':
            raise ProcessLookupError('already gone')
        if kind == 'cleanup_error':
            raise PermissionError('cleanup denied')

    monkeypatch.setattr(w, 'process_rss', rss)
    monkeypatch.setattr(w.os, 'killpg', kill)
    error = PermissionError if kind == 'read' else RuntimeError
    message = 'metadata denied' if kind == 'read' else ('wall cap' if kind == 'wall' else 'RSS cap')
    with pytest.raises(error, match=message) as stopped:
        w.launch(['invented-worker'], console=tmp_path / 'worker.log',
                 environment={}, seconds=1, rss_limit=100)
    assert len(launches) == 1
    assert signals == [(child.pid, signal.SIGTERM)]
    if kind == 'cleanup_error':
        assert isinstance(stopped.value.__cause__, PermissionError)
    else:
        assert child.waits == 1


def test_failed_child_is_not_retried(tmp_path, monkeypatch):
    child = Child()
    child.returncode = 7
    launches = []
    monkeypatch.setattr(w.subprocess, 'Popen', lambda *a, **k: launches.append(1) or child)
    with pytest.raises(RuntimeError, match='stage failed'):
        w.launch(['invented-worker'], console=tmp_path / 'worker.log',
                 environment={}, seconds=1, rss_limit=100)
    assert launches == [1]


def test_existing_console_refuses_launch_before_any_child(tmp_path, monkeypatch):
    console = tmp_path / 'existing.log'
    console.write_text('keep me')
    monkeypatch.setattr(w.subprocess, 'Popen', lambda *a, **k: pytest.fail('must not launch'))
    with pytest.raises(FileExistsError):
        w.launch(['invented-worker'], console=console, environment={}, seconds=1, rss_limit=100)
    assert console.read_text() == 'keep me'


def test_real_small_child_is_supervised_without_training_or_environment(tmp_path):
    result = w.launch([sys.executable, '-c', 'import time; time.sleep(.1); print("synthetic only")'],
                      console=tmp_path / 'child.log', environment=dict(os.environ),
                      seconds=5, rss_limit=128 * 1024**2)
    assert result['exit_code'] == 0
    assert Path(result['console']['path']).read_text().strip() == 'synthetic only'
    assert 0 <= result['peak_process_tree_RSS_bytes'] <= 128 * 1024**2
    assert len(result['console']['sha256']) == 64
