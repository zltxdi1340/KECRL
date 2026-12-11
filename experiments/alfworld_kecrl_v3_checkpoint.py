"""Durable slot-boundary checkpoints; an interrupted slot never silently replays."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.environments.alfworld_kecrl_adapter_v3 import encoded


def durable_write(path, data, *, exclusive=False):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    try:
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    _sync(path.parent)


def _sync(directory):
    descriptor = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class SlotCheckpoint:
    def __init__(self, directory, binding):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "checkpoint.json"
        self.pending = self.directory / "inflight.json"
        self.binding = binding

    def restore(self):
        if self.pending.exists():
            raise PermissionError("unreconciled native interactions; no automatic retry")
        if not self.path.exists():
            return None
        envelope = json.loads(self.path.read_bytes())
        payload = envelope["state"]
        if envelope["binding"] != self.binding or envelope["digest"] != sha256(encoded(payload)).hexdigest():
            raise PermissionError("checkpoint binding or integrity mismatch")
        return payload

    def start(self, slot, reservation):
        durable_write(self.pending, encoded(dict(slot=slot, reserved_steps=reservation, binding=self.binding)), exclusive=True)

    def seal(self, state):
        marker = json.loads(self.pending.read_bytes())
        if marker["binding"] != self.binding or state["slots"] != marker["slot"] + 1:
            raise PermissionError("slot checkpoint does not match its reservation")
        durable_write(self.path, encoded(dict(binding=self.binding, digest=sha256(encoded(state)).hexdigest(), state=state)))
        self.pending.unlink()
        _sync(self.directory)
