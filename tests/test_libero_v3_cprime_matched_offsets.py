"""Check the one-time structural scan against a synthetic ZIP member."""
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import prepare_libero_v3_cprime_matched_offsets_v1 as scan
from src.environments.libero_initial_state_reader import _header


def test_offset_reads_and_hasher_are_limited_to_selected_rows(tmp_path, monkeypatch):
    values = (np.arange(50*92, dtype='<f8')+.1).reshape(50,92)
    bank = tmp_path/'bank.pruned_init'
    with bank.open('wb') as handle:
        torch.save(values,handle,pickle_protocol=2)
    _, payload, _ = _header(bank)
    encode = lambda array: array.tobytes().decode('latin-1').encode('utf-8')
    start = payload+len(encode(values[:20]))
    stop = start+len(encode(values[20:40]))
    true_open = Path.open
    true_hash = scan.hashlib.sha256
    hashed = []
    reads = []

    class Reader:
        def __enter__(self):
            self.handle = true_open(bank,'rb',buffering=0)
            return self
        def __exit__(self,*args):
            self.handle.close()
        def read(self,n):
            begin = self.handle.tell()
            assert begin+n <= stop
            data = self.handle.read(n)
            reads.append((begin,len(data)))
            return data
        def seek(self,*args):
            return self.handle.seek(*args)
        def tell(self):
            return self.handle.tell()

    def checked_open(path,*args,**kwargs):
        assert path == bank and args == ('rb',) and kwargs == {'buffering':0}
        return Reader()

    def checked_hash(data):
        assert data == values[20+len(hashed)].tobytes()
        hashed.append(len(data))
        return true_hash(data)

    with monkeypatch.context() as ctx:
        ctx.setattr(Path,'open',checked_open)
        ctx.setattr(scan.hashlib,'sha256',checked_hash)
        record = scan.scan_bank(dict(path=str(bank),size_bytes=bank.stat().st_size,sha256='declared only'))
    assert record['selected_offset'] == start and record['selected_end_offset'] == stop
    assert len(hashed) == 20 and sum(n for i,n in reads if payload <= i < start) == start-payload
    assert record['qualification_rows_numerically_decoded'] == record['qualification_rows_hashed'] == 0
    assert record['qualification_observations_generated'] == record['qualification_bytes_retained'] == 0
    assert record['reserved_rows_read'] == 0 and record['container_sha_computed'] is False


def test_nonlegacy_header_rejected(tmp_path):
    bank = tmp_path/'malformed.pruned_init'
    bank.write_bytes(b'x'*240)
    with pytest.raises(ValueError,match='first local ZIP header'):
        scan.scan_bank(dict(path=str(bank),size_bytes=240,sha256='declared only'))
