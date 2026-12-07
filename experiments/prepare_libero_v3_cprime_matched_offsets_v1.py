"""One-time byte-offset preparation for the newly authorized task5/task8 banks."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import pickletools
import struct
import xml.etree.ElementTree as ET

from experiments import execute_libero_v3_cprime_matched as execution
from experiments import libero_v3_cprime_matched_protocol as p
from src.environments.libero_initial_state_reader import _latin1_characters

TASKS = (5, 8)
ROW_BYTES = 92 * 8
SELECTED = tuple(range(20, 40))
BINDING = p.ROOT / 'configs/libero-v3-cprime-matched-offset-scan-binding_v1.json'
FOLDER = p.LOG / 'offset-preparation-v1'
OFFSETS = FOLDER / 'task5-task8-offsets.json'
TESTS = p.LOG / 'offset-scan-tests.xml'
TEST_FILE = p.ROOT / 'tests/test_libero_v3_cprime_matched_offsets.py'
TRAIN_BINDING_SHA = '90c6e9375cd07809aaca75a8339d4bda7df3badd8d393d41440eb8b37cc163ac'


def payload_header(handle, bank_size):
    """Read the first local ZIP and pickle headers without a ZIP tail scan."""
    local = handle.read(30)
    p.require(len(local) == 30 and local[:4] == b'PK\x03\x04', 'first local ZIP header')
    flags, method = struct.unpack_from('<HH', local, 6)
    p.require(method == 0 and not flags & 1, 'stored and unencrypted data')
    name_size, extra_size = struct.unpack_from('<HH', local, 26)
    p.require(name_size == len(b'archive/data.pkl') and extra_size <= 512
              and handle.read(name_size) == b'archive/data.pkl', 'fixed first pickle member')
    handle.seek(extra_size, os.SEEK_CUR)
    prefix = handle.read(193)
    p.require(len(prefix) == 193 and prefix[188] == 88, 'legacy encoded data header')
    ops = list(pickletools.genops(prefix[:188] + b'.'))
    shapes = [(ops[i-2][1], ops[i-1][1]) for i,(op,_,_) in enumerate(ops) if i >= 2 and op.name == 'TUPLE2']
    p.require((50,92) in shapes and any(arg == 'f8' for _,arg,_ in ops)
              and any(arg == '<' for _,arg,_ in ops), 'legacy 50x92 little-endian f64')
    count = struct.unpack_from('<I', prefix, 189)[0]
    start = handle.tell()
    p.require(50*ROW_BYTES <= count <= 100*ROW_BYTES and start+count <= bank_size, 'encoded payload bound')
    return start, count


def scan_bank(bank):
    path = Path(bank['path'])
    p.require(path.is_file() and path.resolve() == path and path.stat().st_size == bank['size_bytes'],
              'bound file and byte length')
    with path.open('rb', buffering=0) as handle:
        payload_offset, encoded_size = payload_header(handle,bank['size_bytes'])
        discarded, skipped = _latin1_characters(handle,20*ROW_BYTES,capture=False)
        p.require(discarded is None and handle.tell() == payload_offset+skipped, 'no retained qualification bytes')
        selected_offset = handle.tell()
        selected, length = _latin1_characters(handle,20*ROW_BYTES,capture=True)
        stop = handle.tell()
    p.require(stop == selected_offset+length and len(selected) == 20*ROW_BYTES
              and 10*ROW_BYTES <= payload_offset+encoded_size-stop <= 20*ROW_BYTES, 'exact rows20–39 encoding')
    hashes = {str(row):hashlib.sha256(selected[i*ROW_BYTES:(i+1)*ROW_BYTES]).hexdigest()
              for i,row in enumerate(SELECTED)}
    return dict(selected_offset=selected_offset, selected_utf8_bytes=length,
        bank_sha256_declared=bank['sha256'], selected_row_sha256=hashes, source_path=str(path),
        payload_offset=payload_offset, selected_end_offset=stop,
        qualification_encoding_bytes_scanned=skipped, qualification_rows_numerically_decoded=0,
        qualification_rows_hashed=0, qualification_observations_generated=0, qualification_bytes_retained=0,
        reserved_rows_read=0, numeric_rows_decoded=0, container_sha_computed=False)


def definition():
    cfg,_ = execution.validate('train')
    train = p.pin(p.BINDINGS['train'])
    p.require(train['sha256'] == TRAIN_BINDING_SHA, 'original training binding')
    banks = p.inputs(cfg,'eval')
    tests = ET.parse(TESTS).getroot()
    suites = [tests] if tests.tag == 'testsuite' else list(tests)
    p.require(sum(int(x.get('tests',0)) for x in suites) >= 2
              and all(not int(x.get(k,0)) for x in suites for k in ('errors','failures','skipped')),
              'offset reader tests')
    return dict(status='one_time_user_authorized_structural_scan',
        training_binding=train, banks={str(t):banks[str(t)] for t in TASKS},
        eligible_rows=list(SELECTED), qualification_operation='count UTF-8 encoding only; discard each character',
        qualification_numeric_decode=0, qualification_hash=0, qualification_observation=0,
        reserved_read=0, whole_container_hash=0, hdf5_reads=0,
        native_steps=0, output=str(OFFSETS), no_automatic_retry=True,
        dependencies=[p.pin(x) for x in (Path(__file__),TEST_FILE,TESTS,
                        p.ROOT/'src/environments/libero_initial_state_reader.py')])


def prepare():
    p.require(not FOLDER.exists(),'exclusive preparation')
    execution.run.base.durable_json(BINDING,definition())


def execute():
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU metadata preparation only')
    bound = definition()
    p.require(execution.read(BINDING) == bound,'unchanged preparation binding')
    FOLDER.mkdir(exist_ok=False)
    execution.run.base.fsync_directory(FOLDER.parent)
    binding = p.pin(BINDING)
    execution.run.base.durable_json(FOLDER/'started.json',dict(binding=binding,pid=os.getpid(),no_automatic_retry=True))
    records = {}
    for task,bank in bound['banks'].items():
        records[task] = scan_bank(bank)
        execution.run.base.durable_json(FOLDER/f'task{task}.json',records[task])
    execution.run.base.durable_json(OFFSETS,dict(status='trusted_preexisting_initial_row_offsets',
        preparation_binding=binding, tasks=records, numeric_initial_rows_decoded=0, hdf5_reads=0, native_steps=0,
        whole_container_sha_calls=0, archived_file_writes=0))
    print(p.pin(OFFSETS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','execute'))
    {'prepare':prepare,'execute':execute}[parser.parse_args().action]()
