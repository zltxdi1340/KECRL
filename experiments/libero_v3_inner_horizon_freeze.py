"""Explicit LIBERO dependency allowlists; no repository scan or payload access.

The preparation definition is finalized prospectively. Historical preparation
receipts remain byte-identical records of the earlier, unbound definition.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from experiments import libero_v3_inner_horizon_protocol as protocol
from experiments.libero_v3_source_abc_eval_recovery import durable_json

ROOT, CONFIG, require = protocol.ROOT, protocol.CONFIG, protocol.require
SEEDS, SOURCES, PROBES, ARMS = protocol.SEEDS, protocol.SOURCES, protocol.PROBES, protocol.ARMS
FREEZE = ROOT / 'configs/libero-v3-inner-horizon-scientific-freeze_v1.json'
WHITELIST = ROOT / 'configs/libero-v3-inner-horizon-file-whitelist_v1.json'
EXEC_WHITELIST = ROOT / 'configs/libero-v3-inner-horizon-train-file-whitelist_v1.json'
DOC = 'docs/libero-v3-inner-horizon-execution-contract-2026-12-02.md'
PREPARATION_SHA = 'a8f084eb876778310c3b5f97af05d0dddbfcf4d21779c10c0e64e174f6e24aae'
PREPARATION_COPY = ROOT / 'configs/libero-v3-inner-horizon-preparation-definition_v1.json'
HDF5_FIELDS = ('obs/agentview_rgb', 'obs/eye_in_hand_rgb', 'obs/joint_states',
               'obs/gripper_states', 'actions')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def make_science():
    cfg = deepcopy(protocol.make_science())
    cfg.update(status='scientific_frozen_execution_not_bound', scientific_frozen=True)
    cfg['runtime'].update(training_and_cache_wall_seconds_max=9000,
        timing_status='blank_GPU0_timing_and_historical_outer200_informed_safe_wall_cap')
    cfg['cache_budget'] = dict(windows_per_role_max=1024, cache_roles=18,
        dataset_items_max=18*1024, hdf5_slices_max=18*1024*5,
        frozen_encoder_calls_max=18*2*128, frozen_encoder_image_rows_max=18*1024*20)
    cfg['dependency_policy'] = dict(kind='explicit_relative_file_allowlist_v1',
        whitelist=str(WHITELIST), new_unlisted_files_affect_freeze=False,
        existing_listed_file_change='reject; never refresh an existing freeze',
        preparation_definition_sha256=PREPARATION_SHA,
        research_payloads_in_dependency_closure=False)
    return cfg


def admitted_path(name, *, root=ROOT):
    require(type(name) is str and bool(name), 'explicit relative dependency required')
    relative = Path(name)
    require(not relative.is_absolute() and '..' not in relative.parts,
            'relative dependency cannot escape repository')
    require((relative.parts[0] in {'src','experiments','tests','configs','docs','scripts'}
             or name in {'PROJECT_BIBLE.md','pyproject.toml','AGENTS.md'})
            and relative.suffix in {'.py','.json','.md','.toml','.sh','.txt'},
            'only explicit code/definition files; no research outputs or payloads')
    require(not any(part in {'evidence','archive','results','checkpoints','datasets','third_party',
                            'cache','tmp','logs','__pycache__'} for part in relative.parts),
            'historical evidence/payload directories are not code dependencies')
    path = root / relative
    require(path.resolve().is_relative_to(root.resolve()), 'dependency symlink escapes repository')
    require(path.is_file(), 'missing listed dependency: '+name)
    return path


def read_whitelist(path, *, phase, root=ROOT):
    value = json.loads(Path(path).read_text())
    require(set(value) == {'version','phase','files'} and value['version'] == 1
            and value['phase'] == phase and type(value['files']) is list
            and value['files'] == sorted(set(value['files'])) and bool(value['files']),
            'exact sorted distinct file allowlist required')
    return [admitted_path(name, root=root) for name in value['files']]


def local_imports(path, *, root=ROOT):
    """Resolve explicit local imports from AST, never enumerate directories.

    Dynamic source imports are not admitted by this protocol. Standard-library
    and installed-package implementations are controlled by runtime versions.
    """
    result = set()
    def module(name):
        parts = name.split('.')
        if parts[0] not in {'src','experiments'}:return
        for index in range(1,len(parts)+1):
            package = root.joinpath(*parts[:index], '__init__.py')
            if package.is_file():result.add(package)
        candidates = [root.joinpath(*parts).with_suffix('.py'),
                      root.joinpath(*parts,'__init__.py')]
        result.update(candidate for candidate in candidates if candidate.is_file())
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node,ast.Import):
            for alias in node.names:module(alias.name)
        elif isinstance(node,ast.ImportFrom):
            if node.level:
                package = '.'.join(path.relative_to(root).parts[:-node.level])
                prefix = '.'.join(x for x in [package,node.module] if x)
            else:prefix = node.module or ''
            module(prefix)
            for alias in node.names:
                if alias.name != '*':module(prefix+'.'+alias.name)
    return result


def validate_import_closure(paths, *, root=ROOT):
    admitted = {p.resolve() for p in paths}
    for path in paths:
        if path.suffix == '.py':
            missing = {p.resolve() for p in local_imports(path,root=root)}-admitted
            require(not missing, 'unlisted local import: '+str(sorted(map(str,missing))))


def dependency_pins(whitelist, *, phase, root=ROOT):
    paths = read_whitelist(whitelist,phase=phase,root=root)
    validate_import_closure(paths,root=root)
    return [pin(path) for path in paths]


def freeze_science():
    if FREEZE.exists():
        validate_freeze()
        return FREEZE
    cfg = make_science()
    old = CONFIG.read_bytes()
    require(hashlib.sha256(old).hexdigest() == PREPARATION_SHA or json.loads(old) == cfg,
            'only the recorded unbound preparation definition may be finalized')
    # This explicitly authorized finalization precedes any scientific binding.
    # Older preparation evidence keeps its original SHA, never gets patched.
    if json.loads(old) != cfg:
        require(os.path.ismount('/data') and os.access(CONFIG.parent,os.W_OK),'persistent writable config storage')
        if PREPARATION_COPY.exists():
            require(PREPARATION_COPY.read_bytes()==old,'preparation copy changed')
        else:
            with PREPARATION_COPY.open('xb') as handle:
                handle.write(old);handle.flush();os.fsync(handle.fileno())
        # Dedicated, narrow finalization of the known unbound definition. The
        # historical durable_json guard remains progress-only and unchanged.
        temporary=CONFIG.with_name(CONFIG.name+'.finalizing')
        with temporary.open('x') as handle:
            json.dump(cfg,handle,indent=2,allow_nan=False);handle.write('\n')
            handle.flush();os.fsync(handle.fileno())
        require(hashlib.sha256(CONFIG.read_bytes()).hexdigest()==PREPARATION_SHA,
                'preparation changed during finalization')
        os.replace(temporary,CONFIG)
        from experiments.libero_v3_source_abc_eval_recovery import fsync_directory
        fsync_directory(CONFIG.parent)
    dependencies = dependency_pins(WHITELIST,phase='science')
    require(str(CONFIG) in {x['path'] for x in dependencies}, 'science definition unlisted')
    durable_json(FREEZE,dict(status='scientific_frozen_before_research_payload',
        science=pin(CONFIG),whitelist=pin(WHITELIST),dependencies=dependencies,
        dependency_selection='exact allowlist; no directory or git inventory scan',
        original_preparation_definition_sha256=PREPARATION_SHA,
        original_preparation_copy=pin(PREPARATION_COPY),
        research_payload_reads=0,research_payload_SHA=0,real_updates=0,native_steps=0,
        execution_authorized=False))
    validate_freeze()
    return FREEZE


def validate_freeze():
    cfg = json.loads(CONFIG.read_text())
    require(canonical(cfg) == canonical(make_science()), 'frozen scientific method changed')
    value = json.loads(FREEZE.read_text())
    require(value['status'] == 'scientific_frozen_before_research_payload'
            and value['science'] == pin(CONFIG) and value['whitelist'] == pin(WHITELIST)
            and value['dependencies'] == dependency_pins(WHITELIST,phase='science')
            and value['execution_authorized'] is False
            and all(type(value[k]) is int and value[k] == 0 for k in
                ['research_payload_reads','research_payload_SHA','real_updates','native_steps']),
            'scientific allowlist/provenance changed')
    return cfg,value
