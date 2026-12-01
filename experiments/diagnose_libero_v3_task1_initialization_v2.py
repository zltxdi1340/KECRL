"""Versioned correction of tuple/list metadata equality; numeric gates unchanged."""
from __future__ import annotations

from copy import deepcopy
import json

from experiments import diagnose_libero_v3_task1_initialization as base


def json_record(record):
    """Use the archived representation, retaining every field and exact SHA."""
    return json.loads(json.dumps(record,allow_nan=False))


def configure():
    original_config,original_binding=base.preflight()
    original_path=base.BINDING;original_config_path=base.CONFIG
    original_failure=base.OUT/'stopped.json'
    base.r.require(original_failure.exists(),'actual v1 stop provenance required')
    failure_pin=base.r.pin(original_failure);binding_pin=base.r.pin(original_path)
    original_metadata=base.metadata
    original_cache=base.FeatureCache
    base.LOG=base.ROOT/'logs/libero-v3-task1-initialization-diagnostic-20261123-v2'
    base.OUT=base.ROOT/'results/libero-v3-task1-initialization-diagnostic-20261123-v2'
    base.CONFIG=base.ROOT/'configs/libero-v3-task1-initialization-diagnostic_v2.json'
    base.BINDING=base.ROOT/'configs/libero-v3-task1-initialization-binding_v2.json'
    base.THIS='experiments/diagnose_libero_v3_task1_initialization_v2.py'
    base.TEST='tests/test_libero_v3_task1_initialization_v2.py'
    base.DOC='docs/libero-v3-task1-initialization-diagnostic-revision-2026-11-23.md'
    def metadata():
        cfg,_=original_metadata()
        base.r.require(base.r.pin(original_path)==binding_pin
            and base.r.pin(original_config_path)==original_binding['config']
            and base.r.pin(original_failure)==failure_pin,'v1 provenance changed')
        for item in original_binding['dependencies']+original_binding['validation']:
            base.r.require(base.r.pin(item['path'])==item,'v1 closure changed')
        cfg=deepcopy(cfg)
        cfg.update(kind='task1_initialization_read_only_diagnostic_v2',output=str(base.OUT),
            previous_binding=binding_pin,previous_stop=failure_pin,
            revision='canonical JSON tuple/list metadata; cache_hash and all array_hashes exact and unchanged',
            prior_cache_encoder_calls=106,prior_policy_forwards=0,prior_optimizer_updates=0,prior_native_steps=0)
        dependencies={x['path']:x for x in original_binding['dependencies']}
        dependencies[str(original_path)]=binding_pin
        return cfg,{'code_dependencies':[dependencies[k] for k in sorted(dependencies)]}
    class CanonicalCache(original_cache):
        def build(self,*args,**kwargs):
            arrays,record=super().build(*args,**kwargs)
            canonical=json_record(record)
            cfg=json.loads(base.CONFIG.read_text());expected=cfg['expected_cache']
            base.r.durable_json(base.OUT/'cache-comparison.json',dict(
                rebuilt=canonical,expected=expected,cache_hash_exact=canonical['cache_hash']==expected['cache_hash'],
                array_hashes_exact=canonical['array_hashes']==expected['array_hashes'],
                all_fields_exact=canonical==expected,
                raw_demonstration_indices_type=type(record['access']['demonstration_indices']).__name__,
                archived_demonstration_indices_type=type(expected['access']['demonstration_indices']).__name__))
            return arrays,canonical
    base.metadata=metadata
    base.FeatureCache=CanonicalCache


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','run','audit']:group.add_argument('--'+mode,action='store_true')
    args=parser.parse_args();configure()
    if args.prepare:base.prepare()
    elif args.run:base.run()
    else:base.audit()
