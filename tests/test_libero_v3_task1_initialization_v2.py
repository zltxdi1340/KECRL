"""Serialization regression and exact numerical gates, invented records only."""
from copy import deepcopy
import json
import pytest

from experiments.diagnose_libero_v3_task1_initialization_v2 import json_record
from src.environments.libero_dataset import LiberoDemonstrationAccess


def record():
    access=LiberoDemonstrationAccess(1,'invented','source_spi','meta_support',tuple(range(30)),
        'post_method_freeze',False)
    return dict(access=access.to_dict(),cache_hash='1'*64,array_hashes={'actions':'2'*64},
        windows=[dict(demonstration_index=0,start=1,valid_length=3)])


def test_native_tuple_json_list_is_not_a_numerical_difference():
    raw=record();archived=json.loads(json.dumps(raw))
    assert isinstance(raw['access']['demonstration_indices'],tuple)
    assert isinstance(archived['access']['demonstration_indices'],list)
    assert raw!=archived and json_record(raw)==archived


@pytest.mark.parametrize('field',['cache_hash','array_hashes','windows','access'])
def test_normalization_never_hides_changed_hash_or_scope(field):
    raw=record();changed=deepcopy(raw)
    if field=='cache_hash':changed[field]='3'*64
    elif field=='array_hashes':changed[field]['actions']='4'*64
    elif field=='windows':changed[field][0]['start']=0
    else:changed[field]['demonstration_indices']=(30,)
    assert json_record(raw)!=json_record(changed)


def test_no_field_is_discarded_by_normalization():
    raw=record();raw['extra_provenance']='invented'
    assert json_record(raw)['extra_provenance']=='invented'


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_record_rejected(value):
    with pytest.raises(ValueError):json_record({'invalid':value})
