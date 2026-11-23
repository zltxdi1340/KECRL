"""Bound source preparation and zero-update probes; research access contract.

These guards are not an operating-system sandbox. Historical science is read
unchanged; this module grants access only through a new stage binding.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time
import zipfile
import numpy as np
from experiments import libero_task7_action_component_audit_protocol as science
from experiments.libero_formal_execution import Ledger

ROOT,require,pin,write_new=science.ROOT,science.require,science.pin,science.write_new
CODE=['experiments/libero_action_component_audit_execution.py','experiments/run_libero_action_component_audit.py',
      'experiments/audit_libero_action_component_audit.py','experiments/execute_libero_action_component_audit.py']
CONTRACT=ROOT/'configs/libero-task7-action-component-execution-contract_v1.json'
SCOPES=('global','late_half');GROUPS=('translation','rotation','gripper');BLOCKS=('readout','fusion')


def stage_path(stage,kind):
    require(stage in ('preparation','probe'),'unknown audit stage')
    return ROOT/f'configs/libero-task7-action-component-{stage}-{kind}_v1.json'


def prep_caps(c):
    return {**c['input_preparation']['proposed_caps'],'public_tensor_hash_checks':2,
        'feature_cache_hash_checks':1,'packet_member_hashes':9,'packet_file_hashes':1}


def contract(c):
    return dict(kind='source_component_audit_execution_contract',version=1,science=pin(science.CONFIG),
        preparation_authorized_by_current_user=True,preparation_caps=prep_caps(c),primary_caps=c['primary_caps'],
        preparation_audit_caps=dict(packet_hashes=1,packet_loads=1,feature_hash_checks=1,member_hashes=9,source_reads=0,checkpoint_reads=0),
        primary_independent_audit_caps=c['independent_audit_caps'],synthetic_analytic_gradient_check=True,
        independent_real_forward_or_backward=False,research_init0=False,automatic_retry=False,
        supplemental_requested_rule=dict(status='prospective_descriptive_extension_not_replacing_frozen_primary',
            scopes=['global','late_half'],minimum_seeds=2,combine='any_of_shrinkage_or_direction_or_low_gradient_share_or_conflict',
            same_source_coverage_and_gradient_thresholds_as_primary=True,one_shared_block_suffices_for_descriptive_gradient_flag=True,
            supports_design_only=True,causal_exclusion=False,training_authorized=False),
        runtime=c['training_runtime_environment'],resident_bytes_max=4*1024**3,stage_wall_seconds_max=1800,
        diagnostic_aggregate_limits=dict(uncompressed_bytes=192*1024**2,file_bytes=256*1024**2,JSON_bytes=8*1024**2),
        forbidden=['optimizer_creation','parameter_updates','clipping','environment','initial_states','sealed_roles','init0_probe'])


def preflight(binding,stage):
    c,f=science.validate_freeze();b=json.loads(Path(binding).read_text())
    require(b['status']=='bound_before_action_component_payload' and b['stage']==stage
        and b['science']==pin(science.CONFIG) and b['scientific_freeze']==pin(science.FREEZE), 'new audit stage binding required')
    require(pin(CONTRACT)==b['contract'] and json.loads(CONTRACT.read_text())==contract(c),'execution contract changed')
    for item in b['code_dependencies']+b['validation']:
        require(Path(item['path']).suffix.lower() not in ('.pt','.pth','.h5','.hdf5','.npz','.npy','.pruned_init','.safetensors'),
            'payload not allowed in metadata closure')
        require(pin(item['path'])==item,'execution dependency changed: '+item['path'])
    closure={r['path']:r['sha256'] for r in b['code_dependencies']}
    require(len(closure)==len(b['code_dependencies']) and {r['path']:r['sha256'] for r in f['dependencies']}.items()<=closure.items(),
        'execution closure incomplete or duplicate')
    for relative in CODE:
        path=ROOT/relative;require(closure.get(str(path))==pin(path)['sha256'],'unbound audit implementation')
    auth=b['authorization'];require(pin(auth['path'])==auth,'stage authorization changed')
    a=json.loads(Path(auth['path']).read_text())
    expected=dict(user_approved=True,stage=stage,science=pin(science.CONFIG),contract=pin(CONTRACT),
        source_role='meta_support',demonstrations=list(range(30)),task=7,optimizer_updates=0,native_steps=0,
        initial_states=False,sealed_roles=[],init0=False,caps=prep_caps(c) if stage=='preparation' else c['primary_caps'])
    require(a==expected,'stage authorization scope differs')
    if stage=='probe':
        item=b['preparation_completion'];require(pin(item['path'])==item,'preparation completion changed')
        proof=json.loads(Path(item['path']).read_text())
        require(proof['status']=='complete_audited_source_packet' and proof['science']==pin(science.CONFIG)
            and proof['packet']==b['packet'] and proof['packet']['path']==c['input_packet']['path'],'audited packet required')
        for key in ['preparation','audit']:require(pin(proof[key]['path'])==proof[key],'preparation proof changed')
        audit=json.loads(Path(proof['audit']['path']).read_text())
        require(audit['status']=='passed_independent_source_packet_audit' and audit['packet']==b['packet']
            and audit['feature_hash']==c['input_packet']['feature_hash_expected'],'packet independent receipt mismatch')
    return c,b


def runtime(c):
    require(os.path.ismount('/data') and os.access(ROOT/'results',os.W_OK),'persistent writable /data required')
    for k,v in c['training_runtime_environment'].items():require(os.environ.get(k)==v,'runtime environment differs: '+k)
    for k,v in c['versions'].items():require(importlib.metadata.version(k)==v,'runtime version differs: '+k)
    require(sys.version.split()[0]=='3.10.22','Python differs')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return dict(device='cpu',torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
        environment=c['training_runtime_environment'],pid=os.getpid(),versions=c['versions'])


class AuditLedger(Ledger):
    def __init__(self,caps,*,seconds=1800):
        super().__init__({k:v for k,v in caps.items() if not k.endswith('_max')},seconds=seconds)
    def check_time(self):
        super().check_time()
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*1024**3,'resident memory budget exceeded')
    def exact(self):
        self.check_time()
        require(all(v['attempted']==v['completed']==self.caps[k] for k,v in self.counts.items()),'stage operation envelope incomplete')


class PayloadGate:
    """Admit only the active hash/load/write; native HDF is additionally scoped."""
    def __init__(self):self.active=None;self.denials=[];self.events=[]
    @contextmanager
    def operation(self,path,kind):
        require(self.active is None,'nested payload admission')
        self.active=(str(Path(path).resolve()),kind);self.events.append(dict(path=self.active[0],operation=kind))
        try:yield
        finally:self.active=None
    @contextmanager
    def installed(self):
        enabled=True
        def audit(event,args):
            if not enabled or event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
            path=str(Path(os.fsdecode(args[0])).resolve());suffix=Path(path).suffix.lower()
            protected=suffix in ('.h5','.hdf5','.pt','.pth','.npz','.npy','.pruned_init','.safetensors') or '/init_files/' in path
            if not protected:return
            flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
            writing=bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if self.active is None or self.active[0]!=path or writing!=(self.active[1]=='write'):
                self.denials.append(dict(path=path,writing=writing));raise PermissionError('unadmitted research payload: '+path)
        sys.addaudithook(audit)
        try:yield self
        finally:enabled=False


@contextmanager
def zero_update_guard(*,allow_functional=False):
    import torch
    saved=[]
    def forbidden(*args,**kwargs):raise PermissionError('optimizer, .backward, clipping and grad-buffer writes forbidden')
    for obj,name in [(torch.optim.Optimizer,'__init__'),(torch.Tensor,'backward'),(torch.autograd,'backward'),
        (torch.nn.Module,'zero_grad'),(torch.nn.utils,'clip_grad_norm_'),(torch.nn.utils,'clip_grad_value_')]:
        saved.append((obj,name,getattr(obj,name)));setattr(obj,name,forbidden)
    if not allow_functional:
        saved.append((torch.autograd,'grad',torch.autograd.grad));torch.autograd.grad=forbidden
    try:yield
    finally:
        for obj,name,value in reversed(saved):setattr(obj,name,value)


def pure_ref(item):return {k:item[k] for k in ['path','sha256']}


def hash_admitted(gate,ledger,key,item):
    with gate.operation(item['path'],'hash'):
        require(ledger.call(key,pin,item['path'])==pure_ref(item),'input SHA changed: '+item['path'])


def load_admitted(gate,ledger,key,item,loader):
    with gate.operation(item['path'],'load'):return ledger.call(key,loader,item['path'])


def array_hash(value):
    array=np.ascontiguousarray(value);h=hashlib.sha256()
    h.update(str(array.dtype).encode());h.update(str(array.shape).encode());h.update(array.tobytes());return h.hexdigest()


def legacy_feature_hash(arrays):
    h=hashlib.sha256()
    for i in range(len(arrays['agent_features'])):
        row=hashlib.sha256()
        for name,key in [('agent','agent_features'),('hand','hand_features')]:
            row.update(name.encode());row.update(np.ascontiguousarray(arrays[key][i]).tobytes())
        h.update(row.hexdigest().encode())
    return h.hexdigest()


def read_npz(path,schema,*,bytes_max):
    require(Path(path).stat().st_size<=bytes_max+65536,'NPZ file envelope exceeded')
    with zipfile.ZipFile(path) as archive:
        files=archive.infolist();names=[i.filename for i in files]
        require(len(names)==len(set(names)) and set(names)=={k+'.npy' for k in schema}
            and sum(i.file_size for i in files)<=bytes_max+65536,'NPZ archive member or byte envelope differs')
    with np.load(path,allow_pickle=False) as archive:
        arrays={k:archive[k] for k in schema}
    require(sum(v.nbytes for v in arrays.values())<=bytes_max,'uncompressed array envelope exceeded')
    for key,spec in schema.items():
        v=arrays[key];require(list(v.shape)==spec['shape'] and v.dtype==np.dtype(spec['dtype'])
            and np.isfinite(v).all(),'NPZ member dtype/shape/value differs: '+key)
    return arrays


def check_packet(c,arrays,metadata):
    require(set(arrays)==set(c['input_packet']['members']),'packet member set differs')
    w=metadata['windows'];valid=np.arange(10)[None,:]<np.array([r['valid_length'] for r in w])[:,None]
    for name,expected in [('demo_index',[r['demo'] for r in w]),('start_index',[r['start'] for r in w]),
        ('demo_action_length',[r['demo_action_length'] for r in w])]:require(np.array_equal(arrays[name],expected),'packet source IDs differ')
    require(np.array_equal(arrays['valid_mask'],valid),'packet padding mask differs')
    for name in ['joint_states','gripper_states','actions']:
        require(not np.any(arrays[name][~valid]),'source padding must be zero')
    require(np.abs(arrays['actions']).max()<=1.,'source action range differs')
    late=valid & (2*(arrays['start_index'][:,None]+np.arange(10))>=arrays['demo_action_length'][:,None])
    require(int(valid.sum())==4188 and int(late.sum())==2103,'source row scopes differ')
    return valid,late


def diagnostic_schema(c):
    return dict(prediction=dict(shape=[4188,7],dtype='float32'),target=dict(shape=[4188,7],dtype='float32'),
        late_mask=dict(shape=[4188],dtype='bool'),row_ids=dict(shape=[4188,3],dtype='int64'),
        readout_gradient=dict(shape=[2,3,c['shared_coordinates']['readout']],dtype='float64'),
        fusion_gradient=dict(shape=[2,3,c['shared_coordinates']['fusion']],dtype='float64'),
        batch_gram=dict(shape=[2,2,54,3,3],dtype='float64'))


def requested_signal(scopes):
    """Prospectively registered broad signal; original narrow gate is separate."""
    rows={}
    for seed,values in scopes.items():
        hits=[]
        for scope,signal in values.items():
            t=signal['translation'];s=signal['signal']
            target_ok=t['eligible_rows']>=100 and t['eligible_fraction']>=.1
            magnitude=target_ok and s['shrinkage_signal']
            direction=target_ok and s['direction_signal']
            gradient=any(v['gradient_signal'] for v in s['blocks'].values())
            if magnitude or direction or gradient:hits.append(dict(scope=scope,shrinkage=magnitude,direction=direction,gradient=gradient))
        rows[seed]=hits
    n=sum(bool(v) for v in rows.values())
    return dict(triggered=n>=2,signal_seeds=n,per_seed=rows,descriptive_only=True,causal_exclusion=False,v7_training_authorized=False)
