"""Stage admission, online encoder/shift accounting and strict raw evaluation."""
from __future__ import annotations
import json
from pathlib import Path
from experiments import libero_task7_random_shift_protocol_v7 as science
from experiments import libero_window_focus_execution_v6 as ancestry
from experiments.libero_formal_execution import Ledger

ROOT,require,pin,write_new=science.ROOT,science.require,science.pin,science.write_new
ARMS,SEEDS=science.ARMS,science.SEEDS
previous=ancestry.previous
SHAPES=previous.SHAPES
HDF5_FIELDS=science.parent.HDF5_FIELDS
TRAIN_CAPS=science.train_caps()
problems,decision=science.problems,science.decision
CODE=['experiments/libero_random_shift_execution_v7.py','experiments/run_libero_random_shift_v7.py',
      'experiments/audit_libero_random_shift_v7.py','experiments/execute_libero_random_shift_v7.py']

def caps(cfg,stage):return cfg[stage+'_caps']

def preflight(config,binding,stage):
    cfg,frozen=science.validate_freeze(config,science.FREEZE)
    b=json.loads(Path(binding).read_text())
    require(stage in ['train','handoff','full'] and b.get('stage')==stage
        and b.get('status')=='bound_before_random_shift_v7_payload' and b.get('science')==pin(config)
        and b.get('scientific_freeze')==pin(science.FREEZE),'new v7 stage execution binding required')
    for item in b['code_dependencies']+b['validation']:
        require(pin(item['path'])==item,'v7 execution dependency changed: '+item['path'])
    closure={r['path']:r['sha256'] for r in b['code_dependencies']}
    require({r['path']:r['sha256'] for r in frozen['dependencies']}.items()<=closure.items(),'v7 frozen closure missing')
    for relative in CODE:
        path=ROOT/relative;require(closure.get(str(path))==pin(path)['sha256'],'v7 execution code unbound')
    item=b['authorization'];require(pin(item['path'])==item,'v7 authorization changed')
    g=json.loads(Path(item['path']).read_text());expected=TRAIN_CAPS if stage=='train' else caps(cfg,stage)
    require(g['user_approved'] is True and g['science']==pin(config) and g['stage']==stage and g['tasks']==[7]
        and g['caps']==expected and g['sealed_roles_allowed']==[] and g['previous_episode_permission_reused'] is False
        and g['hdf5_fields']==HDF5_FIELDS and g['observation_fields']==list(SHAPES)
        and g['hdf5_allowed']==(stage=='train') and g['initial_indices']==([] if stage=='train' else list(range(19 if stage=='handoff' else 20))),
        'v7 stage authorization scope differs')
    require(g['physical_gpu']==(0 if stage=='train' else 1) and g['float32'] is True and g['TF32'] is False
        and g['AMP'] is False and g['no_automatic_research_retry'] is True,'v7 numerical/device authorization differs')
    if stage=='train':require(g['demonstrations']==list(range(30)) and g['source_paths']==[cfg['source']['path']],'v7 support scope differs')
    else:
        require(g['source_paths']==([s['source']['path'] for s in cfg['handoff_sources']] if stage=='handoff' else []),'v7 prefix scope differs')
        item=b['training_completion'];require(pin(item['path'])==item,'v7 training receipt changed')
        proof=json.loads(Path(item['path']).read_text());require(proof['status']=='complete_audited_postgrasp_training','audited v7 training required')
        for key in ['training','audit']:require(pin(proof[key]['path'])==proof[key],'v7 training proof changed')
        trained=json.loads(Path(proof['training']['path']).read_text())
        require(g['checkpoint_paths']==[r['checkpoint']['path'] for r in trained['models']],'v7 checkpoint authority differs')
    if stage=='full':
        item=b['handoff_completion'];require(pin(item['path'])==item,'v7 handoff receipt changed')
        proof=json.loads(Path(item['path']).read_text())
        require(proof['status']=='complete_audited_postgrasp_handoff' and proof['decision']['passed'] is True,'full denied without audited v7 handoff pass')
        for key in ['result','audit']:require(pin(proof[key]['path'])==proof[key],'v7 handoff proof changed')
        checked_handoff(cfg,config)
    return cfg,b


def checked_handoff(cfg,config):
    """Recheck this run's audited gate using JSON metadata only, before full."""
    base=Path(cfg['output'])/'handoff';proof=json.loads((base/'completion.json').read_text())
    require(proof['status']=='complete_audited_postgrasp_handoff' and proof['decision']['passed'] is True,
        'handoff gate has not admitted full evaluation')
    require(proof['result']==pin(base/'result.json') and proof['audit']==pin(base/'independent-audit.json'),
        'current handoff receipt paths/hash differ')
    result=json.loads((base/'result.json').read_text());audit=json.loads((base/'independent-audit.json').read_text())
    hand_binding=ROOT/'configs/libero-task7-random-shift-handoff-binding_v7.json'
    require(audit['status']=='passed_independent_postgrasp_handoff_audit' and audit['science']==pin(config)
        and audit['binding']==pin(hand_binding) and audit['result']==proof['result'],
        'current handoff audit provenance differs')
    jobs=problems(cfg,'handoff');rows=result['episodes']
    require(len(rows)==len(jobs) and all(all(row[k]==v for k,v in job.items()) for row,job in zip(rows,jobs)),
        'current handoff paired coverage differs')
    actual=decision(rows,'handoff')
    require(actual==result['decision']==audit['decision']==proof['decision'] and actual['passed'] is True,
        'current audited handoff decision differs')
    return proof


def make_policy(config,*,arm,seed,public_state=None):
    model=science.make_policy(config,arm=arm,seed=seed,public_state=public_state)
    model.sampling_arm=arm
    return model


class ComputeLedger(Ledger):
    """Both arms use the same admitted network, with two spatial readouts."""
    optimizer_ref=None
    _frame=None
    last_prediction_entropy=None
    def __init__(self,caps,*,seconds=600):
        super().__init__(caps,seconds=seconds);self._frame=None
    def check_time(self):
        import resource,sys
        super().check_time()
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*1024**3,'v7 RSS cap exceeded')
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=8*1024**3,'v7 GPU allocated cap exceeded')
    def transform(self,agent,hand,*,arm,generator=None):
        require('train_forward' in self.caps and self._frame is None,'augmentation is training-only before policy forward')
        from src.algorithms.libero_random_shift_v7 import transform_pair,sample_offsets
        require(arm in ARMS and agent.shape[:2]==(8,10) and hand.shape==agent.shape,'fixed paired training image batch required')
        if arm==ARMS[1]:
            self.begin('augmentation_integer_draws',32)
            offsets=self.call('augmentation_rng_calls',sample_offsets,generator,8)
            self.finish('augmentation_integer_draws',32);key='shifted_pair_transforms';row_key='shifted_image_rows'
        else:
            require(generator is None,'control must not consume augmentation RNG');offsets=None
            key='identity_pair_transforms';row_key='identity_image_rows'
        self.begin(row_key,160)
        values=self.call(key,transform_pair,agent,hand,arm=arm,offsets=offsets)
        self.finish(row_key,160)
        return values,offsets
    def call(self,key,fn,*args,**kwargs):
        if key=='optimizer':self.optimizer_ref=fn.__self__
        if key in ['train_forward','parity_forward','policy_forward','warm_forward']:
            require(self._frame is None,'nested policy forward forbidden')
            model=getattr(fn,'__self__',None) if key in ['train_forward','parity_forward'] else args[0]
            arm=model.get('controller') if isinstance(model,dict) else model.sampling_arm
            require(arm in ARMS,'unknown sampling arm')
            rows=int(args[0].shape[0]*args[0].shape[1]) if key in ['train_forward','parity_forward'] else 1
            require(1<=rows<=80,'forward row cap differs')
            if key=='train_forward':require(tuple(args[0].shape)==(8,10,3,128,128),'online RGB training shape required')
            self._frame=dict(arm=arm,rows=rows,readouts=0,encoders=0,expected_encoders=2)
            extra=dict(zero_xyz_coordinate_writes=3*rows,action_output_values=7*rows)
            for name,amount in extra.items():self.begin(name,amount)
            try:
                result=super().call(key,fn,*args,**kwargs)
                require(self._frame['readouts']==2 and self._frame['encoders']==2,'per-forward compute count differs')
                shape=(*args[0].shape[:2],7) if key in ['train_forward','parity_forward'] else (7,)
                require(tuple(result[0].shape)==shape,'single-action output shape differs')
                for name,amount in extra.items():self.finish(name,amount)
                return result
            finally:self._frame=None
        if key=='frozen_encoder' and self._frame is not None:
            require(self._frame['encoders']<self._frame['expected_encoders'],'extra encoder forward')
            require(tuple(args[0].shape)==(self._frame['rows'],3,128,128),'encoder rows/shape differ')
            self._frame['encoders']+=1
            if 'frozen_encoder_image_rows' in self.caps:
                self.begin('frozen_encoder_image_rows',self._frame['rows'])
                result=super().call(key,fn,*args,**kwargs)
                self.finish('frozen_encoder_image_rows',self._frame['rows']);return result
        elif key=='frozen_encoder':raise ValueError('online encoder must belong to an admitted policy forward')
        if key in ['flat_readout','spatial_readout']:
            frame=self._frame;require(frame is not None,'readout outside policy forward')
            require(key=='spatial_readout' and frame['readouts']<2,'wrong or extra visual readout')
            x=args[0];rows=int(x.shape[0]);require(tuple(x.shape[1:])==(512,4,4) and rows==frame['rows'],'readout rows differ')
            frame['readouts']+=1;heatmaps=rows*256
            extra=dict(spatial_image_rows=rows,spatial_heatmaps=heatmaps,spatial_probability_values=16*heatmaps,
                spatial_coordinate_values=2*heatmaps,spatial_entropy_values=heatmaps)
            role_key='spatial_readout_'+('control' if frame['arm']==ARMS[0] else 'candidate')
            if role_key in self.caps:extra[role_key]=1
            for name,amount in extra.items():self.begin(name,amount)
            result=super().call(key,fn,*args,**kwargs)
            for name,amount in extra.items():self.finish(name,amount)
            return result
        return super().call(key,fn,*args,**kwargs)
