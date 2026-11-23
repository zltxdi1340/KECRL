"""Exactly20 blank frozen-encoder calls per device, no research payloads."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
from experiments import libero_task7_random_shift_protocol_v7 as p


@contextmanager
def invented_only():
    enabled=True;denials=[]
    def audit(event,args):
        if not enabled or event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve()
        if path.suffix.lower() in ('.pt','.pth','.npz','.npy','.h5','.hdf5','.pruned_init','.safetensors') or '/init_files/' in str(path):
            denials.append(str(path));raise PermissionError('invented-only benchmark forbids payload: '+str(path))
    sys.addaudithook(audit)
    import torch
    saved=[]
    def forbidden(*args,**kwargs):raise PermissionError('benchmark permits no loads, downloads, backward or optimizer')
    for obj,key in [(torch,'load'),(torch.hub,'load_state_dict_from_url'),(torch.optim.Optimizer,'__init__'),
        (torch.Tensor,'backward'),(torch.autograd,'grad'),(torch.autograd,'backward')]:
        saved.append((obj,key,getattr(obj,key)));setattr(obj,key,forbidden)
    try:yield denials
    finally:
        enabled=False
        for obj,key,value in reversed(saved):setattr(obj,key,value)


def state_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def gpu_row():
    fields=['index','uuid','name','memory.total','memory.used','utilization.gpu','driver_version']
    raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu='+','.join(fields),'--format=csv,noheader,nounits'],text=True).strip()
    v=[s.strip() for s in raw.split(',')]
    return dict(zip(['physical_index','uuid','name','memory_total_mib','memory_used_mib','utilization_percent','driver'],v))


def summarize(records):
    out={}
    for arm in p.ARMS:
        rows=[r for r in records if r['timed'] and r['arm']==arm]
        out[arm]=dict(batches=len(rows),encoder_mean_seconds=float(np.mean([r['encoder_seconds'] for r in rows])),
            encoder_p95_seconds=float(np.quantile([r['encoder_seconds'] for r in rows],.95)),
            transform_mean_seconds=float(np.mean([r['transform_seconds'] for r in rows])),
            transfer_mean_seconds=float(np.mean([r['transfer_seconds'] for r in rows])),
            total_mean_seconds=float(np.mean([r['total_seconds'] for r in rows])),
            total_p95_seconds=float(np.quantile([r['total_seconds'] for r in rows],.95)))
    return out


def worker(device,binding):
    cfg,_=p.validate_benchmark(binding);import torch
    for k,v in cfg['environment'].items():p.require(os.environ.get(k)==v,'benchmark environment differs: '+k)
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')==('0' if device=='cuda:0' else ''),'explicit benchmark device visibility required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    output=Path(cfg['output']);output.mkdir(parents=True,exist_ok=True);records=[];started=time.monotonic();target=output/('gpu0.json' if device!='cpu' else 'cpu.json')
    hardware=gpu_row() if device!='cpu' else dict(name='single_thread_CPU',physical_index=None)
    if device!='cpu':
        p.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'GPU0 CUDA context required')
        p.require(int(hardware['memory_used_mib'])<=cfg['gpu_idle_memory_mib_max'] and int(hardware['utilization_percent'])<=cfg['gpu_idle_utilization_max'],
            'GPU0 not idle before synthetic workload')
        torch.cuda.reset_peak_memory_stats()
    sync=lambda:torch.cuda.synchronize() if device!='cpu' else None
    with invented_only() as denials:
        from torchvision.models import resnet18
        from src.algorithms.libero_frozen_resnet18_policy import FrozenResNet18SpatialEncoder
        from src.algorithms.libero_random_shift_v7 import shift_view,sample_offsets
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg['seed']);net=resnet18(weights=None)
            encoder=FrozenResNet18SpatialEncoder(torch.nn.Sequential(*list(net.children())[:-2]),128).eval().requires_grad_(False)
        del net
        before=state_hash(encoder);encoder=encoder.to(device);generator=torch.Generator().manual_seed(cfg['seed']+1)
        raw=[torch.randint(256,(8,10,3,128,128),generator=generator,dtype=torch.uint8) for _ in range(2)]
        input_hash=hashlib.sha256(b''.join(v.numpy().tobytes() for v in raw)).hexdigest()
        rng=torch.Generator().manual_seed(cfg['seed']+2);warm_offsets=sample_offsets(rng,8)
        outputs=[]
        for i in range(20):
            timed=i>=2;arm=p.ARMS[(i-2)%2] if timed else p.ARMS[1];view=((i-2)//2)%2 if timed else 0
            both=sample_offsets(rng,8) if timed and arm==p.ARMS[1] else warm_offsets
            shifts=both[view] if arm==p.ARMS[1] else torch.zeros((8,2),dtype=torch.int64)
            pad=4 if arm==p.ARMS[1] else 0
            sync();s=time.perf_counter();images=raw[view].to(device);offsets=shifts.to(device);sync();transfer=time.perf_counter()-s
            s=time.perf_counter();aug=shift_view(images,offsets,pad=pad);sync();transform=time.perf_counter()-s
            s=time.perf_counter();features=encoder.encode_frozen(aug.reshape(80,3,128,128));sync();encoding=time.perf_counter()-s
            p.require(features.shape==(80,512,4,4) and features.dtype==torch.float32 and torch.isfinite(features).all(),'blank output shape/dtype/finite differs')
            if i<2:outputs.append(features.detach().cpu().clone())
            records.append(dict(index=i,timed=timed,arm=arm,view=view,rows=80,offsets=shifts.tolist(),transfer_seconds=transfer,
                transform_seconds=transform,encoder_seconds=encoding,total_seconds=transfer+transform+encoding))
            p.require(time.monotonic()-started<=cfg['stage_wall_seconds_max'],'synthetic wall cap exceeded')
            p.require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=cfg['resident_bytes_max'],'synthetic RSS cap exceeded')
        p.require(torch.equal(outputs[0],outputs[1]),'nonzero shift repeated frozen features differ')
        after=state_hash(encoder);p.require(after==before and all(v.grad is None for v in encoder.parameters()),'blank encoder state changed')
        peak=torch.cuda.max_memory_allocated() if device!='cpu' else 0
        p.require(peak<=cfg['gpu_allocated_bytes_max'] and not denials,'benchmark memory or access failure')
        result=dict(status='complete_invented_device_benchmark',device=device,hardware=hardware,config=p.pin(p.BENCH_CONFIG),binding=p.pin(binding),
            encoder_forwards=len(records),image_rows=sum(r['rows'] for r in records),repeat_bitwise=True,state_unchanged=True,
            human_state_hash=before,human_input_hash=input_hash,records=records,timed=summarize(records),
            tf32=bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
            cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),dtype='float32',AMP=False,
            cpu_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
            torch=torch.__version__,torchvision=__import__('torchvision').__version__,CUDA=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            peak_gpu_allocated_bytes=peak,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            process_body_seconds=time.monotonic()-started,optimizer_updates=0,research_payload_reads=0,research_payload_hashes=0,
            public_weight_loads=0,policy_forwards=0,backwards=0,native_steps=0,initial_state_reads=0)
        p.write_new(target,result)
    return dict(status=result['status'],device=device,timed=result['timed'],result=p.pin(target))


def run(binding):
    cfg,_=p.validate_benchmark(binding);p.require(os.path.ismount('/data') and os.access(p.ROOT/'results',os.W_OK),'persistent writable /data required')
    output=Path(cfg['output']);p.require(not output.exists(),'new benchmark output required');output.mkdir(parents=True)
    log=p.ROOT/'logs/libero-task7-random-shift-freeze-20261119-v7';processes=[]
    for device in cfg['devices']:
        console=log/('benchmark-gpu0.log' if device!='cpu' else 'benchmark-cpu.log')
        environment={**os.environ,**cfg['environment'],'CUDA_VISIBLE_DEVICES':'0' if device!='cpu' else ''}
        start=time.monotonic()
        with console.open('x') as stream:
            child=subprocess.Popen([sys.executable,'-m','experiments.benchmark_libero_random_shift_v7','--binding',str(binding),'--device',device],
                cwd=p.ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    if time.monotonic()-start>180:raise RuntimeError('benchmark worker wall budget exceeded')
                    try:child.wait(timeout=.25)
                    except subprocess.TimeoutExpired:pass
                p.require(child.returncode==0,'synthetic device worker failed: '+str(console))
            except BaseException:
                if child.poll() is None:child.kill();child.wait()
                raise
        processes.append(dict(device=device,pid=child.pid,returncode=child.returncode,wall_seconds=time.monotonic()-start,console=p.pin(console)))
    devices={d:json.loads((output/('gpu0.json' if d!='cpu' else 'cpu.json')).read_text()) for d in cfg['devices']}
    p.require(devices['cpu']['human_state_hash']==devices['cuda:0']['human_state_hash'] and devices['cpu']['human_input_hash']==devices['cuda:0']['human_input_hash'],
        'paired invented inputs or blank weights differ across devices')
    result=dict(status='complete_invented_cpu_gpu_benchmark',research_result=False,config=p.pin(p.BENCH_CONFIG),binding=p.pin(binding),devices=devices,
        worker_results={d:p.pin(output/('gpu0.json' if d!='cpu' else 'cpu.json')) for d in cfg['devices']},processes=processes,
        encoder_forwards=40,image_rows=3200,optimizer_updates=0,research_payload_reads=0,research_payload_hashes=0,native_steps=0)
    result['runtime_plan']=p.runtime_plan(result);p.write_new(p.BENCH_RESULT,result)
    return dict(status=result['status'],runtime_plan=result['runtime_plan'],result=p.pin(p.BENCH_RESULT))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);parser.add_argument('--device',choices=['cpu','cuda:0'])
    args=parser.parse_args();print(json.dumps(worker(args.device,args.binding) if args.device else run(args.binding),allow_nan=False))
