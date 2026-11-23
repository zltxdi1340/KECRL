"""Two invented full3A GPU updates, no original weights/data or evaluation."""
import json
import os
from pathlib import Path
import pytest
import torch
from experiments import libero_random_shift_execution_v7 as p
from experiments import run_libero_random_shift_v7 as runner
from src.algorithms.libero_bc_policy import masked_behavior_cloning_loss


@pytest.mark.skipif(os.environ.get('KECRL_V7_INVENTED_GPU_TEST')!='1',reason='explicit GPU0 invented test required')
def test_blank_real_3a_online_gpu_forward_backward_and_frozen_state(monkeypatch):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and torch.cuda.is_available()
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    gpu=idle_gpu(0)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    monkeypatch.setattr(torch,'load',lambda *_a,**_k:pytest.fail('no research/public load'))
    monkeypatch.setattr(torch.hub,'load_state_dict_from_url',lambda *_a,**_k:pytest.fail('no downloads'))
    c=json.loads(p.science.CONFIG.read_text());ledger=p.ComputeLedger(p.TRAIN_CAPS)
    generator=torch.Generator().manual_seed(71925)
    raw=[torch.randint(256,(8,10,3,128,128),dtype=torch.uint8,generator=generator).cuda() for _ in range(2)]
    joints=torch.randn(8,10,7,generator=generator).cuda();grip=torch.randn(8,10,2,generator=generator).cuda()
    target=(torch.rand(8,10,7,generator=generator)*2-1).cuda();mask=torch.ones(8,10,dtype=torch.bool,device='cuda:0')
    initial=[];reports=[]
    with runner.environment_lock():
        for arm in p.ARMS:
            model=p.make_policy(c['policy'],arm=arm,seed=p.SEEDS[0]).cuda();model.compute_guard=ledger.call
            names=[k for k,v in model.named_parameters() if v.requires_grad];frozen=runner.masked_hash(model,names)
            initial.append(runner.tensor_hash(model.state_dict()));model.train()
            assert sum(v.numel() for v in model.parameters() if v.requires_grad)==1499144
            optimizer=torch.optim.Adam([v for v in model.parameters() if v.requires_grad],lr=.0003,betas=(.9,.999),eps=1e-8,weight_decay=0.)
            images,offsets=ledger.transform(*raw,arm=arm,generator=torch.Generator().manual_seed(p.SEEDS[0]+9700001) if arm==p.ARMS[1] else None)
            optimizer.zero_grad(set_to_none=True)
            output,_=ledger.call('train_forward',model.forward_sequence,*images,joints,grip)
            entropy=ledger.call('entropy_training_summaries',model.entropy_summary,mask)
            loss=masked_behavior_cloning_loss(output,target,mask);ledger.call('backward',loss.backward)
            norm=torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True)
            assert float(model.fusion[0].weight.grad[:,-3:].norm())==0
            ledger.call('optimizer',optimizer.step)
            assert {int(v['step'].item()) for v in optimizer.state.values()}=={1}
            assert runner.masked_hash(model,names)==frozen and not model.visual_encoder.backbone.training
            reports.append(dict(arm=arm,loss=float(loss.detach()),gradient_norm=float(norm),entropy=entropy,offsets=None if offsets is None else offsets.tolist()))
            ledger.optimizer_ref=None;del model,optimizer
    assert initial[0]==initial[1] and ledger.counts['frozen_encoder']['completed']==4
    proof=dict(status='passed_two_invented_gpu3a_updates',research_payload_reads=0,research_payload_hashes=0,research_optimizer_updates=0,
        invented_optimizer_updates=2,physical_GPU=0,gpu_before=gpu,float32=True,TF32=False,AMP=False,ledger=ledger.snapshot(),reports=reports,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    log=p.ROOT/'logs/libero-task7-random-shift-execution-20261119-v7';p.write_new(log/'synthetic-gpu-smoke.json',proof)
