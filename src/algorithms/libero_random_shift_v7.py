"""Parameter-free, label-preserving window/camera shifts before ImageNet norm.

Offsets index the padded crop, not robot/world displacement. No payload loads,
expert-label synthesis, optimizer or change to historical policy defaults.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F

ARMS=('identity_online_3a','window_shift4_online_3a')
AUGMENT_SEED_OFFSET=9700001


def sample_offsets(generator,windows):
    if (not isinstance(generator,torch.Generator) or generator.device.type!='cpu'
            or type(windows) is not int or not 1<=windows<=8):
        raise ValueError('dedicated CPU generator and1..8 windows required')
    # View, window, (crop_dy,crop_dx). View entries are independent draws.
    return torch.randint(-4,5,(2,windows,2),generator=generator,dtype=torch.int64)


def shift_view(images,offsets,*,pad):
    if (type(pad) is not int or pad not in (0,4) or images.ndim!=5 or not 1<=images.shape[0]<=8
            or images.shape[1]!=10 or tuple(images.shape[2:])!=(3,128,128) or images.requires_grad):
        raise ValueError('detached [1..8,10,3,128,128] images and pad0/4 required')
    b,t=images.shape[:2]
    if (offsets.shape!=(b,2) or offsets.dtype!=torch.int64 or offsets.requires_grad
            or bool(((offsets < -pad)|(offsets > pad)).any())):
        raise ValueError('bounded integer crop offsets per window required')
    if images.dtype==torch.uint8:values=images.float().div(255.)
    elif images.dtype==torch.float32:
        if not torch.isfinite(images).all() or bool((images<0).any()) or bool((images>1).any()):
            raise ValueError('finite float32 RGB in[0,1] required')
        values=images
    else:raise ValueError('uint8 or float32 RGB required')
    if pad==0:return values.contiguous()
    expanded=F.pad(values.reshape(b*t,3,128,128),(4,4,4,4),mode='replicate').reshape(b,t,3,136,136)
    offsets=offsets.to(images.device)
    rows=torch.arange(128,device=images.device)[None,:,None]+offsets[:,0,None,None]+4
    cols=torch.arange(128,device=images.device)[None,None,:]+offsets[:,1,None,None]+4
    windows=torch.arange(b,device=images.device)[:,None,None]
    return expanded.permute(0,3,4,1,2)[windows,rows,cols].permute(0,3,4,1,2).contiguous()


def transform_pair(agent,hand,*,arm,offsets=None):
    if arm not in ARMS or hand.shape!=agent.shape or hand.dtype!=agent.dtype or hand.device!=agent.device:
        raise ValueError('known arm and matched public camera tensors required')
    if arm==ARMS[0]:
        if offsets is not None:raise ValueError('identity arm must not consume augmentation RNG')
        shifts=torch.zeros((2,agent.shape[0],2),dtype=torch.int64);pad=0
    else:
        if offsets is None or offsets.shape!=(2,agent.shape[0],2):raise ValueError('independent view/window offsets required')
        shifts=offsets;pad=4
    return tuple(shift_view(v,shifts[i],pad=pad) for i,v in enumerate((agent,hand)))
