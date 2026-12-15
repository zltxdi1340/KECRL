"""Deterministic offline predictor for the Crafter 1.8.3 controlled first frame."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from experiments import crafter_knowledge_skill_bridge_v2_dev2_manifest as layouts

p=layouts.p
DIRECTIONS=('left','right','up','down')
ITEMS=('health','food','drink','energy','sapling','wood','stone','coal','iron','diamond',
       'wood_pickaxe','stone_pickaxe','iron_pickaxe','wood_sword','stone_sword','iron_sword')
STOCK_KEYS=('wood','stone','wood_pickaxe','stone_pickaxe')


@lru_cache(maxsize=None)
def texture(assets,name,size):
    with Image.open(Path(assets)/f'{name}.png') as handle:
        return np.asarray(handle.resize((size,size),Image.Resampling.NEAREST))


def draw_alpha(target,sprite):
    if sprite.shape[2]==4:
        alpha=sprite[...,3:].astype(np.float32)/255
        src=sprite[...,:3].astype(np.float32)/255
        current=target.astype(np.float32)/255
        target[:]=(255*(alpha*src+(1-alpha)*current)).astype(np.uint8)
    else:
        target[:]=sprite[...,:3]


def frame(row,assets):
    cells={(x,y):mat for x,y,mat in row['tiles']}
    scene=np.empty((49,63,3),dtype=np.uint8)
    for y in range(-3,4):
        for x in range(-4,5):
            mat=cells.get((x,y),'sand')
            scene[(y+3)*7:(y+4)*7,(x+4)*7:(x+5)*7]=texture(assets,mat,7)[...,:3]
    draw_alpha(scene[21:28,28:35],texture(assets,'player-'+DIRECTIONS[row['facing']],7))
    daylight=1-np.abs(np.cos(np.pi*.3))**3
    dark=np.asarray(ImageEnhance.Color(Image.fromarray(scene)).enhance(.4))
    dark=.5*dark+.5*np.array([0,16,64])
    rgb=np.zeros((64,64,3),dtype=np.uint8)
    rgb[:49,:63]=daylight*scene+(1-daylight)*dark
    stock=dict(zip(STOCK_KEYS,row['start'],strict=True))
    stock.update(dict.fromkeys(ITEMS[:4],9))
    for index,name in enumerate(ITEMS):
        amount=stock.get(name,0)
        if amount:
            x,y=(index%9)*7,49+(index//9)*7
            draw_alpha(rgb[y:y+5,x:x+5],texture(assets,name,5))
            draw_alpha(rgb[y+2:y+6,x+2:x+6],texture(assets,str(amount),4))
    return rgb


def fingerprints(rows,assets):
    results={row['scene_id']:p.digest(frame(row,assets).tobytes()) for row in rows}
    p.require(len(results)==len(rows)==len(set(results.values())),'first RGB collisions')
    return results


def validate_against_sealed_development(assets):
    expected=p.read(layouts.OLD_RGB,layouts.OLD_RGB_SHA)['initial_rgb_sha256']
    old=p.read(p.MANIFEST,layouts.OLD_MANIFEST_SHA)['rows']
    p.require(fingerprints(old,assets)==expected,'offline texture prediction deviates from sealed 1,760 RGBs')
    return len(expected)
