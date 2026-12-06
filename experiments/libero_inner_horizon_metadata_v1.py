"""Project identity/hash fields from authenticated training JSON metadata.

This is not a general untrusted-JSON parser. The entire metadata byte stream
must first match the training audit's SHA. Unselected arrays/objects are only
structurally skipped: loss values, batch indices and gradient telemetry are
never converted to Python numeric objects. No checkpoint/bank bytes are read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

FIELDS={'probe','seed','arm','updates','checkpoint','initial_hash','frozen','batch_hash'}
SPACE=re.compile(r'\s*')
SCALAR=re.compile(r'(?:null|true|false|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)')


def project_targets(path,expected):
    path=Path(path)
    if path.suffix!='.json' or path.name!='training.json' or str(path.resolve())!=expected['path']:
        raise PermissionError('only the pinned training JSON metadata')
    if path.stat().st_size>128*1024**2:raise ValueError('training metadata envelope exceeded')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected['sha256']:raise ValueError('training metadata SHA differs')
    text=raw.decode('utf-8');decoder=json.JSONDecoder();length=len(text)
    def ws(i):return SPACE.match(text,i).end()
    def string_end(i):
        i+=1
        while i<length:
            if text[i]=='\\':i+=2
            elif text[i]=='"':return i+1
            else:i+=1
        raise ValueError('unterminated metadata string')
    def skip(i):
        i=ws(i)
        if i>=length:raise ValueError('truncated metadata value')
        if text[i]=='"':return string_end(i)
        if text[i] in '{[':
            stack=[text[i]];i+=1
            while i<length and stack:
                ch=text[i]
                if ch=='"':i=string_end(i);continue
                if ch in '{[':stack.append(ch)
                elif ch in '}]':
                    if not stack or (stack.pop(),ch) not in [('{','}'),('[',']')]:
                        raise ValueError('unbalanced metadata container')
                i+=1
            if stack:raise ValueError('truncated metadata container')
            return i
        match=SCALAR.match(text,i)
        if not match:raise ValueError('invalid scalar metadata token')
        return match.end()
    def obj(i,*,root=False):
        i=ws(i)
        if i>=length or text[i]!='{':raise ValueError('metadata object required')
        i=ws(i+1);seen=set();result={}
        if text[i]=='}':return result,i+1
        while True:
            key,end=decoder.raw_decode(text,i)
            if type(key) is not str or key in seen:raise ValueError('distinct metadata keys required')
            seen.add(key);i=ws(end)
            if text[i]!=':':raise ValueError('metadata colon missing')
            i=ws(i+1)
            if root and key=='targets':value,i=targets(i);result[key]=value
            elif not root and key in FIELDS:
                value,i=decoder.raw_decode(text,i);result[key]=value
            else:i=skip(i)
            i=ws(i)
            if i>=length:raise ValueError('truncated metadata object')
            if text[i]=='}':return result,i+1
            if text[i]!=',':raise ValueError('metadata separator missing')
            i=ws(i+1)
    def targets(i):
        if text[i]!='[':raise ValueError('target metadata array required')
        rows=[];i=ws(i+1)
        if text[i]==']':return rows,i+1
        while True:
            row,i=obj(i)
            if set(row)!=FIELDS:raise ValueError('complete target identity/hash projection required')
            rows.append(row);i=ws(i)
            if i>=length:raise ValueError('truncated target array')
            if text[i]==']':return rows,i+1
            if text[i]!=',':raise ValueError('target metadata separator missing')
            i=ws(i+1)
    result,end=obj(0,root=True)
    if ws(end)!=length or set(result)!={'targets'}:raise ValueError('complete target metadata required')
    return result['targets']
