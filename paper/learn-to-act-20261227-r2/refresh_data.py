"""Rebuild plot inputs from read-only reports and the previously released analysis."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import io
import contextlib
import re
import numpy as np

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[1]
W = Path("/home/zl202621/kecrl_ssd/KECRL")
L = REPO / "paper/icml-2027-acquisition-20261226"
sys.path.insert(0, str(L))
import analyze_acquisition as acq
import reproduce as studies

if not __debug__:
    raise RuntimeError("Enable checks")
data = {}
with contextlib.redirect_stdout(io.StringIO()):
    studies.main()  # includes archived data hashes, pairing and support checks
    rows, stats, transfers = acq.main()
def doc(name):
    p = REPO / "docs" / name
    if not p.exists():
        p = W / "docs" / name
    return p.read_text()

v5 = doc("alfworld-v5-formal-results-2026-12-17.md")
assert "Full 和 K-only 的终局均为 97.00" in v5 and "Static 和 S-only 均为 82.67" in v5
a6 = doc("icml-stage6-2026-12-20.md")
values = [float(re.search(r'^\|'+arm+r'\|[^%\n]*\|([\d.]+)%',a6,re.M)[1])
          for arm in ['Static','K-only','S-only','Full']]
assert np.allclose(values,[8.75,17.5,48.75,97.5])
data['alf'] = [[82.67,97,82.67,97],values]
table = [l.split('|')[1:-1] for l in doc('icml-v30-20261225/results.md').splitlines()
         if l.startswith('|') and l.count('|') == 8 and '0.0' in l]
assert len(table)==15 and table[0][1]=='0.068546'
data['movement']=table
for batch in ('family','wood'):
    d = {a:[sum(int(r[z]) for r in studies.read('access.csv')
                if r['batch']==batch and r['arm']==a) for z in studies.MINERALS]
         for a in studies.ARMS[batch]}
    assert all(v[2:]==[0,0] for v in d.values())
    data[batch]=d
rs=studies.read("readout.csv")
n,h,y=(np.array([int(r[k]) for r in rs]).reshape(40,5,4,4) for k in ('n','h','positive_tests'))
data['readouts']=[]
for a,b in [(h,n),(h.sum(3,keepdims=True),n.sum(3,keepdims=True))]:
    err=(((a+1)/(b+2)-y/4)**2).mean((2,3))
    data['readouts'].append([float(err[:,3].mean()),float(err[:,0].mean()),
                             *studies.ci(err[:,3]-err[:,0]).tolist()])
data['acq']={a:[float(np.mean([r[a][f] for r in rows])) for f in ('cost','initial','terminal')]+
             [sum(r[a][f] for r in rows) for f in ('immediate','passed')]
             for a in acq.ARMS}
m=transfers['full_repeat']
cond=np.array([r["sharedK"]["known"] for r in rows]).reshape(12,4).T
g=np.array([r['mask']['cost']-r['foK']['cost'] for r in rows]).reshape(12,4).T
data['advice']=[]
for c in [4,1]:
    x=m[cond==c]
    data['advice'].append([len(x)*12,int((x[...,0]>0).sum()),int((x[...,1]>0).sum())])
assert data['advice']==[[96,92,0],[480,40,20]]
data['savings']=[[float(g[:,j::3].mean()),float(m[:,j::3,:,1].mean())] for j in range(3)]
assert np.allclose(data['savings'],[[12,2.75],[12,0],[20,0]])
assert np.all(m[...,1]==(m[...,0]>0)*g[...,None])
assert (g>0).sum()==25 and m[...,1].sum()==528
assert sum(1 for r in studies.read('first_actions.csv') if r['facing']=='tree')==32
trace={(r['branch'],int(r['step'])):r for r in studies.read('example.csv')}
assert trace['full',1306]['action']=='do' and trace['other',1306]['action']=='place_furnace'
assert trace['full',1738]['life']=='1' and trace['other',1396]['life']=='0'
data['source_sha256']={p:hashlib.sha256((L/p).read_bytes()).hexdigest()
                       for p in ('readout.csv','access.csv','acquisition.csv','native_cells.csv','first_actions.csv','example.csv')}
out=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
dest=BASE/'source'/'plots.json'
if dest.exists() and dest.read_text()!=out:
    raise ValueError('Plot inputs differ from the snapshot')
if not dest.exists():
    dest.write_text(out)
print('Plot inputs verified')
