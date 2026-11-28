"""Run the five FP32 methods on the unchanged star view at two world origins."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from matched_projection import METHODS, measurement_shader, planes, upload_planes
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reprojection_benchmark import camera

source, work, output = map(Path,sys.argv[1:])
work.mkdir(parents=True,exist_ok=True)
eye,forward,right = camera(15)
shutil.copyfile(source/'run.py',work/'run.py')
for name in ('xy','norm'):
    shutil.copyfile(source/name,work/name)
html=(source/'index.html').read_text().replace('[0,1,30]','[0]').replace('mode<11','mode<5')
(work/'index.html').write_text(upload_planes(html))
# Store the invariant binary test signal in a spare ID bit before translation.
shader=measurement_shader(source,False,encoded_light=True)
(work/'shader').write_text(shader)
history=np.fromfile(source/'p0',np.float32).reshape(-1,4)
ident=np.fromfile(source/'id0',np.int32)
ident[(ident>=0)&(history[:,1]>.35)] |= 65536
ident.tofile(work/'id0')
truth=np.load(source/'meta.npz')['xyz'][:,1]>.35
with output.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['offset','method','success_pct','distance_mae_px','accepted_light_mae'])
    for offset in (0,1024):
        meta=json.loads((source/'meta.json').read_text())
        v=meta['0'];mat=np.array(v['mat']);mat[3,:3]-=np.full(3,offset)@mat[:3,:3]
        v.update(mat=mat.tolist(),**planes(eye+offset,forward,right,1920,1080))
        (work/'meta.json').write_text(json.dumps(meta))
        for name in ('current','p0'):
            buf=np.fromfile(source/name,np.float32).reshape(-1,4)
            buf[:,:3]+=offset;buf.tofile(work/name)
        for k in range(len(METHODS)):(work/f'result-0-{k}').unlink(missing_ok=True)
        subprocess.run([sys.executable,str(work/'run.py')],check=True,timeout=180)
        for k,name in enumerate(METHODS):
            a=np.fromfile(work/f'result-0-{k}',np.float32).reshape(-1,8)
            valid=a[:,5]<1e25;passed=a[:,3].view('u4')>0
            assert len(a)==len(truth) and np.array_equal(passed,valid&(a[:,5]<=a[:,7]))
            w.writerow([offset,name,100*passed.mean(),np.mean(a[valid,5]/a[valid,7],dtype=float),np.abs(a[passed,4]-truth[passed]).mean(dtype=float)])
