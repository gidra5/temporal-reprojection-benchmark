"""Compare FP32 projections with world and camera-relative hit coordinates.
Usage: python translation_projection.py <assembled bilinear harness> <scratch> <output dir> [--stationary]
The room and camera are stationary. The object translates 0.4 units along world x.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from matched_projection import METHODS, STANDALONE, measurement_shader, planes, upload_planes
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reprojection_benchmark as scene

harness, work, output = map(Path,sys.argv[1:4])
stationary = sys.argv[4:] == ["--stationary"]
if sys.argv[4:] and not stationary:
    raise ValueError("Expected --stationary")
work.mkdir(parents=True,exist_ok=True)
W,H=1920,1080
eye,forward,right=scene.camera(15)
rotation=np.array([right,np.cross(right,forward),forward])
fr=[[960,0,0,0],[0,-960,0,0],[959.5,539.5,1,1]]
html=(harness/'index.html').read_text().replace('[0,1,30]','[0]').replace('mode<11','mode<7')
(work/'index.html').write_text(upload_planes(html))
shutil.copyfile(harness/'run.py',work/'run.py')
pixels=np.arange(W*H)
np.column_stack((pixels%W,pixels//W)).astype('u4').tofile(work/'xy')
csvfile=output/('stationary-relative.csv' if stationary else 'translation-relative.csv')
with csvfile.open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['model','translation_x','origin_each_axis','coordinates','method','region',
                     'pixels','success_pct','distance_mae_px','accepted_light_mae'])
    for model,(v,t) in [('Cube',(scene.VERTICES,scene.TRIANGLES)),('Star',scene.star_mesh()),
                        ('U-channel',scene.channel_mesh())]:
        print(model,flush=True)
        verts=np.vstack((v,scene.VERTICES*[6,2,6])).astype(float)
        tris=np.vstack((t,np.asarray(scene.TRIANGLES)[:,::-1]+len(v)))
        np.zeros((len(tris),4),np.float32).tofile(work/'norm')
        old_ids,old=scene.trace_layers((W,H),15,verts,tris,3,layer_points=True)
        ident=old_ids.astype('i4')
        ident[(ident>=0)&(old[...,1]>.35)] |= 65536
        ident.tofile(work/'id0')
        ranges=np.linalg.norm(old-eye,axis=-1)
        motions=[0.] if stationary else ([.4,0.] if model=='Star' else [.4])
        for motion in motions:
            if motion:
                moved=verts.copy()
                moved[:len(v),0]+=motion
                current_ids,points=scene.trace_layers((W,H),15,moved,tris,1)
            else:
                current_ids,points=old_ids[:1],old[0]
            ids=current_ids.reshape(-1).astype('i4')
            assert ids.min()>=0
            mask=ids<len(t)
            truth=points[...,1].ravel()>.35
            shader=measurement_shader(harness,False,encoded_light=True)
            shader=shader.replace('return current;',f'return current - select(vec3f(0),vec3f({motion},0,0),id<{len(t)});')
            (work/'shader').write_text(shader)
            if stationary or motion:
                np.savez(work/(model+'-mask.npz'),mask=mask.reshape(H,W),facet=(ids//3==scene.STAR_FACE).reshape(H,W)&mask.reshape(H,W))
            for coords,offset in [('relative',0)]:
                # In local coordinates the common scene offset cancels analytically
                # before conversion to float32, giving identical inputs at both origins.
                anchor=eye if coords=='relative' else -np.full(3,offset)
                local_eye=eye-anchor
                mat=np.eye(4);mat[:3,:3]=rotation;mat[:3,3]=-rotation@local_eye
                meta=dict(count=W*H)
                meta['0']=dict(mat=mat.T.tolist(),fr=fr,x=0,y=0,w=W,h=H,**planes(local_eye,forward,right,W,H))
                (work/'meta.json').write_text(json.dumps(meta))
                np.column_stack(((points-anchor).reshape(-1,3),ids.view('f4'))).astype('f4').tofile(work/'current')
                position=np.empty((*old.shape[:-1],4),dtype='f4')
                position[...,:3]=old-anchor
                position[...,3]=ranges
                position.tofile(work/'p0')
                del position
                for k in range(len(METHODS + STANDALONE)):(work/f'result-0-{k}').unlink(missing_ok=True)
                subprocess.run([sys.executable,str(work/'run.py')],check=True,timeout=180)
                for k,method in enumerate(METHODS + STANDALONE):
                    a=np.fromfile(work/f'result-0-{k}',np.float32).reshape(W*H,8)
                    valid=a[:,5]<1e25
                    passed=a[:,3].view('u4')>0
                    dist=a[:,5]/a[:,7]
                    assert np.array_equal(passed,valid&(dist<=1))
                    if stationary or motion:
                        np.save(work/f'{model}-{coords}-{offset}-{k}.npy',np.where(valid[mask],dist[mask],np.nan))
                    for region,r in [('frame',np.ones_like(mask)),('object',mask)]:
                        writer.writerow([model,motion,offset if coords=='world' else '0 and 1024',coords,method,region,
                                         r.sum(),100*passed[r].mean(),dist[valid&r].mean(dtype=float),
                                         np.abs(a[passed&r,4]-truth[passed&r]).mean(dtype=float)])
                stream.flush()
