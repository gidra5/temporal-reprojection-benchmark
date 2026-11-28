"""Cube in an enclosing room. Run from the repository root after frame_precision.py.
Arguments: assembled identity harness, scratch, output CSV, camera-relative by default.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from matched_projection import METHODS, STANDALONE, measurement_shader, planes, upload_planes
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reprojection_benchmark as scene
from yaw_grid import YAW_DEGREES

LABELS = METHODS + STANDALONE
harness, work, output = map(Path, sys.argv[1:4])
relative = sys.argv[4:] != ["--world"]
if sys.argv[4:] not in ([], ['--camera-relative'], ['--world']):
    raise ValueError("Unknown coordinate option")
work.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
verts = np.vstack((scene.VERTICES, scene.VERTICES*[6,2,6])).astype(float)
tris = np.vstack((scene.TRIANGLES, np.array(scene.TRIANGLES)[:,::-1]+8))
a,b,c = verts[tris].transpose(1,0,2)
n = np.cross(b-a,c-a)
np.column_stack((n/np.linalg.norm(n,axis=1)[:,None],np.zeros(len(n)))).astype('f4').tofile(work/'norm')
cur = scene.camera(15)
ids, xyz = scene.trace_layers((W,H),15,verts,tris,1)
assert np.all(ids>=0)
xyz=xyz.reshape(-1,3); ids=ids.reshape(-1).astype('i4')
fr=[[W/2,0,0,0],[0,-W/2,0,0],[(W-1)/2,(H-1)/2,1,1]]

def matrix(eye,f,r):
    m=np.eye(4);m[:3,:3]=[r,np.cross(r,f),f];m[:3,3]=-m[:3,:3]@eye
    return m.T.tolist()

shader=measurement_shader(harness, square=True)
if relative:
    # Convert the current eye-relative target to the previous eye's frame.
    shader=shader.replace('return current;', 'return current + s.nowLo[1].xyz;')
(work/'shader').write_text(shader)
html=(harness/'index.html').read_text().replace('adapter.requestDevice()','adapter.requestDevice({requiredLimits:{maxStorageBufferBindingSize:1920*1920*3*16}})')
html=html.replace('[0,1,30]','[0]').replace('mode<11','mode<7').replace('meta[0].mat,0','meta.current,0')
html=upload_planes(html)
if relative:
    html=html.replace('f.set(v.eye,16);','f.set(v.eye,16); f.set(v.eyeDelta,20);')
(work/'index.html').write_text(html)
(work/'run.py').write_text((harness/'run.py').read_text().replace('|10)','|1[0-3])'))
with output.open('w',newline='') as fp:
    writer=csv.writer(fp)
    writer.writerow(['yaw','method','pixels','success_pct','no_candidate_pct','over_limit_pct','distance_mae_px','accepted_light_mae'])
    for yaw in YAW_DEGREES:
        eye,f,r=scene.camera(15-yaw);up=np.cross(r,f)
        views=[(f,r),(r,-f),(-r,f),(-f,-r),(up,r),(-up,r)]
        # The dominant direction selects exactly one of the six 90-degree faces.
        faces=np.argmax((xyz-eye)@np.array([v[0] for v in views]).T,axis=1)
        changes=np.zeros(4,dtype=int)
        sums=np.zeros((len(LABELS),5))
        for face,(forward,right) in enumerate(views):
            ix=np.flatnonzero(faces==face)
            if not len(ix):continue
            print('yaw',yaw,'face',face,'pixels',len(ix),flush=True)
            points=xyz[ix]
            truth=points[:,1]>.35
            target_points=points-cur[0] if relative else points
            np.column_stack((target_points,ids[ix].view('f4'))).astype('f4').tofile(work/'current')
            np.column_stack((ix%W,ix//W)).astype('u4').tofile(work/'xy')
            # One history per square face, three depth-sorted intersections per ray.
            positions=np.memmap(work/'p0',mode='w+',dtype='f4',shape=(3,W,W,4))
            identity=np.memmap(work/'id0',mode='w+',dtype='i4',shape=(3,W,W))
            for start in range(0,W,64):
                rows=slice(start,min(start+64,W))
                face_ids,p=scene.trace_rows(W,W,rows,0,verts,tris,3,0,(eye,forward,right),True)
                identity[:,rows]=face_ids
                positions[:,rows,:,:3]=p-eye if relative else p
                positions[:,rows,:,3]=np.linalg.norm(p-eye,axis=-1)
            del positions,identity
            previous_eye=np.zeros(3) if relative else eye
            current_eye=np.zeros(3) if relative else cur[0]
            meta={'count':len(ix),'current':matrix(current_eye,*cur[1:]),'0':dict(mat=matrix(previous_eye,forward,right),fr=fr,eyeDelta=(cur[0]-eye).tolist(),**planes(previous_eye,forward,right,W,W),x=0,y=0,w=W,h=W)}
            (work/'meta.json').write_text(json.dumps(meta))
            for mode in range(len(LABELS)):
                (work/f'result-0-{mode}').unlink(missing_ok=True)
            subprocess.run([sys.executable,str(work/'run.py')],check=True,timeout=240)
            for mode in range(len(LABELS)):
                buf=np.fromfile(work/f'result-0-{mode}',np.float32).reshape(-1,8)
                assert len(buf)==len(ix)
                accepted=buf[:,3].view('u4')>0;valid=buf[:,5]<1e25
                assert np.array_equal(accepted,valid&(buf[:,5]<=buf[:,7]))
                if mode == LABELS.index("Bilinear"):
                    direct_error=buf[:,5].copy()
                if LABELS[mode] in STANDALONE:
                    assert np.all(buf[:,5]<=direct_error)
                if mode == LABELS.index("Identity"):
                    base_mask=buf[:,2].view("u4").copy()
                if LABELS[mode] in ("Jacobian", "Fixed point"):
                    assert np.all((base_mask & ~buf[:,2].view("u4")) == 0)
                if mode == LABELS.index("Jacobian"):
                    lost=(base_mask!=0)&~accepted
                    changes += [lost.sum(),((base_mask==0)&accepted).sum(),
                                (lost&((base_mask&1)==0)).sum(),(lost&valid).sum()]
                sums[mode]+=[len(ix),accepted.sum(),valid.sum(),(buf[valid,5]/buf[valid,7]).sum(dtype=float),
                             np.abs(buf[accepted,4]-truth[accepted]).sum(dtype=float)]
        for name,(total,passed,valid,dist,light) in zip(LABELS,sums):
            assert total==W*H
            writer.writerow([yaw,name,int(total),100*passed/total,100*(total-valid)/total,100*(valid-passed)/total,dist/valid,light/passed])
        with (work/f"jacobian-{yaw}.json").open('w') as diag:
            json.dump(dict(zip(('lost','gained','lost_deeper_only','lost_over_distance'),map(int,changes))),diag)
        fp.flush()

