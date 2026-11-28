"""Score prepared star, cube and channel buffers with the same shader as Table I.
Arguments: assembled star harness, prepared cube, prepared U-channel, scratch, CSV.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from matched_projection import METHODS, STANDALONE, measurement_shader, planes, upload_planes
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reprojection_benchmark import camera, STAR_FACE, VERTICES, TRIANGLES, star_mesh, channel_mesh, trace_layers

harness,cube,channel,work,output=map(Path,sys.argv[1:])
with output.open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['shape','region','yaw','method','success_pct','distance_mae_px','accepted_light_mae','exact_pct'])
    for shape,source in [('Star',harness),('Cube',cube),('U-channel',channel)]:
        dest=work/shape
        dest.mkdir(parents=True,exist_ok=True)
        for name in ('xy','norm'):
            shutil.copyfile(source/name,dest/name)
        shutil.copyfile(harness/'run.py',dest/'run.py')
        shader=measurement_shader(harness,False).replace('return current;', 'return current + s.nowLo[1].xyz;')
        (dest/'shader').write_text(shader)
        html=upload_planes((harness/'index.html').read_text().replace('mode<11','mode<7'))
        (dest/'index.html').write_text(html.replace('f.set(v.eye,16);','f.set(v.eye,16); f.set(v.eyeDelta,20);'))
        meta=json.loads((source/'meta.json').read_text())
        m=np.load(source/'meta.npz')
        current_eye=camera(15)[0]
        np.column_stack((m['xyz']-current_eye,m['ids'].astype('i4').view('f4'))).astype('f4').tofile(dest/'current')
        v,t={'Star':star_mesh,'Cube':lambda:(VERTICES,TRIANGLES),'U-channel':channel_mesh}[shape]()
        verts=np.vstack((v,VERTICES*[6,2,6]))
        tris=np.vstack((t,np.asarray(TRIANGLES)[:,::-1]+len(v)))
        for yaw in (0,1,30):
            eye,f,r=camera(15-yaw)
            entry=meta[str(yaw)]
            entry.update(planes(np.zeros(3),f,r,1920,1080),eyeDelta=(current_eye-eye).tolist())
            entry['mat'][3]=[0,0,0,1]
            ids,points=trace_layers((1920,1080),15-yaw,verts,tris,3,layer_points=True)
            crop=np.s_[:,entry['y']:entry['y']+entry['h'],entry['x']:entry['x']+entry['w']]
            relative=points[crop]-eye
            ids[crop].astype('i4').tofile(dest/f'id{yaw}')
            np.concatenate((relative,np.linalg.norm(relative,axis=-1)[...,None]),axis=-1).astype('f4').tofile(dest/f'p{yaw}')
            del points,ids,relative
        (dest/'meta.json').write_text(json.dumps(meta))
        subprocess.run([sys.executable,str(dest/'run.py')],check=True,timeout=180)
        m=np.load(source/'meta.npz')
        truth=m['xyz'][:,1]>.35
        for yaw in (0,1,30):
            for k,method in enumerate(METHODS + STANDALONE):
                a=np.fromfile(dest/f'result-{yaw}-{k}',np.float32).reshape(-1,8)
                valid=a[:,5]<1e25;passed=a[:,3].view('u4')>0
                assert len(a)==len(truth) and np.array_equal(passed,valid&(a[:,5]<=a[:,7]))
                regions={'object':np.ones(len(a),bool)}
                if shape=='Star':regions['facet']=m['ids']//3==STAR_FACE
                for region,mask in regions.items():
                    v=valid&mask;p=passed&mask
                    writer.writerow([shape,region,yaw,method,100*passed[mask].mean(),np.mean(a[v,5]/a[v,7],dtype=float),np.abs(a[p,4]-truth[p]).mean(dtype=float),100*np.mean(a[mask,5]==0)])
