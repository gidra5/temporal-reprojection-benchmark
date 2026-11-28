"""Run after prepare.py from the bilinear identity harness. See research/Reprojection.md."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

LABELS = ["FP32", "High-low", "FP32 + identity", "High-low + identity",
          "Jacobian", "Second projection", "Both refinements", "Matched axes",
          "Matched axes + Jacobian", "Matched axes + second projection", "Matched axes + both",
          "Matched axes FP32", "Matched axes high-low", "Matched axes FP32 + identity"]

def run(source, dest, offset):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("xy", "norm", "run.py"):
        shutil.copyfile(source/name, dest/name)
    meta=json.loads((source/"meta.json").read_text())
    poses=(0,) if offset else (0,1,30)
    delta=np.array([offset]*3)
    for name in ["current"]+[f"p{yaw}" for yaw in poses]:
        buf=np.fromfile(source/name,np.float32).reshape(-1,4)
        buf[:,:3]+=delta
        buf.tofile(dest/name)
    for yaw in poses:
        shutil.copyfile(source/f"id{yaw}",dest/f"id{yaw}")
        mat=np.array(meta[str(yaw)]["mat"])
        mat[3,:3]-=delta@mat[:3,:3]
        meta[str(yaw)]["mat"]=mat.tolist()
    (dest/"meta.json").write_text(json.dumps(meta))
    prefix, marker, _ = (source/'shader').read_text().partition('struct Setup {')
    if not marker:
        raise ValueError('Expected assembled bilinear identity shader')
    measurement = Path(__file__).with_name('precision_measurement.wgsl').read_text()
    (dest/'shader').write_text(prefix+measurement)
    html=(source/"index.html").read_text().replace("mode<11","mode<14").replace("[0,1,30]",str(list(poses)))
    (dest/"index.html").write_text(html)
    server=(dest/"run.py").read_text().replace("|10)", "|1[0-3])")
    (dest/"run.py").write_text(server)
    subprocess.run([sys.executable,str(dest/"run.py")],check=True)

def summarize(source,dest,offset):
    meta=json.loads((dest/"meta.json").read_text())
    m=np.load(source/"meta.npz")
    target=m["xyz"]; ids=m["ids"]; truth=target[:,1]>.35
    for yaw in ((0,) if offset else (0,1,30)):
        rect=meta[str(yaw)]; shape=(3,rect["h"],rect["w"])
        xyz=np.fromfile(dest/f"p{yaw}",np.float32).reshape(*shape,4)
        light_field=np.fromfile(source/f"p{yaw}",np.float32).reshape(*shape,4)[:,:,:,1]>.35
        ident=np.fromfile(dest/f"id{yaw}",np.int32).reshape(shape)
        for mode,name in enumerate(LABELS):
            result=np.fromfile(dest/f"result-{yaw}-{mode}",np.float32).reshape(-1,8)
            uv=result[:,:2]-[rect["x"],rect["y"]]; base=np.floor(uv).astype(int)
            fx,fy=(uv-base).T
            if mode<7: fx,fy=fy,fx
            d=result[:,5]/result[:,7]; valid=result[:,5]<1e25; passed=result[:,3].view("u4")>0
            best=np.full(len(ids),np.inf); signal=np.zeros(len(ids))
            for layer in range(3):
                total=np.zeros(len(ids)); q=np.zeros_like(target); light=np.zeros(len(ids))
                for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
                    x=np.clip(base[:,0]+dx,0,shape[2]-1); y=np.clip(base[:,1]+dy,0,shape[1]-1)
                    h=xyz[layer,y,x]; keep=(ident[layer,y,x]==ids)&(h[:,3]>0)
                    wt=np.divide((fx if dx else 1-fx)*(fy if dy else 1-fy),h[:,3],out=np.zeros(len(ids)),where=keep)
                    q+=wt[:,None]*(h[:,:3].astype(float)-offset); total+=wt
                    light+=wt*light_field[layer,y,x]
                usable=total>0
                error=np.linalg.norm(q/np.where(usable,total,1)[:,None]-target,axis=1)
                pick=usable&(error<best);best[pick]=error[pick];signal[pick]=light[pick]/total[pick]
            for region,mask in (("star",np.ones(len(ids),bool)),("facet",ids//3==18)):
                if not mask.any(): continue
                yield [offset,yaw,name,region,100*passed[mask].mean(),100*(valid&~passed)[mask].mean(),
                       d[mask&valid].mean(),np.abs(signal-truth)[mask&passed].mean()]

if __name__=="__main__":
    a=argparse.ArgumentParser()
    for arg in ("harness","work","output"): a.add_argument(arg,type=Path)
    args=a.parse_args()
    with args.output.open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["origin_offset_xyz_each","yaw","method","region","success_pct","over_limit_pct","distance_mae_px","accepted_light_mae"])
        for offset in (0,1024):
            dest=args.work/str(offset)
            run(args.harness,dest,offset)
            writer.writerows(summarize(args.harness,dest,offset)); f.flush()

