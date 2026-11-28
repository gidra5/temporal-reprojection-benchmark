"""Prepare the cube and U-channel precision controls at the same camera poses as the star."""
from pathlib import Path
import argparse
import csv
import shutil
import subprocess
import sys
from precision_controls import run, summarize

def main():
    parser=argparse.ArgumentParser()
    for arg in ("harness","work","output"): parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    with args.output.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["scene","yaw","method","success_pct","over_limit_pct","distance_mae_px","accepted_light_mae"])
        for name,mesh in (("cube","(b.VERTICES,b.TRIANGLES)"),("U-channel","b.channel_mesh()")):
            src=args.work/name
            src.mkdir(parents=True,exist_ok=True)
            for file in ("prepare.py","index.html","shader","run.py"):
                shutil.copyfile(args.harness/file,src/file)
            path=src/"prepare.py"
            path.write_text(path.read_text().replace("v,tr=b.star_mesh()",f"v,tr={mesh};v=v.astype(float)"))
            subprocess.run([sys.executable,str(path)],check=True)
            dest=src/"gpu"
            run(src,dest,0)
            for _,yaw,method,region,*vals in summarize(src,dest,0):
                if region=="star": w.writerow([name,yaw,method,*vals])
            f.flush()
if __name__=="__main__": main()


