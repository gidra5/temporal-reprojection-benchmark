"""Measure yaw, temporal jitter, and minimum layer separation for the paper charts."""
import csv
import ctypes
import sys
from pathlib import Path
from spatial_orbit import Orbit, rates, CUBE, STAR_FACE, TANGENT_YAW, star_mesh, channel_mesh, PHASES
import numpy as np

lib=ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
directory=Path(sys.argv[2])
from yaw_grid import YAW_DEGREES as angles
with (directory/'coverage-angle-sweep.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['width','height','yaw','view','one','two','three','two_gap'])
    for width,height in [(320,180),(1920,1080)]:
        cube=Orbit(lib,(width,height))
        for yaw in angles:
            for name,mask in zip(('primary','cubemap'),cube.history(15-yaw)):
                w.writerow([width,height,yaw,name,*rates(mask)])
            f.flush()
with (directory/'separation-sweep.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['model','yaw','separation','frame_success','marked_face_success'])
    for name,mesh,pose,sign,face,group in [('Cube',CUBE,15,-1,5,2),('Star',star_mesh(),15,-1,STAR_FACE,3),('U-channel',channel_mesh(),-TANGENT_YAW,1,4,2)]:
        case=Orbit(lib,(1920,1080),mesh,pose,face,group)
        for yaw in (5,15,30,45):
            for gap in np.arange(0,2.01,.25):
                mask,_=case.history(pose+sign*yaw,cubemap=False,gap=gap)
                w.writerow([name,yaw,gap,100*np.mean((mask&8)>0),100*np.mean((mask[case.target]&8)>0)])
            f.flush()
with (directory/'jitter-angle-sweep.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['yaw','fixed_center','fixed_jitter','moving_center','moving_jitter'])
    for yaw in angles:
        vals=[]
        for moving in (False,True):
            centered=[];jittered=[]
            for age,phase in enumerate(PHASES):
                pose=15-yaw-(age if moving else 0)
                if moving or age==0:
                    centered.append(cube.history(pose,cubemap=False)[0])
                jittered.append(cube.history(pose,phase,cubemap=False)[0])
            vals.extend(rates(np.bitwise_or.reduce(m))[0] for m in (centered,jittered))
        w.writerow([yaw,*vals]);f.flush()
