"""Reproduce the paper's spatially validated orbit and jitter measurements.

Build spatial_history.cpp as a shared library, then run:
python spatial_orbit.py PATH_TO_LIBRARY OUTPUT_DIRECTORY
"""
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
from reprojection_benchmark import (VERTICES, TRIANGLES, STAR_FACE, TANGENT_YAW, camera,
                                    star_mesh, channel_mesh, animated_cube, moving_shadow)

YAW = (1, 13, 14.5, 15, 15.5, 17, 30)
PHASES = ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25))
CUBE = (VERTICES, TRIANGLES)


class Orbit:
    def __init__(self, library, size, mesh=CUBE, pose=15, face=5, group=2):
        self.size = size
        self.fn = library.match_view_gap
        args = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                                               ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
        self.fn.argtypes = args
        self.fn.restype = None
        vertices, triangles = mesh
        v = np.vstack((vertices, VERTICES * [6, 2, 6]))
        tris = list(triangles) + [(np.asarray(t)[::-1]+len(vertices)).tolist() for t in TRIANGLES]
        self.triangles = np.ascontiguousarray(v[tris], dtype=np.float64)
        w,h = size
        self.points = np.empty((h,w,3))
        ids = self.ids = np.empty((h,w), dtype=np.int32)
        basis = np.ascontiguousarray(camera(pose))
        library.first_hits.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        library.first_hits.restype = None
        library.first_hits(w,h,self.triangles.ctypes.data,len(tris),basis.ctypes.data,
                           self.points.ctypes.data,ids.ctypes.data)
        self.target = (ids < len(triangles)) & (ids // group == face)
        self.basis = basis
        self.pose = pose
        eye, forward, _ = camera(pose)
        self.radius = np.ascontiguousarray(2 * ((self.points-eye) @ forward) / size[0])

    def history(self, previous, phase=(0, 0), cubemap=True, gap=1.0):
        w,h = self.size
        eye,f,r = camera(previous)
        up = np.cross(r,f)
        draws = [(f,r,w,h)]
        if cubemap:
            # A square primary already coincides with the front cubemap face.
            if w != h:
                draws.append((f,r,w,w))
            draws.extend((a,b,w,w) for a,b in ((r,-f),(-r,f),(-f,-r),(up,r),(-up,r)))
        mask = np.zeros((h,w), dtype=np.uint8)
        for index,(forward,right,hw,hh) in enumerate(draws):
            basis = np.ascontiguousarray([eye,forward,right])
            self.fn(w,h,hw,hh,self.points.ctypes.data,self.ids.ctypes.data,self.radius.ctypes.data,
                    self.triangles.ctypes.data,len(self.triangles),self.basis.ctypes.data,basis.ctypes.data,*phase,gap,mask.ctypes.data)
            if index == 0:
                primary = mask.copy()
        return primary, mask


def rates(mask):
    return [100 * np.count_nonzero(mask & bit) / mask.size for bit in (1,2,4,8)]


def measure(library, size):
    cube = Orbit(library,size)
    result = {"orbit": {}, "shapes": {}, "jitter": {}}
    for yaw in YAW:
        primary, multi = cube.history(15-yaw)
        result["orbit"][yaw] = [rates(primary), rates(multi)]
    for name,mesh,prev,curr,face,group in (("Cube",CUBE,-15,15,5,2),
            ("Star",star_mesh(),-15,15,STAR_FACE,3),
            ("U-channel",channel_mesh(),45-TANGENT_YAW,-TANGENT_YAW,4,2)):
        case = cube if name=="Cube" else Orbit(library,size,mesh,curr,face,group)
        mask,_ = case.history(prev,cubemap=False)
        result["shapes"][name] = [rates(mask),rates(mask[case.target])]
    # Independent stored samples, identical camera poses and storage in the two arms.
    for yaw in (1,15,30):
        for moving in (False,True):
            controls = []
            jittered = []
            for age,phase in enumerate(PHASES):
                previous = 15-yaw-(age if moving else 0)
                if moving or age==0:
                    control,_ = cube.history(previous,cubemap=False)
                controls.append(control)
                jittered.append(cube.history(previous,phase,cubemap=False)[0])
            result["jitter"][f"{yaw}/{int(moving)}"] = [
                rates(np.bitwise_or.reduce(controls)),rates(np.bitwise_or.reduce(jittered))]
    return result


def checkpoint_trials(library):
    results = {}
    for reversal in (None, 37):
        def offset(i):
            return -30 + (i if reversal is None else reversal - abs(i-reversal))
        total = np.zeros(3, dtype=np.int64)
        for i in range(16,76):
            case = Orbit(library,(1920,1080),pose=offset(i))
            masks = {}
            indices = [i-1,i-2,15*((i-1)//15)]
            for j in set(indices):
                masks[j] = case.history(offset(j),cubemap=False)[0] & 1
            short,second,held = (masks[j] for j in indices)
            total += [np.count_nonzero(m) for m in (short, short|second, short|held)]
        results[str(reversal)] = (total * 100 / (1920*1080*60)).tolist()
    return results


if __name__ == "__main__":
    lib = ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
    out = Path(sys.argv[2])
    for size in ((320,180),(1920,1080)):
        result = measure(lib,size)
        (out / f"spatial-{size[0]}.json").write_text(json.dumps(result,indent=2))
        print(size, result["orbit"][1], result["jitter"]["30/1"],flush=True)
    (out / "spatial-checkpoints.json").write_text(json.dumps(checkpoint_trials(lib)))

    motion = {m: list(animated_cube(m,-15,15,(1920,1080))) for m in ("translation","rotation","bend")}
    lighting = {str(s): list(moving_shadow(*s)) for s in ((0,0),(1,0),(0,1),(1,1))}
    (out / "spatial-motion.json").write_text(json.dumps(motion,indent=2))
    (out / "spatial-lighting.json").write_text(json.dumps(lighting,indent=2))
