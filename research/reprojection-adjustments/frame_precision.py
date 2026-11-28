"""Run the primary-view star precision comparison from the assembled bilinear identity harness, from the repository root."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

from precision_controls import LABELS

def frame_shader(harness):
    prefix=(harness/"shader").read_text().split("struct Setup {")[0]
    shader=Path(__file__).with_name("precision_measurement.wgsl").read_text()
    shader=shader.replace("vec2f(s.rect.xy)) && all(uv<vec2f(s.rect.xy+s.rect.zw-1))","vec2f(s.rect.xy)-0.5) && all(uv<vec2f(s.rect.xy+s.rect.zw)-0.5)")
    shader=shader.replace("if alt.d<best.d", "if inside(uv) && alt.d<best.d")
    shader=shader.replace("var nearest=1e30;", "var bestLight=0.; var layerMask=0u; var nearest=1e30;")
    shader=shader.replace("var safe=true;", "var safe=true; var weightedLight=0.;")
    shader=shader.replace("if ids[j]==id && hist[j].w>0", "if all(b+vec2i(x,y)>=s.rect.xy) && all(b+vec2i(x,y)<s.rect.xy+s.rect.zw) && ids[j]==id && hist[j].w>0")
    shader=shader.replace("weightedPosition+=h*", "weightedLight+=h*shade(hist[j].xyz); weightedPosition+=h*")
    old="reconstruction=min(reconstruction,distance(select(weightedPosition/sumWeight,sampleP(best.uv),safe),p));"
    shader=shader.replace(old,"let err=distance(select(weightedPosition/sumWeight,sampleP(best.uv),safe),p); if err<reconstruction { reconstruction=err; bestLight=weightedLight/sumWeight; } if err<=radius {layerMask |= 1u<<u32(layer);}")
    shader=shader.replace("raw,interpolated,nearest,reconstruction","layerMask,interpolated,bestLight,reconstruction")
    return prefix+shader


if __name__=="__main__":
    harness, work, output = map(Path, sys.argv[1:])
    work.mkdir(parents=True, exist_ok=True)
    prepare = (harness/"prepare.py").read_text()
    start = prepare.index(" yy,xx=")
    prepare = prepare[:start]+" x0,x1,y0,y1=0,w,0,h\n"+prepare[prepare.index(" region=",start):]
    prepare = prepare.replace("np.where(ids[0]<ntri)", "np.where(ids[0]>=0)")
    (work/"prepare.py").write_text(prepare)
    subprocess.run([sys.executable,str(work/"prepare.py")],check=True)
    targets=np.fromfile(work/"current",np.float32).reshape(-1,4)
    assert len(targets)==1920*1080
    (work/"shader").write_text(frame_shader(harness))
    html=(harness/"index.html").read_text().replace("for(let mode=0;mode<11;mode++)","for(const mode of (yaw===0?[0,7,11]:yaw===1?[7]:[3,4,5,7]))")
    (work/"index.html").write_text(html)
    (work/"run.py").write_text((harness/"run.py").read_text().replace("|10)", "|1[0-3])"))
    subprocess.run([sys.executable,str(work/"run.py")],check=True)
    truth=np.load(work/"meta.npz")["xyz"][:,1]>.35
    with output.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["yaw","method","pixels","success_pct","distance_mae_px","accepted_light_mae","missing_pct","over_limit_pct","first_layer_pct","first_two_layers_pct"])
        for yaw,modes in [(0,[0,11,7]),(1,[7]),(30,[3,4,5,7])]:
            for mode in modes:
                a=np.fromfile(work/f"result-{yaw}-{mode}",np.float32).reshape(-1,8)
                valid=a[:,5]<1e25;accepted=a[:,3].view("u4")>0
                masks=a[:,2].view("u4")
                assert len(a)==len(targets) and np.array_equal(accepted,masks!=0)
                w.writerow([yaw,LABELS[mode],len(a),100*accepted.mean(),np.mean(a[valid,5]/a[valid,7],dtype=float),np.mean(np.abs(a[accepted,4]-truth[accepted]),dtype=float),100*(~valid).mean(),100*(valid&~accepted).mean(),100*((masks&1)>0).mean(),100*((masks&3)>0).mean()])

