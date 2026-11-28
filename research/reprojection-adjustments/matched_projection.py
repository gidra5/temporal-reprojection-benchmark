"""Shared FP32 projection variants for the cube and origin controls."""
from pathlib import Path
import numpy as np

METHODS = ["Bilinear", "Identity", "Jacobian", "Fixed point", "Frustum planes"]

STANDALONE = ["Jacobian only", "Fixed point only"]

# Shader mode and figure heading. Place both standalone refinements beside the direct baseline.
FIGURE_METHODS = [(0, "Direct"), (5, "Jacobian\nonly"), (6, "Fixed point\nonly"),
                  (1, "Identity\nonly"), (4, "Frustum\nplanes")]

def planes(eye, forward, right, width, height):
    up = np.cross(right, forward)
    ky = height / width
    normals = np.array([forward+right, forward-right, ky*forward-up, ky*forward+up])
    normals /= np.linalg.norm(normals, axis=1)[:,None]
    return dict(eye=np.asarray(eye).tolist(), planes=np.column_stack((normals,np.zeros(4))).tolist())

def measurement_shader(harness, square, encoded_light=False):
    shader=Path(__file__).with_name("layer_local.wgsl").read_text()
    signal="select(0.,1.,(ids[j]&65536)!=0)" if encoded_light else "select(0.,1.,hist[j].y>.35)"
    return shader.replace("FACE_CENTER","fr[2].y=959.5;" if square else "").replace("LIGHT_SIGNAL",signal)

def upload_planes(html):
    return html.replace("f.set(v.fr.flat(),64)", "f.set(v.eye,16); f.set(v.planes.flat(),48); f.set(v.fr.flat(),64)")
