import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('research').resolve()))
import reprojection_benchmark as b
out=Path(__file__).parent
w,h=1920,1080
v,tr=(b.VERTICES,b.TRIANGLES);v=v.astype(float);ntri=len(tr);verts=np.vstack((v,b.VERTICES*[6,2,6]));tris=list(tr)+[(np.asarray(t)[::-1]+len(v)).tolist() for t in b.TRIANGLES]
a,bb,c=verts[np.array(tris)].transpose(1,0,2);norm=np.cross(bb-a,c-a);norm/=np.linalg.norm(norm,axis=1)[:,None]
np.column_stack((norm,np.zeros(len(tris)))).astype('f4').tofile(out/'norm')
meta={}
for yaw in [0,1,30]:
 pose=15-yaw;o,f,r=b.camera(pose)
 ids,pos=b.trace_layers((w,h),pose,verts,tris,3,layer_points=True)
 # Crop a generous history region around the star; all rays also see the enclosing room.
 yy,xx=np.where((ids[0]>=0)&(ids[0]<ntri));x0,x1=xx.min()-64,xx.max()+65;y0,y1=yy.min()-64,yy.max()+65
 region=np.s_[:,y0:y1,x0:x1]; p=pos[region];dist=np.linalg.norm(p-o,axis=-1)
 ids[region].astype('i4').tofile(out/f'id{yaw}')
 np.concatenate((p,dist[...,None]),axis=-1).astype('f4').tofile(out/f'p{yaw}')
 if yaw==0:
    cy,cx=np.where(ids[0]<ntri);hits=pos[0,cy,cx]
    targetid=ids[0,cy,cx].astype('i4')
    np.column_stack((hits,targetid.view('f4'))).astype('f4').tofile(out/'current')
    np.column_stack((cx,cy)).astype('u4').tofile(out/'xy')
    np.savez(out/'meta.npz',cx=cx,cy=cy,ids=targetid,xyz=hits)
    meta['count']=len(cx)
 # clip transform maps pixel centers to integer coordinates
 mat=np.eye(4);mat[:3,:3]=np.array([r,[0,1,0],f]);mat[:3,3]=-mat[:3,:3]@o
 fr=np.array([[w/2,0,(w-1)/2],[0,-w/2,(h-1)/2],[0,0,1],[0,0,1]])
 meta[str(yaw)]=dict(x=int(x0),y=int(y0),w=int(x1-x0),h=int(y1-y0),mat=mat.T.tolist(),fr=fr.T.tolist())
 (out/'meta.json').write_text(json.dumps(meta));print(yaw,meta['count'],flush=True)
