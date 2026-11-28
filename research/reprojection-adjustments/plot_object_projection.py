"""Render measured 3D residuals for all methods on a shared scale.
Arguments: prepared star, cube and channel, object result directory, output directory.
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matched_projection import METHODS, FIGURE_METHODS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reprojection_benchmark import STAR_FACE

star,cube,channel,results,output=map(Path,sys.argv[1:])
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",35)
small=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",29)
bold=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",35)
palette=np.array([[32,33,107],[29,93,167],[27,172,183],[123,212,147],[246,223,82],[245,136,49],[201,46,35]])
def colors(values,delta):
    if delta:
        level=np.clip((np.log10(np.maximum(np.abs(values),1e-7))+7)/6,0,1)
        ends=np.where(values[:,None]<0,[16,119,140],[177,57,34])
        return (243+(ends-243)*level[:,None]).astype('uint8')
    level=np.clip(np.log10(np.maximum(values,1e-6))+6,0,6)
    return np.column_stack([np.interp(level,np.arange(7),p) for p in palette.T]).astype('uint8')

def render(yaw,delta,path):
    rows=[('Cube','Cube',cube),('Star','Star',star),('Star facet','Star',star),('U-channel','U-channel',channel)]
    left,col,row=174,325,268
    im=Image.new('RGB',(left+len(FIGURE_METHODS)*col,105+len(rows)*row+145),'white')
    d=ImageDraw.Draw(im)
    for column,(_,label) in enumerate(FIGURE_METHODS):
        d.multiline_text((left+(column+.5)*col,44),label,anchor='mm',align='center',font=bold,fill='#172436')
    for i,(label,shape,source) in enumerate(rows):
        m=np.load(source/'meta.npz')
        mask=(m['ids']//3==STAR_FACE) if label=='Star facet' else np.ones(len(m['ids']),bool)
        x,y=m['cx'][mask],m['cy'][mask];x=x-x.min();y=y-y.min()
        def load(k):
            a=np.fromfile(results/shape/f'result-{yaw}-{k}',np.float32).reshape(-1,8)[mask]
            return a[:,5]/a[:,7], a[:,5]<1e25
        ref,refvalid=load(METHODS.index("Bilinear"));top=90+i*row
        d.text((8,top+105),label,font=font,fill='#172436')
        for column,(k,_) in enumerate(FIGURE_METHODS):
            value,valid=load(k)
            rgb=colors(value-ref if delta else value,delta)
            rgb[~(valid&refvalid) if delta else ~valid]=[12,12,12]
            tile=np.full((y.max()+1,x.max()+1,3),255,np.uint8);tile[y,x]=rgb
            tile=Image.fromarray(tile);tile.thumbnail((col-16,row-42),Image.Resampling.LANCZOS)
            mid=int(left+(column+.5)*col)
            im.paste(tile,(mid-tile.width//2,top+(row-42-tile.height)//2))
            if not delta:d.text((mid,top+row-37),f'{100*np.mean(valid&(value<=1)):.3f}%',font=small,anchor='mt',fill='#192532')
    bottom=102+len(rows)*row
    if delta:
        d.text((left,bottom),'Change in 3D error from unadjusted bilinear (pixel widths)',font=font,fill='black')
        x=left
        for val,label in [(-.1,'−0.1'),(-.0001,'−0.0001'),(0,'±1e-7'),(.0001,'+0.0001'),(.1,'+0.1')]:
            d.rectangle((x,bottom+64,x+48,bottom+99),fill=tuple(colors(np.array([val]),True)[0]))
            d.text((x+54,bottom+63),label,font=small,fill='black');x+=238
    else:
        d.text((left,bottom),'3D distance error in current pixel widths',font=font,fill='black')
        x=left
        for color,label in zip(palette,['≤1e-6','1e-5','1e-4','1e-3','1e-2','1e-1','≥1']):
            d.rectangle((x,bottom+63,x+54,bottom+99),fill=tuple(color));d.text((x+61,bottom+60),label,font=small,fill='black');x+=161
    x=left+1190;d.rectangle((x,bottom+64,x+44,bottom+99),fill='black')
    d.text((x+51,bottom+60),'unpaired' if delta else 'no match',font=small,fill='black')
    im.save(output/path)
render(30,False,'layer-local-errors.png')
render(30,True,'layer-local-differences.png')


