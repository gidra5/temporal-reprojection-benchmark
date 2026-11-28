"""Make translation error maps from translation_projection.py scratch results."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matched_projection import METHODS, FIGURE_METHODS

work,output=map(Path,sys.argv[1:3])
stationary = sys.argv[3:] == ["--stationary"]
if sys.argv[3:] and not stationary:
    raise ValueError("Expected --stationary")
colors=np.array([[32,33,107],[29,93,167],[27,172,183],[123,212,147],[246,223,82],[245,136,49],[201,46,35]])
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',32)
bold=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',35)
models=['Cube','Star','U-channel']
for panel in (['relative'] if stationary else ['world','relative']):
    canvas=Image.new('RGB',(1770,1010),'white')
    d=ImageDraw.Draw(canvas)
    columns=FIGURE_METHODS if stationary else list(enumerate(METHODS))
    spacing=1600/len(columns)
    for col,(_,label) in enumerate(columns):
        d.multiline_text((160+(col+.5)*spacing,39),label,anchor='mm',align='center',font=bold,fill='#172436')
    rows=[(model,panel,1024 if panel=='world' else 0,model) for model in models]
    for row,(name,coord,offset,rowlabel) in enumerate(rows):
        mask=np.load(work/(name+'-mask.npz'))['mask']
        y,x=np.where(mask);x-=x.min();y-=y.min()
        top=79+row*260
        d.text((4,top+86),rowlabel,font=font,fill='#172436')
        for col,(mode,_) in enumerate(columns):
            a=np.load(work/f'{name}-{coord}-{offset}-{mode}.npy')
            valid=np.isfinite(a)
            level=np.clip(np.log10(np.maximum(np.nan_to_num(a),1e-6))+6,0,6)
            rgb=np.column_stack([np.interp(level,np.arange(7),c) for c in colors.T]).astype('u1')
            rgb[~valid]=12
            tile=np.full((y.max()+1,x.max()+1,3),255,np.uint8);tile[y,x]=rgb
            im=Image.fromarray(tile);im.thumbnail((int(spacing-10),181 if stationary else 200),Image.Resampling.LANCZOS)
            mid=round(160+(col+.5)*spacing)
            canvas.paste(im,(mid-im.width//2,top+((181 if stationary else 200)-im.height)//2))
            stat=f'{a[valid].mean(dtype=float):.4g}' if stationary else f'{100*np.mean(valid&(a<=1)):.3f}%'
            d.text((mid,top+(184 if stationary else 204)),stat,anchor='mt',font=font,fill='#172436')
            if stationary:
                d.text((mid,top+218),f'{100*np.mean(a==0):.2f}% exact',anchor='mt',font=font,fill='#172436')
    legend=860
    d.text((158,legend),'3D distance error in current pixel widths',font=bold,fill='#172436')
    for i,(color,label) in enumerate(zip([*colors,[12]*3],['≤1e-6','1e-5','1e-4','1e-3','1e-2','1e-1','≥1','no match'])):
        left=158+i*191
        d.rectangle((left,legend+73,left+42,legend+110),fill=tuple(color))
        d.text((left+49,legend+71),label,font=font,fill='#172436')
    canvas.save(output/('stationary-models.png' if stationary else f'translation-{panel}.png'))
