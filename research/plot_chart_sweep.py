"""Render the benchmark angle and separation sweeps. Requires Matplotlib and NumPy."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, LogLocator
import numpy as np
from yaw_grid import YAW_DEGREES

data=Path(__file__).resolve().parent/'reprojection-adjustments'
def read(name):
    with (data/name).open() as f:
        return list(csv.DictReader(f))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':7.6,
    'axes.labelsize':7,'legend.fontsize':6.5,'axes.linewidth':.6,'xtick.labelsize':6.5,
    'ytick.labelsize':6.5,'axes.spines.top':False,'axes.spines.right':False,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2,'ytick.major.pad':2})
colors=['#1a5188','#b24711','#16816a','#903e75','#403c3b']
markers=['o','s','^','D','x']
styles=['-','--','-.',':','-']
def line(ax,x,y,j,label):
    ax.plot(x,y,styles[j],color=colors[j],label=label,lw=.95,marker=markers[j],
            ms=2.7,mew=.65,mfc='white',markevery=(j%len(x),max(4,len(x)//4)))
def axes(ax,kind='yaw'):
    ax.grid(axis='y',color='#dfdfdf',lw=.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if kind=='yaw':
        ax.set_xlim(-.3,30.3);ax.set_xticks([0,10,20,30])
    else:
        ax.set_xlim(-.02,2.02);ax.set_xticks([0,1,2])
def finish(fig,ax,name,ncols,bottom,*,close=True):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',frameon=False,ncol=ncols,columnspacing=.8,
               handlelength=2.0,handletextpad=.35,bbox_to_anchor=(.5,0))
    fig.subplots_adjust(left=.155,right=.97,top=.91,bottom=bottom,wspace=.40,hspace=.45)
    fig.savefig(data/name,dpi=420,pad_inches=.015,bbox_inches='tight')
    if close:plt.close(fig)
def col(rows,k):return np.array([float(r[k]) for r in rows])
methods=['Bilinear','Jacobian only','Fixed point only','Identity','Frustum planes']
labels=['Direct','Jacobian only','Fixed point only','Identity only','Frustum planes']
precision=read('cube-angle-sweep.csv')
expected=set(YAW_DEGREES)
for method in methods:
    assert {float(r['yaw']) for r in precision if r['method']==method}==expected
fig,grid=plt.subplots(2,2,figsize=(3.46,2.78),sharex=True)
for ix,(key,title,scale) in enumerate([('distance_mae_px','Distance MAE (pixel widths)',1),('accepted_light_mae','Light MAE (×10⁻³)',1000)]):
    top,detail=grid[:,ix]
    top.set_title(title)
    top.ticklabel_format(axis='y',useOffset=False)
    for j,m in enumerate(methods):
        rs=[r for r in precision if r['method']==m]
        x=col(rs,'yaw');v=col(rs,key)
        if j==0:base=v
        line(top,x,v*scale,j,labels[j])
        line(detail,x,(v-base)*(1e5 if ix==0 else 1e8),j,m)
    for ax in [top,detail]:axes(ax)
    top.set_yscale('log');top.yaxis.set_major_locator(LogLocator(base=10,numticks=5));top.minorticks_off()
    detail.set_title('Δ from direct (×10⁻⁵)' if ix==0 else 'Δ from direct (×10⁻⁸)')
    if key=='accepted_light_mae':
        # Zoom only this difference panel; the full data remain in the upper plot.
        detail.set_ylim(-1.5,1.25)
        detail.set_yticks([-1,0,1])
        for curve in list(detail.lines):
            y=curve.get_ydata();x=curve.get_xdata()
            for off,edge,marker in [(y>1.25,1.24,'^'),(y<-1.5,-1.49,'v')]:
                detail.scatter(x[off],np.full(off.sum(),edge),marker=marker,s=9,
                               color=curve.get_color(),clip_on=False,zorder=4)
    detail.set_xlabel('Camera yaw (°)')
finish(fig,grid[0,0],'chart-precision.png',3,.265,close=False)
# Show all tenths of a degree around tangency at a readable horizontal scale.
for ax in grid.flat:
    ax.set_xlim(14,16)
    ax.set_xticks([14,14.5,15,15.5,16])
    for curve in ax.lines:
        curve.set_markevery(1)
fig.savefig(data/'chart-precision-tangency.png',dpi=420,pad_inches=.015,bbox_inches='tight')
plt.close(fig)

coverage=read('coverage-angle-sweep.csv')
fig,grid=plt.subplots(2,2,figsize=(3.46,2.70),sharex=True,sharey=True)
for i,(width,height) in enumerate([(1920,1080),(320,180)]):
    for j,view in enumerate(['primary','cubemap']):
        ax=grid[i,j];rs=[r for r in coverage if int(r['width'])==width and r['view']==view]
        ax.set_title(f'{width} × {height} '+('primary' if j==0 else 'cubemap'))
        for k,(field,label) in enumerate(zip(['one','two','three','two_gap'],['1 layer','2 layers','3 layers','2 layers + gap'])):
            line(ax,col(rs,'yaw'),col(rs,field),k,label)
        axes(ax);ax.set_ylim(46,102);ax.set_yticks([50,75,100])
        if j==0:ax.set_ylabel('Success (%)')
        if i==1:ax.set_xlabel('Camera yaw (°)')
finish(fig,grid[0,0],'chart-coverage.png',2,.24)

sep=read('separation-sweep.csv')
fig,grid=plt.subplots(3,2,figsize=(3.46,3.1),sharex=True,sharey=True)
for i,model in enumerate(['Cube','Star','U-channel']):
    for j,key in enumerate(['frame_success','marked_face_success']):
        ax=grid[i,j]
        if i==0:ax.set_title(['Whole frame','Marked face'][j])
        if j==0:ax.set_ylabel(model+'\nSuccess (%)')
        for k,yaw in enumerate((5,15,30,45)):
            rs=[r for r in sep if r['model']==model and int(r['yaw'])==yaw]
            line(ax,col(rs,'separation'),col(rs,key),k,f'{yaw}°')
        axes(ax,'gap');ax.set_ylim(-3,104);ax.set_yticks([0,50,100])
        if i==2:ax.set_xlabel('Depth gap (scene units)')
finish(fig,grid[0,0],'chart-separation.png',4,.16)

jit=read('jitter-angle-sweep.csv')
fig,(ax,diff)=plt.subplots(1,2,figsize=(3.46,1.65))
x=col(jit,'yaw')
for i,(key,label) in enumerate(zip(['fixed_center','fixed_jitter','moving_center','moving_jitter'],['Fixed, center','Fixed, jitter','Moving, center','Moving, jitter'])):
    line(ax,x,col(jit,key),i,label)
for i,key in [(1,'fixed'),(3,'moving')]:
    line(diff,x,col(jit,key+'_jitter')-col(jit,key+'_center'),i,key)
ax.set_title('Whole-frame success (%)');diff.set_title('Jitter gain (pp)')
for a in (ax,diff):axes(a);a.set_xlabel('Newest-frame yaw (°)')
finish(fig,ax,'chart-jitter.png',2,.39)
