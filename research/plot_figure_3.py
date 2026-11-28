import numpy as np, csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import AsinhNorm
from matplotlib.ticker import FixedLocator,FixedFormatter
src=Path('research/reprojection-adjustments')
out=Path('regenerated');out.mkdir(exist_ok=True)
rows=list(csv.DictReader((src/'cube-angle-sweep.csv').open()))
methods=['Bilinear','Jacobian only','Fixed point only','Identity','Frustum planes']
names=['Direct','Jacobian','Fixed point','Identity','Frustum']
colors=['#303538','#2669a7','#d07a18','#14836f','#925283']
marks=['o','s','^','D','x']
rs=[sorted([r for r in rows if r['method']==m],key=lambda r:float(r['yaw'])) for m in methods]
x=np.array([float(r['yaw']) for r in rs[0]])
assert all(np.array_equal(x,[float(r['yaw']) for r in s]) for s in rs)
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#777','axes.linewidth':.6,'xtick.major.size':3,'ytick.major.size':3,'axes.titlesize':10})
for variant,name in enumerate(['A-raw-points','B-angle-bands','C-error-maps']):
 if variant!=2:continue
 name='Fig-3'
 fig,g=plt.subplots(2,2,figsize=(8.3,4.7),gridspec_kw={'hspace':.65,'wspace':.34})
 fig.subplots_adjust(left=.105,right=.977,top=.94,bottom=.23)
 for k,(key,scale,delta_scale,unit) in enumerate([('distance_mae_px',1,1e5,'pixel widths'),('accepted_light_mae',1000,1e8,'intensity')]):
  a,b=g[:,k]
  y=np.array([[float(r[key]) for r in s] for s in rs]);d=(y-y[0])*delta_scale
  for j in range(5):
   a.plot(x,y[j]*scale,color=colors[j],lw=.85,marker=marks[j],ms=2.8,markevery=(j*2,18),mfc='white',mew=.55)
  a.set_title(['Distance MAE (pixel widths)','Light MAE (×10⁻³)'][k])
  if k==0 and variant:
   a.set_yscale('log');a.set_yticks([.0001,.01,1],['0.0001','0.01','1']);a.minorticks_off()
   a.set_ylabel('Log scale',fontsize=8)
  elif k==1:
   assert np.all(y[:,0]>0) and np.all(y[:,0]<1e-7)
   assert np.all((y[:,1:]*1e4>2.8)&(y[:,1:]*1e4<4.1))
   for j,line in enumerate(a.lines):
    line.set_data(x[1:],y[j,1:]*1e4)
   a.set_yscale('log');a.set_ylim(2.8,4.1);a.set_yticks([2.9,3.2,3.6,4.0],['2.9','3.2','3.6','4.0']);a.minorticks_off()
   a.set_title('Light MAE (×10⁻⁴ intensity)');a.set_ylabel('Log scale',fontsize=8)
   a.annotate('',xy=(0,2.81),xytext=(0,2.99),arrowprops=dict(arrowstyle='-|>',lw=.9,color='#333',shrinkA=0,shrinkB=0))
   a.text(.75,2.825,'0° below scale',fontsize=7,va='bottom')
  else:a.set_ylim(bottom=0);a.set_yticks([0,1,2,3] if not k else [0,.1,.2,.3,.4])
  a.set_xlabel('Camera yaw (°)');a.set_xlim(-.4,30.4);a.set_xticks([0,5,10,15,20,25,30]);a.grid(axis='y',alpha=.2)
  b.set_title(['Distance Δ (×10⁻⁵ pixel widths)','Light Δ (×10⁻⁸ intensity)'][k])
  if variant<2:
   b.axhline(0,c='#888',lw=.65);b.grid(axis='y',alpha=.18)
   if k:
    b.set_yscale('asinh',linear_width=.5);ticks=[-4,-1,0,1,5,100];b.set_yticks(ticks,[str(v).replace('-','−') for v in ticks]);b.minorticks_off()
   if variant==0:
    for j in range(1,5):b.scatter(x,d[j],s=9,marker=marks[j],color=colors[j],alpha=.8,linewidths=.8)
    b.set_xlim(-.4,30.4);b.set_xticks([0,5,10,15,20,25,30]);b.set_xlabel('Camera yaw (°)')
   else:
    bins=[x==0,(x>0)&(x<14),(x>=14)&(x<=16),x>16]
    for j in range(1,5):
     for h,mask in enumerate(bins):
      v=d[j,mask];q=h+(j-2.5)*.145
      b.vlines(q,v.min(),v.max(),color=colors[j],lw=1.5);b.scatter(q,np.median(v),s=17,marker=marks[j],color=colors[j],zorder=4)
    b.set_xticks(range(4),['0','0 < θ < 14','14–16','16 < θ ≤ 30'],fontsize=7.3);b.set_xlim(-.45,3.45);b.set_xlabel('Camera yaw band (°)')
  else:
   dense=np.unique(np.r_[np.linspace(x[0],x[-1],3001),x])
   smooth=np.array([np.interp(dense,x,row) for row in d[1:]])
   assert np.array_equal(smooth[:,np.searchsorted(dense,x)],d[1:])
   edges=np.r_[dense[0],(dense[:-1]+dense[1:])/2,dense[-1]]
   lim=[13,117][k];norm=mpl.colors.SymLogNorm(linthresh=[.01,.001][k],base=10,vmin=-lim,vmax=lim)
   im=b.pcolormesh(edges,np.arange(5)-.5,smooth,cmap='RdBu_r',norm=norm,shading='flat',rasterized=True)
   b.set_xlim(x[0],x[-1]);b.set_yticks(range(4),names[1:],fontsize=8);b.invert_yaxis();b.set_xticks([0,5,10,15,20,25,30]);b.set_xlabel('Camera yaw (°)')
   cb=fig.colorbar(im,ax=b,location='bottom',pad=.38,aspect=40,fraction=.09)
   ticks=[-10,-.1,0,.1,10] if not k else [-100,-.1,0,.1,100];cb.set_ticks(ticks,labels=[str(v).replace('-','−') for v in ticks]);cb.ax.minorticks_off();cb.ax.tick_params(labelsize=7)
   pos=b.get_position()
   b.set_position([pos.x0,pos.y0,pos.width*.79,pos.height])
   avg=fig.add_axes([pos.x0+pos.width*.815,pos.y0,pos.width*.185,pos.height])
   means=np.sum((d[1:,1:]+d[1:,:-1])*.5*np.diff(x),axis=1)/(x[-1]-x[0])
   avg.imshow(means[:,None],norm=norm,cmap=im.cmap,aspect='auto',interpolation='nearest')
   avg.set_title('Mean Δ',fontsize=8,pad=5)
   avg.set_axis_off()
   for j,v in enumerate(means):
    rgb=im.cmap(norm(v))[:3]
    lum=sum(c*z for c,z in zip([.2126,.7152,.0722],[((u+.055)/1.055)**2.4 if u>.04045 else u/12.92 for u in rgb]))
    avg.text(0,j,format(v,'+.2g').replace('-','−'),color='white' if lum<.179 else 'black',ha='center',va='center',fontsize=7.2)
   print(k,means)
 handles=[Line2D([],[],color=c,marker=m,ms=4,lw=1) for c,m in zip(colors,marks)]
 fig.legend(handles,names,ncol=5,loc='lower center',bbox_to_anchor=(.5,.068),frameon=False,columnspacing=1.35,handlelength=1.4)
 fig.text(.5,.045,['Dots show every measured difference from direct. The light Δ axis expands values near zero.','Markers show the median measured difference from direct. Bars span the full range in each band.','Mean Δ averages the interpolated difference from direct over 0–30°. Blue indicates lower error and red indicates higher error.'][variant],ha='center',fontsize=8)
 fig.savefig(out/(name+'.png'),dpi=240,facecolor='white');plt.close(fig)
