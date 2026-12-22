"""Generate editable TikZ charts from the numerical time series."""
from pathlib import Path
import numpy as np
def read(name):
    return np.genfromtxt(name+'_base.csv',delimiter=',',skip_header=1)
ref=read('reference'); stat=read('stat')
def panel(name,xt,yt,curves,height,mark=None):
    w=15.30
    x=lambda v:w*(v-xt[0])/(xt[-1]-xt[0])
    y=lambda v:height*(v-yt[0])/(yt[-1]-yt[0])
    txt=[r'\begin{LTR}\centering\begin{tikzpicture}[font=\footnotesize]']
    txt.append(r'\fill[wash] (0,0) rectangle (%s,%s);'%(w,height))
    for v in xt:
        txt.append(r'\draw[gridc,line width=.27pt,densely dotted] (%.4f,0) -- (%.4f,%s);'%(x(v),x(v),height))
        txt.append(r'\node[below,muted] at (%.4f,0) {$%s$};'%(x(v),v))
    for v in yt:
        col='sea!65' if v==0 else 'gridc'
        txt.append(r'\draw[%s,line width=.36pt] (0,%.4f) -- (%s,%.4f);'%(col,y(v),w,y(v)))
        txt.append(r'\node[left,muted] at (0,%.4f) {$%s$};'%(y(v),v))
    if mark:
        for vx,vy,color in mark:
            txt.append(r'\draw[%s,dotted,line width=.65pt] (%.4f,0)--(%.4f,%.4f);'%(color,x(vx),x(vx),y(vy)))
    for a,b,col in curves:
        pts=' '.join('(%.4f,%.4f)'%(x(i),y(j)) for i,j in zip(a,b) if np.isfinite(j) and xt[0]<=i<=xt[-1])
        txt.append(r'\draw[line width=1.55pt,line join=round,%s] plot coordinates {%s};'%(col,pts))
    if mark:
        for vx,vy,color in mark:
            txt.append(r'\filldraw[fill=%s,draw=white,line width=.85pt] (%.4f,%.4f) circle (3pt);'%(color,x(vx),y(vy)))
    if name=='depthplot':
        txt.append(r'\node[anchor=south,fill=deep,text=white,inner sep=4pt] at (%.3f,%.3f) {$145.3\ \mathrm{min}$};'%(x(145.26),y(15.10)+.34))
    txt.append(r'\end{tikzpicture}\par\end{LTR}')
    Path(name+'.tex').write_text('\n'.join(txt))
panel('massplot',range(0,181,30),range(0,121,30),[(ref[:,0],ref[:,1],'sea'),(stat[:,0],stat[:,1],'rust,dashed')],3.1,[(145.26,4.08,'sea'),(123.13,4.1,'rust')])
panel('tempplot',range(0,361,60),range(0,26,5),[(ref[:,0],ref[:,7],'sea'),(stat[:,0],stat[:,7],'rust,dashed')],3.45,[(176.725,18.36,'sea'),(150,16.16,'rust')])
panel('depthplot',range(0,181,30),range(0,51,10),[(ref[:,0],ref[:,4],'sea'),(ref[:,0],ref[:,3]*.918871,'rust,dashed')],5.15,[(145.26,15.10,'ink')])
panel('masschange',range(0,13,2),[-10,-8,-6,-4,-2,0,2,4],[(ref[:,0]/60,ref[:,10],'sea'),(stat[:,0]/60,stat[:,10],'rust,dashed')],3.75)
