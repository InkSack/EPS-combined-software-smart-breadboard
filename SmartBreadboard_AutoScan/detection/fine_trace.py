"""Second-stage source-resolution refinement of selected coarse lead paths."""
import cv2
import numpy as np
from board_registration import project
from lead_trace import remap

def refine(mapper,e,gray):
    path=e.get('path',[])
    if len(path)<3:return
    H=mapper.reg.H;uv=project(np.linalg.inv(H),path)
    arcs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(uv,axis=0),axis=1))]
    if arcs[-1]<.23:return
    t=np.linspace(0,arcs[-1],max(5,int(arcs[-1]/.033)+1))
    z=np.column_stack([np.interp(t,arcs,uv[:,i]) for i in range(2)])
    diff=np.gradient(z,axis=0);d=diff/np.maximum(np.linalg.norm(diff,axis=1,keepdims=True),1e-6)
    n=np.column_stack([-d[:,1],d[:,0]])
    offsets=np.linspace(-.16,.16,9)
    q=z[:,None,:]+n[:,None,:]*offsets[None,:,None]
    def read(p):
        a=project(H,p.reshape(-1,2)).reshape(p.shape)
        return remap(gray,a)
    mid=read(q);E=np.zeros_like(mid)
    for w in (.07,.11,.17,.23):
        l=read(q-n[:,None,:]*w);r=read(q+n[:,None,:]*w)
        E=np.maximum(E,np.maximum(np.minimum(l-mid,r-mid),np.minimum(mid-l,mid-r)))
    E=np.clip(E/27,0,1)
    ds=mapper.tree.query(q.reshape(-1,2))[0].reshape(q.shape[:2])
    good=ds>.23
    cost=np.where(good,E,.20)-.11*(offsets[None,:]/.16)**2
    dp=cost[0].copy();back=[]
    for i in range(1,len(t)):
        v=[]
        for k in (-1,0,1):
            a=np.full(len(offsets),-1e6)
            if k<0:a[:-1]=dp[1:]
            elif k>0:a[1:]=dp[:-1]
            else:a[:]=dp
            v.append(a-.12*abs(k))
        v=np.stack(v);j=np.argmax(v,axis=0);back.append(j-1)
        dp=v[j,np.arange(len(offsets))]+cost[i]
    j=int(np.argmax(dp));ids=[j]
    for a in reversed(back):j=int(np.clip(j-a[j],0,len(offsets)-1));ids.append(j)
    ids=np.array(ids[::-1]);ii=np.arange(len(t));valid=good[ii,ids]
    if valid.sum()<4:return
    values=E[ii,ids];support=float(np.mean(values[valid]>.28))
    e['source_detail_support']=support;e['source_detail_score']=float(np.mean(values[valid]))
    e['path']=project(H,q[ii,ids]).round(2).tolist()
    e['path_support']=(valid & (values>.28)).tolist()
    e['trace_version']='V16.2 adaptive corridor + original pixel refinement'
