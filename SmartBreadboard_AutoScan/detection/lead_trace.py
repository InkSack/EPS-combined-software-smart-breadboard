"""V16.1 image-guided lead centreline search and learned endpoint features.

Coordinates and ranges are in breadboard hole pitches (2.54 mm). The numerical
rank is an evidence score, not electrical proof or a calibrated probability.
"""
import cv2
import numpy as np
from pathlib import Path
import json

FEATURES=('ridge_mean','ridge_support','head','tail','continuation','gap','bend','axis_align','start_offset','endpoint_offset','longest_weak','residual_mean','metal_tail','kind_axial','kind_dip','periodic_support','periodic_continuation','hole_novelty')

def remap(im,pts):
    sh=pts.shape[:-1]
    q=np.asarray(pts,np.float32).reshape(-1,2)
    # OpenCV remap has a 32767-sized dimension limit. Most corridors <3000 samples.
    return cv2.remap(im,q[:,0].reshape(-1,1),q[:,1].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(sh)

def oriented_axis(poly):
    edges=np.roll(poly,-1,axis=0)-poly
    lens=np.linalg.norm(edges,axis=1);i=int(np.argmax(lens));axis=edges[i]/max(lens[i],1e-8)
    pts=(poly-poly.mean(0))@axis
    return axis,float(np.max(np.abs(pts))),float(min(lens))

def closest_boundary(poly,p):
    points=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        e=b-a;x=np.clip(np.dot(p-a,e)/max(np.dot(e,e),1e-9),0,1);points.append(a+x*e)
    return min(points,key=lambda q:np.linalg.norm(q-p))

def weak_run(good):
    longest=run=0
    for q in good:
        run=0 if q else run+1;longest=max(longest,run)
    return longest/max(1,len(good))

class LeadTracer:
    def __init__(self,mapper):
        self.m=mapper;self.s=mapper.scale;self.pad=mapper.pad
        self.gray=mapper.gray.astype(np.float32);self.rgb=mapper.rgb.astype(np.float32)
        self.xy=(mapper.coords+self.pad)*self.s
        h,w=self.gray.shape
        self.masks={}
        for rid,poly in mapper.polys.items():
            mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,np.round((poly+self.pad)*self.s).astype(np.int32),1);self.masks[rid]=mask.astype(np.float32)
        self.mask_count=np.sum(list(self.masks.values()),axis=0,dtype=np.float32) if self.masks else np.zeros_like(self.gray)
        # Local periodic hole appearance is estimated automatically from current
        # image; no blank-board capture required. Median rejects occupied holes.
        rr=int(round(self.s*.46));a=np.arange(-rr,rr+1)
        xx,yy=np.meshgrid(a,a);delta=np.stack([xx,yy],axis=-1)
        patches=[]
        for q,s in zip(self.xy,mapper.sites):
            if s.rail or remap(self.mask_count,q[None,:])[0]>.1:continue
            z=remap(self.gray,q+delta)
            # subtract background brightness; repeated aperture shape retained.
            z-=np.median(z[(xx*xx+yy*yy)>(rr*.85)**2])
            patches.append(z)
        self.corrected=self.gray.copy()
        if len(patches)>=12:
            template=np.median(np.stack(patches),axis=0).astype(np.float32)
            weight=np.clip((rr-np.sqrt(xx*xx+yy*yy))/max(rr*.36,1),0,1)
            template*=weight
            # The phase model is a weak suppression, not a mask of the leads.
            for q in self.xy:
                x,y=np.round(q).astype(int)
                if x-rr>=0 and y-rr>=0 and x+rr<w and y+rr<h:
                    self.corrected[y-rr:y+rr+1,x-rr:x+rr+1]-=.82*template
        # Directional periodic background estimate. For a horizontal lead,
        # sample the OTHER terminal rows; for a vertical lead, other columns.
        # This suppresses long plastic moulding ribs even between apertures.
        import warnings
        h,w=self.gray.shape;yy,xx=np.indices((h,w));u=(xx/self.s-self.pad);v=(yy/self.s-self.pad)
        groups=np.where((v>=-.5)&(v<=4.5),1,np.where((v>=mapper.reg.profile.rows[5]-.5)&(v<=mapper.reg.profile.rows[-1]+.5),2,0))
        combined=np.maximum.reduce(list(self.masks.values())) if self.masks else np.zeros_like(self.gray)
        def periodic(axis):
            stack=[]
            for k in (-3,-2,-1,1,2,3):
                step=k*self.s;shift=np.roll(self.gray,step,axis=axis).astype(np.float32)
                m=np.roll(combined,step,axis=axis)>.5
                if axis==0:valid=(groups>0)&(groups==np.roll(groups,step,axis=axis))
                else:valid=(u>=-.5)&(u<=mapper.reg.profile.columns-.5)&(np.roll(u,step,axis=axis)>=-.5)&(np.roll(u,step,axis=axis)<=mapper.reg.profile.columns-.5)
                shift[~valid|m]=np.nan;stack.append(shift)
            a=np.stack(stack);ct=np.sum(np.isfinite(a),axis=0);a=np.sort(a,axis=0)
            low=np.maximum(0,(ct-1)//2)[None];high=np.maximum(0,ct//2)[None]
            b=(np.take_along_axis(a,low,axis=0)[0]+np.take_along_axis(a,high,axis=0)[0])/2
            return np.where(np.isfinite(b),self.gray-b+128,self.corrected).astype(np.float32)
        self.horizontal_residual=periodic(0);self.vertical_residual=periodic(1)
        # Hessian-based centreline evidence at thin and thick lead scales.
        self.ridge=np.zeros_like(self.gray)
        for sig in (.75,1.35,2.15):
            g=cv2.GaussianBlur(self.gray,(0,0),sig)
            a=cv2.Sobel(g,cv2.CV_32F,2,0,ksize=3)*sig*sig/4
            b=cv2.Sobel(g,cv2.CV_32F,1,1,ksize=3)*sig*sig/4
            c=cv2.Sobel(g,cv2.CV_32F,0,2,ksize=3)*sig*sig/4
            rad=np.sqrt((a-c)**2+4*b*b);u=(a+c+rad)/2;v=(a+c-rad)/2
            lo=np.minimum(np.abs(u),np.abs(v));hi=np.maximum(np.abs(u),np.abs(v))
            response=np.clip((hi-.85*lo)/22,0,1)
            self.ridge=np.maximum(self.ridge,response)
        self.model=None
        model=Path(__file__).resolve().parent/'models'/'pin_rank_v162.json'
        if not model.exists():model=model.with_name('pin_rank_v16_1.json')
        self.prior=None
        if model.exists():
            try:
                j=json.loads(model.read_text())
                if j['features']==list(FEATURES) and all(len(j[k])==len(FEATURES) and np.all(np.isfinite(j[k])) for k in ('coef','mean','scale')) and np.min(j['scale'])>0 and np.isfinite(j['intercept']):self.model=j
            except (ValueError,KeyError,OSError,TypeError):pass
        prior=model.with_name('pin_rank_v16_1.json')
        if self.model is not None and prior!=model and prior.exists():
            try:
                j=json.loads(prior.read_text())
                if j['features']==list(FEATURES) and all(len(j[k])==len(FEATURES) for k in ('coef','mean','scale')) and np.min(j['scale'])>0:self.prior=j
            except (ValueError,KeyError,OSError,TypeError):pass
    def read(self,im,p):
        return remap(im,(p+self.pad)*self.s)
    def contrast(self,base,n):
        # Cross-sectional contrast on two sides, both bright and dark; a
        # one-sided shadow edge alone should not become a metal centreline.
        M=self.read(self.gray,base);C=self.read(self.corrected,base)
        best=np.zeros(M.shape,np.float32);rawbest=best.copy();resbest=best.copy()
        for width in (.085,.14,.21,.29):
            l=self.read(self.gray,base-n*width);r=self.read(self.gray,base+n*width)
            dl=self.read(self.corrected,base-n*width);dr=self.read(self.corrected,base+n*width)
            raw=np.maximum(np.minimum(l-M,r-M),np.minimum(M-l,M-r))
            residual=np.maximum(np.minimum(dl-C,dr-C),np.minimum(C-dl,C-dr))
            rawbest=np.maximum(rawbest,raw);resbest=np.maximum(resbest,residual)
            best=np.maximum(best,.72*np.maximum(raw,0)+.28*np.maximum(residual,0))
        return np.clip(best/25,0,1),np.clip(rawbest/25,0,1),np.clip(resbest/25,0,1)
    def periodic_contrast(self,p,n,d):
        im=self.horizontal_residual if abs(d[0])>=abs(d[1]) else self.vertical_residual
        mid=self.read(im,p);best=np.zeros_like(mid)
        for w in (.085,.14,.21):
            a=self.read(im,p-n*w);b=self.read(im,p+n*w)
            best=np.maximum(best,np.maximum(np.minimum(a-mid,b-mid),np.minimum(mid-a,mid-b)))
        return np.clip(best/24,0,1)
    def score_candidate(self,e,hole):
        e['features']=e['features']+[float(hole['hole_novelty'])]
        if self.model is None:return float(e['heuristic'])
        def vote(model):
            z=(np.array(e['features'])-np.array(model['mean']))/np.array(model['scale'])
            return float(1/(1+np.exp(-np.clip(z@np.array(model['coef'])+model['intercept'],-30,30))))
        risk=vote(self.model)
        # The new extended-data ranker and previous ranker must agree;
        # the lower vote vetoes unsupported hidden-pin inflation.
        if self.prior is not None:risk=min(risk,vote(self.prior))
        return .76*risk+.24*np.clip(e['heuristic'],0,1)
    def trace(self,r,poly,center,site,kind):
        p=np.array(site.plane,float);g=-float(cv2.pointPolygonTest(np.float32(poly),tuple(p),True))
        if g<.10 or g>(5.7 if kind=='DIP' else 8.0):return None
        axis,half,width=oriented_axis(poly);a=center.copy();align=0.
        if kind=='Axial 2':
            sign=1 if (p-center)@axis>=0 else -1
            cap=center+sign*axis*half
            v=p-center;align=abs(v@axis)/max(np.linalg.norm(v),1e-6)
            # A pin cannot emerge from the middle side of a standard axial body.
            if align<.48:return None
            a=cap
        elif kind=='DIP':
            # Stub pins emerge perpendicular to the package's long axis.
            axp=center+axis*np.clip((p-center)@axis,-half,half)
            a=closest_boundary(poly,p) if np.linalg.norm(p-axp)<.15 else closest_boundary(poly,axp+(p-axp)*3)
            align=1-abs((p-a)@axis)/max(np.linalg.norm(p-a),1e-6)
        else:
            a=closest_boundary(poly,p)
            align=.5
        vec=p-a;L=float(np.linalg.norm(vec))
        if L<.20 or L>(6. if kind=='DIP' else 8.4):return None
        d=vec/L;n=np.array([-d[1],d[0]])
        # A broad, adaptive corridor. Dynamic programming can follow kinks and
        # several successive bends rather than choosing a fixed curve.
        end=L-.105
        if end<.09:return None
        ts=np.linspace(.035,end,max(4,int(end/.071)+1))
        ds=float(ts[1]-ts[0]);room=min(1.55,.36+.19*L)
        offsets=np.arange(-round(room/.065),round(room/.065)+1)*.065
        q=a+ts[:,None,None]*d+offsets[None,:,None]*n
        E,raw,res=self.contrast(q,n)
        ridge=self.read(self.ridge,q)
        periodic=self.periodic_contrast(q,n,d)
        reward=.58*E+.18*ridge+.24*periodic
        near=self.m.tree.query(q.reshape(-1,2))[0].reshape(q.shape[:2])
        weak=near<(.15 if L<.68 else .24)
        # Crossing other apertures may have an occluded segment: neutral reward
        # rather than boosting the dark hole. Never score the aperture centre.
        reward=np.where(weak,.20,reward)
        own=self.read(self.masks[r.id],q)>.5
        other=(self.read(self.mask_count,q)-self.read(self.masks[r.id],q))>.5
        reward=np.where(other,-5.,reward)
        reward=np.where(own & (ts[:,None]>.24),-4.,reward)
        # Endpoint remains associated with one specific aperture; start may
        # translate within the actual body edge, with stronger axial constraint.
        start_budget=min(room,.30 if kind=='Axial 2' else .40)
        init=-.65*(offsets/max(start_budget,.13))**2
        init[np.abs(offsets)>start_budget+.13]=-30.
        dp=reward[0]+init;back=[]
        maxstep=max(1,min(3,int(round(ds*1.8/.065))))
        for i in range(1,len(ts)):
            cases=[]
            for k in range(-maxstep,maxstep+1):
                cand=np.full(len(offsets),-1e6,dtype=np.float32)
                if k<0:cand[:k]=dp[-k:]
                elif k>0:cand[k:]=dp[:-k]
                else:cand[:]=dp
                cases.append(cand-.085*abs(k)-.035*k*k)
            stack=np.stack(cases);ix=np.argmax(stack,axis=0)
            dp=stack[ix,np.arange(len(offsets))]+reward[i]-.018*(offsets/max(room,.14))**2
            back.append(ix-maxstep)
        endscore=dp-1.4*(offsets/.19)**2
        endscore[np.abs(offsets)>.195]=-1e6
        k=int(np.argmax(endscore));idx=[k]
        for b in reversed(back):k=int(np.clip(k-b[k],0,len(offsets)-1));idx.append(k)
        idx=np.array(idx[::-1]);ii=np.arange(len(ts));path=q[ii,idx]
        if np.any(other[ii,idx]):return None
        vals=E[ii,idx];rawvals=raw[ii,idx];resvals=res[ii,idx]
        valid=~weak[ii,idx] & ~own[ii,idx];valid[-1]=False
        if valid.sum()<2:return None
        # Hole-free scores, head/tail evidence and continuity are independent
        # of path length; shorter stubs require fewer but still visible samples.
        v=vals[valid];head=v[:max(1,int(np.ceil(len(v)*.30)))];tail=v[-max(1,int(np.ceil(len(v)*.35))):]
        support=float(np.mean(v>.29));hs=float(np.mean(head>.26));tsup=float(np.mean(tail>.26))
        # A true end should not continue as an aligned ridge past its hole.
        tang=path[-1]-path[max(0,len(path)-min(len(path),5))]
        tang=tang/max(np.linalg.norm(tang),1e-6)
        if tang@d<.35:tang=d
        extension=[]
        for theta in (-.28,0,.28):
            co,si=np.cos(theta),np.sin(theta);u=np.array([tang[0]*co-tang[1]*si,tang[0]*si+tang[1]*co])
            t2=p+np.linspace(.27,.83,10)[:,None]*u
            ext,_,_=self.contrast(t2,np.array([-u[1],u[0]]))
            # A long strong continuation, not just a specular spot.
            extension.append(.6*float(np.mean(ext>.33))+.4*float(np.mean(ext)))
        continuation=max(extension)
        near_ext=p+np.linspace(.28,.72,9)[:,None]*tang
        pe=self.periodic_contrast(near_ext,np.array([-tang[1],tang[0]]),tang)
        endcontinuation=.55*float(np.mean(pe>.30))+.45*float(np.mean(pe))
        pervals=periodic[ii,idx]
        # Compare the opening's central pixels against a small preceding section.
        # This is only a weak cue (empty holes also expose metal contacts).
        rim=self.read(self.corrected,p+np.linspace(-.17,.08,5)[:,None]*tang)
        before=self.read(self.corrected,p+np.linspace(-.39,-.22,4)[:,None]*tang)
        metal=float(np.clip(1-abs(float(np.median(rim)-np.median(before)))/55,0,1))
        bends=float(np.sum(np.abs(np.diff(offsets[idx])))/max(L,.25))
        feat=[float(np.mean(v)),support,hs,tsup,float(continuation),L,bends,float(align),
              abs(float(offsets[idx[0]])),abs(float(offsets[idx[-1]])),weak_run(v>.27),float(np.mean(resvals[valid])),metal,float(kind=='Axial 2'),float(kind=='DIP'),float(np.mean(pervals[valid])),float(endcontinuation)]
        heuristic=.34*feat[0]+.30*support+.12*hs+.12*tsup+.08*align+.04*metal-.30*continuation-.04*bends-.022*L-.20*feat[10]
        score=float(heuristic)
        # Measured path stops at the last visible samples; the final jump to
        # predicted hole centre is never presented as observed metal.
        return dict(site=site.id,score=float(score),support=support,tail_support=tsup,head_support=hs,
            contrast='multi-scale',continuation=float(continuation),gap_pitch=L,
            path=self.m.pixel(path).round(2).tolist(),endpoint=self.m.pixel([p])[0].round(2).tolist(),
            path_support=[bool(x) for x in (valid & (vals>.27))],rail=site.rail,features=feat,
            heuristic=float(heuristic),periodic_support=float(np.mean(pervals[valid])),periodic_continuation=float(endcontinuation),axis_alignment=float(align),trace_version='V16.2 adaptive extended corridor')
