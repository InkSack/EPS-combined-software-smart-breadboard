"""V15 independent projective hole registration. No ML inference or occupancy claims."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from PIL import Image, ImageDraw, ImageFont

PITCH_MM=2.54
@dataclass(frozen=True)
class Profile:
    columns:int
    gap:float=3.0
    name:str='Custom terminal strip'
    def __post_init__(self):
        if not 8<=self.columns<=100 or not 1.5<=self.gap<=4: raise ValueError('Columns 8–100; centre spacing 1.5–4 pitches.')
    @property
    def rows(self):return np.r_[np.arange(5),4+self.gap+np.arange(5)]
    @property
    def points(self):return np.array([(x,y) for y in self.rows for x in range(self.columns)],np.float64)
    @property
    def corners(self):return np.float32([[0,0],[self.columns-1,0],[self.columns-1,self.rows[-1]],[0,self.rows[-1]]])
    def label(self,i):return f'{chr(65+i//self.columns)}{i%self.columns+1}'

PROFILES={'170 / 17 columns':Profile(17,3,'170 / 17 columns'),'400 / 30 columns':Profile(30,3,'400 / 30 columns'),'830 / 63 columns':Profile(63,3,'830 / 63 columns')}

def project(H,p):
    return cv2.perspectiveTransform(np.asarray(p,np.float64).reshape(1,-1,2),np.asarray(H,np.float64))[0]

def norm_quad(q):
    q=np.asarray(q,np.float32).reshape(4,2);c=q.mean(0)
    q=q[np.argsort(np.arctan2(q[:,1]-c[1],q[:,0]-c[0]))]
    if np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3])<np.linalg.norm(q[2]-q[1])+np.linalg.norm(q[3]-q[0]):q=np.roll(q,-1,axis=0)
    return q

def aperture_candidates(im,limit=1600):
    """Multi-scale local contrast. Candidates are evidence, not verified open holes."""
    scale=min(1.,limit/max(im.size));a=np.asarray(im.convert('RGB').resize(tuple(max(1,round(v*scale)) for v in im.size)))
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);sat=a.max(2).astype(float)-a.min(2)
    pts=[]
    for k,t in [(9,14),(19,23),(35,30)]:
        bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
        delta=bg.astype(np.int16)-g
        mask=((delta>t)&(sat<85)&(g<222)).astype(np.uint8)
        _,_,stats,cent=cv2.connectedComponentsWithStats(mask,8)
        for (x,y,w,h,n),c in zip(stats[1:],cent[1:]):
            if 2<=min(w,h) and max(w,h)<=min(45,max(9,round(max(g.shape)*.032))) and max(w,h)/min(w,h)<=2.1 and .38*w*h<=n and n>=5:
                pts.append(c)
    if not pts:return np.empty((0,2)),a,scale
    # Deduplicate nearby candidates, preferring independent scale agreement.
    pts=np.array(pts); _,idx=np.unique(np.rint(pts/2).astype(int),axis=0,return_index=True)
    return pts[np.sort(idx)]/scale,a,scale

def quad_proposals(a,scale,points,observed=None):
    h,w=a.shape[:2];g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    quads=[]
    def add(q):
        q=norm_quad(q)/scale
        if not np.all(np.isfinite(q)) or abs(cv2.contourArea(q))<.035*h*w/scale**2:return
        edges=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
        if min(edges)<20/scale or max(edges)/min(edges)>12:return
        if all(np.mean(np.linalg.norm(q-np.roll(z,k,axis=0),axis=1))>max(h,w)*.025/scale for z in quads for k in (0,2)):quads.append(q)
    # Photometric segmentation and edge contours. Both bright and dark boards.
    blur=cv2.GaussianBlur(g,(5,5),0)
    masks=[cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]]
    masks.append(255-masks[0]);masks += [(blur>t).astype(np.uint8)*255 for t in (125,175,215)]
    masks.append(cv2.Canny(blur,35,100))
    for mask in masks:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
        cs,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cs,key=cv2.contourArea,reverse=True)[:8]:
            if cv2.contourArea(c)<h*w*.035:continue
            hull=cv2.convexHull(c);per=cv2.arcLength(hull,True)
            for eps in (.014,.025,.045):
                q=cv2.approxPolyDP(hull,eps*per,True)
                if len(q)==4:add(q[:,0]);break
            add(cv2.boxPoints(cv2.minAreaRect(c)))
    # Evidence-driven hull if global segmentation failed.
    if observed is not None and len(observed)>=24:
        p=np.float32(observed*scale);add(cv2.boxPoints(cv2.minAreaRect(p)))
        hull=cv2.convexHull(p);per=cv2.arcLength(hull,True)
        for eps in (.015,.03,.05):
            q=cv2.approxPolyDP(hull,eps*per,True)
            if len(q)==4:add(q[:,0]);break
    return quads[:18]

def lattice_quad(observed,p):
    """Use local nearest-neighbour directions, independent of background outline."""
    if observed is None or len(observed)<24:return []
    o=np.asarray(observed,float);d,ix=cKDTree(o).query(o,k=min(7,len(o)))
    base=np.median(d[:,1]);v=(o[ix[:,1:]]-o[:,None]).reshape(-1,2);l=np.linalg.norm(v,axis=1)
    v=v[(l>.70*base)&(l<1.45*base)]
    if len(v)<20:return []
    rect=cv2.boxPoints(cv2.minAreaRect(np.float32(o)));q=norm_quad(rect)
    u=q[1]-q[0];u=u/np.linalg.norm(u);per=np.array([-u[1],u[0]])
    axes=[]
    for a in (u,per):
        dot=v@a;vv=v[np.abs(dot)>.88*np.linalg.norm(v,axis=1)]
        if len(vv)<8:return []
        vv=vv*np.sign(vv@a)[:,None];axes.append(np.median(vv,axis=0))
    B=np.array(axes).T
    if abs(np.linalg.det(B))<1:return []
    uv=o@np.linalg.inv(B).T;lo=np.percentile(uv,1,axis=0);hi=np.percentile(uv,99,axis=0)
    # Use observed support centre; allow phase/offset search to handle obscured edge rows.
    cen=(lo+hi)/2;span=np.array([p.columns-1,p.rows[-1]])
    out=[]
    for factor in (1.,1.08):
        a=cen-span*factor/2;b=cen+span*factor/2
        out.append(np.float32(np.array([[a[0],a[1]],[b[0],a[1]],[b[0],b[1]],[a[0],b[1]]])@B.T))
    return out

def axis_fits(values,pattern,length,nominal,top=4):
    """Histogram correlation over lattice phase and pitch; retain alternative hypotheses."""
    if len(values)<20:return []
    step=max(.5,nominal*.065);bins=np.arange(-.3*length,1.3*length+step,step)
    counts,_=np.histogram(values,bins);counts=gaussian_filter1d(counts.astype(float),max(.65,nominal*.12/step))
    center=(bins[:-1]+bins[1:])/2
    # Capped votes prevent a single massive edge or printed label dominating.
    counts=np.minimum(counts,np.percentile(counts[counts>0],95)*1.5) if np.any(counts>0) else counts
    candidates=[]
    for p in nominal*np.linspace(.78,1.22,39):
        span=pattern[-1]*p
        # Board quad may represent body, terminal holes, or rail holes.
        offsets=np.arange(length*.5-span*.5-3.8*p,length*.5-span*.5+3.8*p,step)
        grid=offsets[:,None]+p*pattern[None,:]
        votes=np.interp(grid,center,counts,left=0,right=0)
        # Coverage across lines, not just total support.
        score=votes.sum(1)+np.minimum(votes,np.median(votes[votes>0]) if np.any(votes>0) else 0).sum(1)*.6
        for i in np.argsort(score)[-3:]:candidates.append((float(score[i]),float(offsets[i]),float(p)))
    out=[]
    for s,o,p in sorted(candidates,reverse=True):
        if all(abs(o-oo)+abs((p-pp)*pattern[-1])>.30*nominal for _,oo,pp in out):
            out.append((s,o,p))
            if len(out)>=top:break
    return out

def match(H,profile,pts,gate=.30):
    """Match in board-plane pitch units; enforce one candidate per model site."""
    inv=np.linalg.inv(H);uv=project(inv,pts)
    dist,ix=cKDTree(profile.points).query(uv)
    keep=np.flatnonzero(np.isfinite(dist)&(dist<gate));keep=keep[np.argsort(dist[keep])]
    unique=np.unique(ix[keep],return_index=True)[1];keep=keep[unique]
    return ix[keep],keep,dist[keep]

def refine(H,p,pts,rounds=4):
    for gate in (.48,.36,.29,.25)[:rounds]:
        i,j,d=match(H,p,pts,gate)
        if len(i)<12:break
        # RANSAC metric in original pixels, local scale from model.
        pred=project(H,p.corners);px=np.linalg.norm(pred[1]-pred[0])/(p.columns-1)
        new,inlier=cv2.findHomography(p.points[i],pts[j],cv2.RANSAC,max(1.0,.24*px),maxIters=1000,confidence=.995)
        if new is None or not np.isfinite(new).all():break
        H=new
    return H

def diagnostics(H,p,pts,size):
    i,j,d=match(H,p,pts,.25);n=len(i);cols=i%p.columns;rows=i//p.columns
    proj=project(H,p.points);corn=project(H,p.corners)
    inside=(proj[:,0]>=0)&(proj[:,0]<size[0])&(proj[:,1]>=0)&(proj[:,1]<size[1])
    edge=lambda mask:int(np.count_nonzero(mask))
    colbins=np.bincount(cols,minlength=p.columns);rowbins=np.bincount(rows,minlength=10)
    coverage=n/len(proj);rmed=float(np.median(d)) if n else 1.
    edges=[edge(cols==0),edge(cols==p.columns-1),edge(rows==0),edge(rows==9)]
    banks=[edge(rows<5),edge(rows>=5)]
    row_cover=int(np.count_nonzero(rowbins>=max(3,p.columns*.18)))
    col_cover=float(np.mean(colbins>=2))
    convex=bool(cv2.isContourConvex(corn.astype(np.float32))) and abs(cv2.contourArea(corn.astype(np.float32)))>100
    uv=project(np.linalg.inv(H),pts)
    xx=np.rint(uv[:,0]);aligned=(np.abs(uv[:,0]-xx)<.24)&(xx>=0)&(xx<p.columns)
    raw_trench=[int(len(np.unique(xx[aligned&(np.abs(uv[:,1]-yy)<.24)]))) for yy in np.arange(5,4+p.gap-.35,1)]
    trench_ok=not raw_trench or max(raw_trench)<max(6,.45*p.columns)
    valid=(n>=max(35,.28*len(proj)) and col_cover>=.74 and row_cover>=8 and min(rowbins[4],rowbins[5])>=max(2,.06*p.columns) and min(edges[:2])>=2 and min(edges[2:])>=max(3,p.columns*.13) and min(banks)>=.09*len(proj) and rmed<=.16 and inside.all() and convex and trench_ok)
    score=coverage+.14*col_cover+.015*row_cover-.75*rmed+.012*min(5,min(edges))
    return dict(count=n,raw_trench_apertures=raw_trench,coverage=round(coverage,4),median_error_pitch=round(rmed,4),edge_support=edges,row_support=rowbins.tolist(),column_support=colbins.tolist(),inside_fraction=float(inside.mean()),valid=bool(valid),score=float(score)),i,j,d

@dataclass
class Registration:
    profile:Profile
    size:tuple
    H:object=None
    candidates:object=None
    quality:object=None
    confirmed:bool=False
    source:str='Automatic'
    reason:str=''
    @property
    def valid(self):return self.H is not None and bool(self.quality and self.quality['valid'])
    def flipped(self,x=False,y=False):
        if self.H is None:return
        T=np.array([[-1 if x else 1,0,self.profile.columns-1 if x else 0],[0,-1 if y else 1,self.profile.rows[-1] if y else 0],[0,0,1.]])
        self.H=self.H@T;self.confirmed=False;self._rail_cache=None
        old=self.quality;self.quality=diagnostics(self.H,self.profile,self.candidates,self.size)[0];self.quality.update({k:v for k,v in old.items() if k.startswith('independent_')});self.quality['valid']=bool(old['valid'] and self.quality['valid'])
    def export(self):
        out={'schema':'eps-v15-grid-1','profile':self.profile.name,'columns':self.profile.columns,'centre_spacing_pitches':self.profile.gap,'pitch_mm':PITCH_MM,'image_size':list(self.size),'source':self.source,'geometry_valid':self.valid,'numbering_confirmed':bool(self.valid and self.confirmed),'reason':self.reason,'quality':self.quality,'coordinate_system':'Image pixels, after camera orientation and optional lens correction','note':'Terminal strip only. Candidates are visual evidence, not proof of open/occupied holes. Estimated holes must never suppress component detection. No rail connectivity, pin assignment or actual electrical netlist.','holes':[]}
        if not self.valid:return out
        p=self.profile;xy=project(self.H,p.points);i,j,d=match(self.H,p,self.candidates,.25);assigned={int(a):(self.candidates[b],float(c)) for a,b,c in zip(i,j,d)}
        out['homography']=self.H.tolist()
        for k,(pt,uv) in enumerate(zip(xy,p.points)):
            evidence=assigned.get(k)
            out['holes'].append({'id':p.label(k) if self.confirmed else None,'provisional_id':p.label(k),'image_xy':pt.round(3).tolist(),'plane_mm':(uv*PITCH_MM).round(3).tolist(),'status':'aperture_candidate' if evidence else 'estimated_unobserved','candidate_xy':evidence[0].round(3).tolist() if evidence else None,'residual_pitch':round(evidence[1],4) if evidence else None,'template_node':f'{"AE" if k//p.columns<5 else "FJ"}-{k%p.columns+1}' if self.confirmed else None})
        if getattr(self,'_rail_cache',None) is None:self._rail_cache=fit_rails(self)
        out['rails']=self._rail_cache
        return out

def corroborate(H,p,observed,q):
    if observed is None or len(observed)<24:return q
    ii,_,_=match(H,p,observed,.30)
    # Compare independently traced lattice points to the candidate grid, allowing
    # rail points outside the terminal strips but not a different pitch/background.
    uv=project(np.linalg.inv(H),observed)
    outside=np.mean((uv[:,0]<-.7)|(uv[:,0]>p.columns-.3)|(uv[:,1]<-5)|(uv[:,1]>p.rows[-1]+5))
    ratio=len(ii)/min(len(observed),len(p.points))
    # An omitted next full column indicates a one-pitch shift or cropped profile.
    # Count only independently traced apertures on the continuation of terminal rows.
    rd=np.min(np.abs(uv[:,1,None]-p.rows[None,:]),axis=1)
    extra=[int(np.sum((np.abs(uv[:,0]-x)<.27)&(rd<.27))) for x in (-1,p.columns)]
    # A true terminal trench must not contain another regular row of aperture candidates.
    xi=np.rint(uv[:,0]);aligned=(np.abs(uv[:,0]-xi)<.23)&(xi>=0)&(xi<p.columns)
    trench=[int(len(np.unique(xi[aligned&(np.abs(uv[:,1]-y)<.23)]))) for y in np.arange(5,4+p.gap-.35,1)]
    q=dict(q,trench_apertures=trench,independent_match=int(len(ii)),independent_fraction=round(float(ratio),3),independent_outside=round(float(outside),3),extension_columns=extra)
    imbalance=max(0,abs(extra[0]-extra[1])-2)
    absolute=len(ii)/max(1,len(observed))
    q['fraction_of_all_observed']=round(float(absolute),3)
    q['score']=float(q['score']+.58*ratio+.30*absolute-.20*outside-.045*imbalance)
    # A 30-column template can otherwise alias every second column of a
    # 63-column board. Count independent evidence against ALL observations,
    # not just against the smaller template. Rails can make up 25% of sites.
    if len(observed)>=100 and absolute<.54:q['valid']=False
    if ratio<.70 or outside>.23 or (imbalance>=5 and (ratio<.96 or q['coverage']<.95)) or (trench and max(trench)>=max(6,.45*p.columns)):q['valid']=False
    return q

def register(im,profile,observed=None,progress=None):
    if observed is None:
        from board_map import build
        observed=build(im).holes
    pts,a,scale=aperture_candidates(im)
    if observed is not None and len(observed):
        # Prefer raw high-resolution candidates; add independently observed V14 centres.
        if len(pts):
            d,_=cKDTree(pts).query(observed);pts=np.vstack([pts,np.asarray(observed)[d>2/scale]])
        else:pts=np.asarray(observed)
    if len(pts)<35:return Registration(profile,im.size,candidates=pts,reason='Not enough aperture evidence. Capture a sharper whole-board snapshot.')
    quads=lattice_quad(observed,profile)+quad_proposals(a,scale,pts,observed)
    proposals=[]
    for qi,q in enumerate(quads):
        if progress:progress(f'Fitting board boundary hypothesis {qi+1}/{len(quads)}')
        w=float((np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2)
        h=float((np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2)
        if min(w,h)<20:continue
        # Candidate boundary rectification, then independent row/column lattice fits.
        R=cv2.getPerspectiveTransform(q,np.float32([[0,0],[w,0],[w,h],[0,h]]))
        uv=project(R,pts);ok=(uv[:,0]>-.1*w)&(uv[:,0]<1.1*w)&(uv[:,1]>-.1*h)&(uv[:,1]<1.1*h)
        if ok.sum()<35:continue
        u=uv[ok]
        for swap in ([False,True] if profile.columns<=22 else [False]):
            M=np.array([[0,1,0],[1,0,0],[0,0,1.]]) if swap else np.eye(3)
            v=u[:,::-1] if swap else u;ww,hh=(h,w) if swap else (w,h)
            xfits=axis_fits(v[:,0],np.arange(profile.columns),ww,ww/(profile.columns+0.5),4)
            # Rails may expand physical board height: test both body and terminal boundaries.
            ys=[]
            for nominal in (hh/(profile.rows[-1]+.5),hh/(profile.rows[-1]+6.5)):
                ys+=axis_fits(v[:,1],profile.rows,hh,nominal,3)
            for _,xo,xp in xfits:
                for _,yo,yp in ys:
                    if max(xp,yp)/min(xp,yp)>2.3:continue
                    H=np.linalg.inv(M@R)@np.array([[xp,0,xo],[0,yp,yo],[0,0,1.]])
                    i,j,d=match(H,profile,pts,.46)
                    if len(i)<25:continue
                    r=np.unique(i//profile.columns).size;c=np.unique(i%profile.columns).size
                    score=len(i)/len(profile.points)+.014*r+.10*c/profile.columns-.3*np.median(d)
                    if observed is not None and len(observed)>=24:
                        oi,_,_=match(H,profile,observed,.46)
                        score+=.35*len(oi)/min(len(observed),len(profile.points))
                    proposals.append((score,H))
    best=None; refined=[]
    # Independent local lattice seeds are especially useful when long jumper
    # wires ruin the outer contour. Refine using corroborated centres first.
    local=[]
    if observed is not None and len(observed)>=35:
        for q0 in lattice_quad(observed,profile):
            base=cv2.getPerspectiveTransform(profile.corners,q0)
            for dx in (-.75,-.25,.25,.75):
                for dy in (-.75,-.25,.25,.75):
                    H=base@np.array([[1,0,dx],[0,1,dy],[0,0,1.]])
                    i,j,d=match(H,profile,observed,.55)
                    if len(i)>=25:local.append((len(i)-.5*float(d.sum()),H))
        for _,H in sorted(local,key=lambda z:z[0],reverse=True)[:10]:
            try:
                H=refine(H,profile,observed)
                q,*_=diagnostics(H,profile,pts,im.size);q=corroborate(H,profile,observed,q);refined.append((q['score'],H))
                if best is None or (q['valid'],q['score'])>(best[0]['valid'],best[0]['score']):best=(q,H)
                # refine against all evidence only if that refinement improves corroborated quality
                H=refine(H,profile,pts)
                q,*_=diagnostics(H,profile,pts,im.size);q=corroborate(H,profile,observed,q);refined.append((q['score'],H))
                if (q['valid'],q['score'])>(best[0]['valid'],best[0]['score']):best=(q,H)
            except (cv2.error,np.linalg.LinAlgError):continue
    for _,H in sorted(proposals,key=lambda z:z[0],reverse=True)[:16]:
        try:
            H=refine(H,profile,pts);q,*_=diagnostics(H,profile,pts,im.size);q=corroborate(H,profile,observed,q);refined.append((q['score'],H))
            if best is None or (q['valid'],q['score'])>(best[0]['valid'],best[0]['score']):best=(q,H)
        except (cv2.error,np.linalg.LinAlgError):continue
    # A periodic lattice can be shifted by whole pitches with deceptively low
    # residual. Compare discrete neighbouring origins before final acceptance.
    alternatives=[]
    for _,base in sorted(refined,key=lambda z:z[0],reverse=True)[:8]:
        for dx in range(-3,4):
            for dy in (-1,0,1):
                if not dx and not dy:continue
                T=base@np.array([[1,0,dx],[0,1,dy],[0,0,1.]])
                try:
                    q,*_=diagnostics(T,profile,pts,im.size);q=corroborate(T,profile,observed,q)
                    if q['count']>=35:alternatives.append((q['valid'],q['score'],T))
                except (cv2.error,np.linalg.LinAlgError):continue
    for _,_,H in sorted(alternatives,key=lambda z:(z[0],z[1]),reverse=True)[:8]:
        try:
            H=refine(H,profile,pts);q,*_=diagnostics(H,profile,pts,im.size);q=corroborate(H,profile,observed,q)
            if best is None or (q['valid'],q['score'])>(best[0]['valid'],best[0]['score']):best=(q,H)
        except (cv2.error,np.linalg.LinAlgError):continue
    if best is None:return Registration(profile,im.size,candidates=pts,reason='No supported complete terminal grid. Select the correct profile or use named anchors.')
    q,H=best
    return Registration(profile,im.size,H,pts,q,False,'Automatic', 'Check printed numbering before confirming.' if q['valid'] else 'Insufficient full-grid support. Check profile, board edges, crop and focus; or use named anchors.')

def from_named_anchors(im,profile,labels,anchors,candidates=None):
    """Four far-apart explicitly named, visible terminal centres; corners not required."""
    from board_map import build
    pts=aperture_candidates(im)[0] if candidates is None else np.asarray(candidates,float)
    obs=build(im).holes
    if len(obs):
        if len(pts):
            dd,_=cKDTree(pts).query(obs);pts=np.vstack([pts,obs[dd>2]])
        else:pts=obs
    names=[str(z).strip().upper() for z in labels]
    all_names={profile.label(i):uv for i,uv in enumerate(profile.points)}
    if len(names)!=4 or len(set(names))!=4 or any(z not in all_names for z in names):raise ValueError('Enter four different valid terminal labels, such as A1, B25, J27, H2.')
    u=np.float32([all_names[z] for z in names]);a=np.asarray(anchors,np.float32)
    if a.shape!=(4,2) or not np.isfinite(a).all() or abs(cv2.contourArea(cv2.convexHull(a)))<100 or np.ptp(u[:,0])<.55*(profile.columns-1) or np.ptp(u[:,1])<.64*profile.rows[-1] or abs(cv2.contourArea(cv2.convexHull(u)))<.25*(profile.columns-1)*profile.rows[-1]:
        raise ValueError('Choose widely separated holes spanning both banks and both ends of the board.')
    H=cv2.getPerspectiveTransform(u,a)
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-10:raise ValueError('Anchors do not define a usable plane.')
    # Refine only when clicked named points remain consistent.
    if len(pts)>=12:
        R=refine(H,profile,pts);p0=project(H,profile.points);pitch=np.linalg.norm(p0[1]-p0[0])
        if np.max(np.linalg.norm(project(R,u)-a,axis=1))<.35*pitch:H=R
    q,*_=diagnostics(H,profile,pts,im.size);q=corroborate(H,profile,obs,q)
    return Registration(profile,im.size,H,pts,q,bool(q['valid']),'Named anchors','Anchors checked against current aperture evidence.' if q['valid'] else 'Anchor fit lacks independent aperture support. Check profile and clicks.')

def from_anchors(im,profile,anchors,candidates=None):
    return from_named_anchors(im,profile,['A1',f'A{profile.columns}',f'J{profile.columns}','J1'],anchors,candidates)

def overlay(im,r,labels=True,estimated=True):
    im=im.copy().convert('RGB');d=ImageDraw.Draw(im)
    if not r.valid:return im
    data=r.export()['holes'];p=r.profile;xy=np.array([h['image_xy'] for h in data]);pitch=np.median(np.linalg.norm(np.diff(xy.reshape(10,p.columns,2),axis=1),axis=2));rad=max(2,pitch*.14)
    for h in data:
        obs=h['status']=='aperture_candidate';x,y=h['candidate_xy'] if obs else h['image_xy']
        if not obs and not estimated:continue
        d.ellipse((x-rad,y-rad,x+rad,y+rad),outline='#00dfb1' if obs else '#ffae33',width=max(1,round(pitch*.06)))
    for rail in r.export()['rails']:
        for hole in rail['holes']:
            if hole['status']=='estimated_unobserved' and not estimated:continue
            x,y=hole['image_xy'];d.rectangle((x-rad,y-rad,x+rad,y+rad),outline='#9fb4ff' if hole['status']=='aperture_candidate' else '#ffae33',width=max(1,round(pitch*.06)))
    if labels:
        font=None
        for face in ('DejaVuSans.ttf','arial.ttf','segoeui.ttf'):
            try:font=ImageFont.truetype(face,max(10,round(pitch*.50)));break
            except OSError:continue
        if font is None:font=ImageFont.load_default()
        def label(u,v,string):
            x,y=project(r.H,[[u,v]])[0]
            d.text((x,y),string,font=font,fill='white',stroke_width=max(1,round(pitch*.04)),stroke_fill='black',anchor='mm')
        for k in range(p.columns):
            if k in (0,p.columns-1) or (k+1)%5==0:
                label(k,-.65,str(k+1));label(k,p.rows[-1]+.65,str(k+1))
        for row,y in enumerate(p.rows):label(-.65,y,chr(65+row))
    if not r.confirmed:
        d.rectangle((6,6,220,26),fill='#15222e');d.text((12,9),'PROVISIONAL NUMBERING',fill='white')
    return im

def fit_rails(r):
    """Recover only strongly supported groups of 5 rail apertures; no polarity/continuity."""
    n={30:25,63:50}.get(r.profile.columns)
    if n is None or not r.valid:return []
    uv=project(np.linalg.inv(r.H),r.candidates);p=r.profile
    out=[]
    for side,edge,sign in [('A',0,-1),('J',p.rows[-1],1)]:
        w=uv.copy();w[:,1]=(w[:,1]-edge)*sign
        w=w[(w[:,0]>-1)&(w[:,0]<p.columns)&(w[:,1]>1.3)&(w[:,1]<5.7)]
        if len(w)<n*.8:continue
        tree=cKDTree(w)
        best=None;groups=n//5
        # Body vendors vary in group gaps. A midpoint gap is an extra hypothesis.
        for gap in np.arange(.7,1.41,.15):
            for extra in ([0.,.6,1.2,1.8] if n==50 else [0.]):
                x=np.r_[tuple(np.arange(5)+g*(5+gap)+(extra if g>=groups//2 else 0) for g in range(groups))]
                if x[-1]>p.columns+.2:continue
                base=(p.columns-1-x[-1])/2
                for shift in np.arange(-1.0,1.01,.15):
                    xx=x+base+shift
                    for y0 in np.arange(1.65,4.11,.15):
                        grid=np.array([(v,y) for y in (y0,y0+1) for v in xx])
                        ds,ix=tree.query(grid);mask=ds<.27;cnt=np.count_nonzero(mask)
                        if cnt==0:continue
                        score=cnt-.4*float(ds[mask].sum())
                        if best is None or score>best[0]:best=(score,grid,ds,ix)
        if best is None:continue
        _,grid,ds,ix=best;mask=ds<.27
        # Both rail rows and both ends require real evidence. Otherwise omit.
        if any(mask[k*n:(k+1)*n].sum()<.58*n or not mask[k*n:k*n+5].any() or not mask[(k+1)*n-5:(k+1)*n].any() for k in range(2)):continue
        if len(set(ix[mask]))!=mask.sum():continue
        grid[:,1]=edge+sign*grid[:,1]
        xy=project(r.H,grid)
        if not ((xy[:,0]>=0)&(xy[:,0]<r.size[0])&(xy[:,1]>=0)&(xy[:,1]<r.size[1])).all():continue
        for k in range(2):
            row='inner' if k==0 else 'outer'
            out.append({'side':side,'row':row,'status':'pattern_candidate_requires_confirmation','polarity':None,'continuity':None,'candidate_count':int(mask[k*n:(k+1)*n].sum()),'holes':[{'provisional_id':f'{side}-{row}-{i+1}','image_xy':xy[k*n+i].round(3).tolist(),'status':'aperture_candidate' if mask[k*n+i] else 'estimated_unobserved'} for i in range(n)]})
    return out

def suggest_profile(im,observed=None,progress=None):
    """Compare supported terminal layouts. Do not identify a profile from pitch alone."""
    if observed is None:
        from board_map import build
        observed=build(im).holes
    results=[]
    for name,p in PROFILES.items():
        if progress:progress('Comparing profile '+name)
        results.append(register(im,p,observed))
    valid=[r for r in results if r.valid]
    if len(valid)==1:
        r=valid[0];r.source='Suggested profile';r.reason='Suggested profile requires verification with printed numbering.';return r
    if len(valid)>1:
        ranked=sorted(valid,key=lambda r:(r.quality.get('independent_match',0),r.quality['count']),reverse=True)
        a,b=ranked[:2];qa,qb=a.quality,b.quality
        if (qa.get('independent_match',0)>=1.45*max(1,qb.get('independent_match',0)) and
            qa.get('fraction_of_all_observed',0)>=.66 and qa['median_error_pitch']<=qb['median_error_pitch']+.025):
            a.source='Suggested profile';a.reason='Dominant independent lattice coverage; verify printed numbering.';return a
        return Registration(valid[0].profile,im.size,candidates=valid[0].candidates,source='Suggested profile',reason='Multiple profile sizes fit the visible pattern. Count the printed columns and select the correct profile manually.')
    return Registration(PROFILES['400 / 30 columns'],im.size,source='Suggested profile',reason='No complete supported profile. Choose custom columns or use named anchors.')
