"""V16: evidence-ranked component-to-hole proposals, not electrical verification.
All geometry lives on the V15 registered board plane. No neural runtime needed.
"""
from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Optional
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from board_registration import project, Registration

AXIAL={'Resistor','Diode','Fuse','Crystal / resonator'} # crystal only if explicitly selected axial below
RADIAL={'LED','Ceramic capacitor','Electrolytic capacitor','Film capacitor','Photoresistor','Thermistor','Buzzer','Inductor'}
TRIPLE={'Transistor / TO-92','TO-220 semiconductor','Potentiometer'}
DUAL={'DIP integrated circuit','IC socket','DIP switch'}
UNSUPPORTED={'Pin header','7-segment display','Bridge rectifier','Push button','Rocker switch','Resistor network','Unknown','Other','Crystal / resonator'}
AXIAL-=UNSUPPORTED
PASSES=24 # rectified pixels/pitch

@dataclass(frozen=True)
class Region:
    id: str
    label: str
    box: tuple
    source: str='Detector'
    package: str='Auto'
    def __post_init__(self):
        object.__setattr__(self,'box',tuple(int(x) for x in self.box))

@dataclass(frozen=True)
class Site:
    id: str
    xy: tuple
    plane: tuple
    status: str
    rail: bool=False

def sites_from_registration(reg):
    if not reg.valid or not reg.confirmed:raise ValueError('Confirm the V15 printed grid numbering first.')
    # Rail locations are hypotheses, not confirmed coordinates.
    data=reg.export();out=[]
    for row in data['holes']:
        out.append(Site(row['id'],tuple(row['image_xy']),tuple(np.array(row['plane_mm'])/2.54),row['status']))
    for rail in data.get('rails',[]):
        for row in rail['holes']:
            p=project(np.linalg.inv(reg.H),[row['image_xy']])[0]
            out.append(Site(row['provisional_id'],tuple(row['image_xy']),tuple(p),row['status'],True))
    return out

def package(label,override='Auto'):
    if override!='Auto':return override
    if label in AXIAL:return 'Axial 2'
    if label in RADIAL:return 'Radial 2'
    if label in TRIPLE:return 'Radial 3'
    if label in DUAL:return 'DIP'
    return 'Manual'

def boundary(poly,center,point):
    """Intersection of ray from interior center to candidate with convex body."""
    v=point-center;best=1.
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        w=b-a;A=np.column_stack([v,-w])
        if abs(np.linalg.det(A))<1e-9:continue
        t,s=np.linalg.solve(A,a-center)
        if 0<=t<=best and -1e-5<=s<=1+1e-5:best=float(t)
    return center+best*v

def dist_poly(poly,p):
    return float(cv2.pointPolygonTest(np.float32(poly),tuple(map(float,p)),True))

class PinMapper:
    def __init__(self,image,reg,regions):
        if image.size!=reg.size:raise ValueError('Image and grid refer to different frames.')
        self.image=image.convert('RGB');self.reg=reg;self.sites=sites_from_registration(reg)
        self.coords=np.array([s.plane for s in self.sites]);self.regions=list(regions)
        from scipy.spatial import cKDTree
        self.tree=cKDTree(self.coords)
        self.polys={r.id:self.poly(r.box) for r in self.regions}
        # Rectify the image at a common spatial resolution, including nearby rails.
        self.pad=7.;self.scale=PASSES
        X=np.array([[self.scale,0,self.pad*self.scale],[0,self.scale,self.pad*self.scale],[0,0,1.]])
        self.T=X@np.linalg.inv(reg.H)
        w=int((reg.profile.columns-1+2*self.pad)*self.scale)+1
        h=int((reg.profile.rows[-1]+2*self.pad)*self.scale)+1
        a=np.array(self.image);g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        self.gray=cv2.warpPerspective(g,self.T,(w,h),borderValue=128).astype(np.float32)
        self.rgb=cv2.warpPerspective(a,self.T,(w,h),borderValue=(128,128,128))
        # Recover a tight body from the looser detector rectangle. This makes a
        # substantial difference for long rotated DIPs and radial leads.
        self.polys={r.id:self.refine_body(self.polys[r.id]) for r in self.regions}
        # Actual acquired resolution, not interpolated image resolution.
        corners=project(reg.H,reg.profile.points).reshape(10,reg.profile.columns,2)
        self.source_pitch=float(np.median(np.linalg.norm(np.diff(corners,axis=1),axis=2)))
    def poly(self,box):
        x,y,X,Y=map(float,box)
        return project(np.linalg.inv(self.reg.H),[[x,y],[X,y],[X,Y],[x,Y]])
    def refine_body(self,poly):
        lo=np.floor((poly.min(0)+self.pad)*self.scale).astype(int);hi=np.ceil((poly.max(0)+self.pad)*self.scale).astype(int)
        x,y=np.maximum(0,lo);X,Y=np.minimum([self.gray.shape[1],self.gray.shape[0]],hi)
        if X-x<7 or Y-y<7:return poly
        s=self.scale; pad=round(s*.85);l=max(0,x-pad);t=max(0,y-pad);r=min(self.rgb.shape[1],X+pad);b=min(self.rgb.shape[0],Y+pad)
        surround=self.rgb[t:b,l:r];ring=np.ones(surround.shape[:2],bool);ring[y-t:Y-t,x-l:X-l]=False
        if ring.sum()<20:return poly
        med=np.median(surround[ring],axis=0);crop=self.rgb[y:Y,x:X].astype(float)
        delta=np.max(np.abs(crop-med),axis=2)
        m=(delta>32).astype('uint8')*255
        # Exclude outside the original transformed detector box.
        mask=np.zeros(m.shape,np.uint8);pp=np.round((poly+self.pad)*s-[x,y]).astype('int32')
        cv2.fillConvexPoly(mask,pp,255);m=cv2.bitwise_and(m,mask)
        k=max(3,int(round(s*.39))|1)
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        cc,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not cc:return poly
        Q=max(cc,key=cv2.contourArea);area=cv2.contourArea(Q);base=abs(cv2.contourArea(np.float32(poly)))*s*s
        if area<.19*base:return poly
        rect=cv2.minAreaRect(Q);q=(cv2.boxPoints(rect)+[x,y])/s-self.pad
        if min(rect[1])<.35*s or np.linalg.norm(q.mean(0)-poly.mean(0))>max(.42,.30*np.linalg.norm(poly.max(0)-poly.min(0))):return poly
        if area/max(1,rect[1][0]*rect[1][1])<.60:return poly
        # Preserve body boundaries if segmentation only finds a tiny colour patch.
        if abs(cv2.contourArea(np.float32(q)))<.19*abs(cv2.contourArea(np.float32(poly))):return poly
        return q
    def pixel(self,uv):return project(self.reg.H,uv)
    def read(self,uv):
        uv=(np.asarray(uv)+self.pad)*self.scale
        return map_coordinates(self.gray,[uv[...,1].ravel(),uv[...,0].ravel()],order=1,mode='nearest').reshape(uv.shape[:-1])
    def lead(self,r,poly,center,site):
        p=np.array(site.plane);gap=-dist_poly(poly,p)
        # In-body projection is not evidence of an insertion point.
        if gap<.23 or gap>4.5:return None
        kind=package(r.label,r.package)
        anchor=center.copy()
        if kind=='DIP':
            # DIP pins extend perpendicular to the long body axis.
            candidate=np.array([p[0],center[1]])
            if dist_poly(poly,candidate)>=0:anchor=candidate
        elif kind.startswith('Radial'):
            # Several close parallel leads rather than rays fanning from a centre.
            closest=[]
            for a,b in zip(poly,np.roll(poly,-1,axis=0)):
                v=b-a;t=np.clip(np.dot(p-a,v)/max(1e-9,np.dot(v,v)),0,1)
                closest.append(a+t*v)
            near=min(closest,key=lambda q:np.linalg.norm(p-q))
            anchor=.85*near+.15*center
        start=boundary(poly,anchor,p);v=p-start;length=np.linalg.norm(v)
        if length<.45 or length>5.2:return None
        d=v/length;n=np.array([-d[1],d[0]])
        # Sample a lead corridor while deliberately excluding the dark aperture
        # and the component-body border. No score from the hole itself.
        lo=.10;hi=length-.20
        if hi-lo<.24:return None
        count=max(7,int((hi-lo)*18));t=np.linspace(lo,hi,count)
        base=start+t[:,None]*d
        if any(rid!=r.id and any(dist_poly(other,q)>.02 for q in base[::3]) for rid,other in self.polys.items()):return None
        # Do not mistake another hole in the middle of the ray for wire evidence.
        ds=self.tree.query(base)[0]
        good=ds>.23
        if np.sum(good)<5:return None
        best=None
        for bend in (0.,-.14,.14,-.28,.28):
            path=base+n[None,:]*(np.sin(np.pi*t/length)*bend)[:,None]
            # Cross-section ridge/dark valley. Both flanks must agree, so a
            # lone component edge or rail stripe is less likely to qualify.
            for width in (.11,.17,.24):
                left=self.read(path-n*width);right=self.read(path+n*width)
                middle=self.read(path)
                dark=np.minimum(left-middle,right-middle);light=np.minimum(middle-left,middle-right)
                for contrast,pol in ((dark,'dark'),(light,'bright')):
                    c=contrast[good];support=float(np.mean(c>10));strength=float(np.mean(np.clip(c/32,0,1)))
                    tail=contrast[(t>hi-max(.25,(hi-lo)*.30))&good]
                    head=contrast[(t<lo+max(.25,(hi-lo)*.30))&good]
                    if len(tail)<1 or len(head)<1:continue
                    ts=float(np.mean(tail>8));hs=float(np.mean(head>8))
                    # If the same metal-like ridge continues beyond a grid hole,
                    # that aperture is an intermediate crossing, not the end.
                    tend=d-n*(math.pi*bend/max(length,1e-6));tend=tend/np.linalg.norm(tend)
                    extn=np.array([-tend[1],tend[0]])
                    ext=p+np.linspace(.28,.80,9)[:,None]*tend
                    exm=self.read(ext);exl=self.read(ext-extn*width);exr=self.read(ext+extn*width)
                    ec=np.minimum(exl-exm,exr-exm) if pol=='dark' else np.minimum(exm-exl,exm-exr)
                    extension=float(np.mean(ec>10))
                    score=(.50*support+.25*strength+.15*ts+.10*hs)-.016*length-.09*abs(bend)-.30*extension
                    if best is None or score>best['score']:
                        best={'site':site.id,'score':float(score),'support':support,'tail_support':ts,'head_support':hs,'contrast':pol,'continuation':extension,'gap_pitch':float(length),'path':self.pixel(np.vstack([start,path,p])).round(2).tolist(),'rail':site.rail}
        return best
    def candidates(self,r,poly,center):
        rad=max(np.linalg.norm(poly-center,axis=1))+5.5
        idx=np.flatnonzero(np.linalg.norm(self.coords-center,axis=1)<rad)
        found=[]
        for i in idx:
            ev=self.lead(r,poly,center,self.sites[i])
            if ev is not None:found.append(ev)
        return sorted(found,key=lambda a:a['score'],reverse=True)
    def hypothesis(self,r,kind,poly,center,ev):
        # Geometric constraints from package family; no fixed polarity/pin number.
        by={s.id:s for s in self.sites};n=3 if kind=='Radial 3' else 2
        es=[e for e in ev[:18] if e['score']>=.22]
        results=[]
        for group in combinations(es,n):
            pts=np.array([by[e['site']].plane for e in group]);v=pts-center
            lens=np.linalg.norm(v,axis=1);ss=[e['score'] for e in group]
            if min(lens)<.15:continue
            spacing=[np.linalg.norm(pts[i]-pts[j]) for i,j in combinations(range(n),2)]
            if min(spacing)<.72:continue
            if kind=='Axial 2':
                dot=float(np.dot(v[0],v[1])/(lens[0]*lens[1]))
                if dot>-.68 or max(spacing)>12:continue
                geom=max(0.,(-dot-.68)/.32)*.09
                # The body should be between the two holes, not on a side of
                # a similarly coloured unrelated wire.
                q=pts[1]-pts[0];cross=abs(q[0]*(center-pts[0])[1]-q[1]*(center-pts[0])[0])/np.linalg.norm(q)
                if cross>.55:continue
                geom-=.10*cross
            else:
                # Radial pins can be bent; spacing is a weak prior, not a
                # categorical rule. Closely packed visible ends are essential.
                if max(spacing)>4.25:continue
                if n==3:
                    q=pts[2]-pts[0];area=abs(q[0]*(pts[1]-pts[0])[1]-q[1]*(pts[1]-pts[0])[0])
                    if area>2.4:continue
                geom=.04 if max(spacing)<2.6 else 0.
            # Very unequal images of the leads should not become a strong pair.
            rank=.62*min(ss)+.38*np.mean(ss)+geom
            results.append({'sites':[e['site'] for e in group],'score':float(rank),'leads':list(group)})
        return sorted(results,key=lambda a:a['score'],reverse=True)
    def dip(self,r,poly,center,ev):
        # Search actual repeated rows and columns, not a guessed DIP pin count.
        p=self.reg.profile;by={s.id:s for s in self.sites};E={e['site']:e for e in ev}
        xmin,ymin=np.min(poly,axis=0);xmax,ymax=np.max(poly,axis=0);results=[]
        if xmax-xmin<2.3 or ymax-ymin<.8:return []
        for a,b in combinations(range(10),2):
            ya,yb=p.rows[a],p.rows[b]
            if abs((yb-ya)-3)>.3 and abs((yb-ya)-6)>.3:continue
            if abs((ya+yb)/2-center[1])>.65:continue
            if ya>ymin+.3 or yb<ymax-.3 or ymin-ya>1.35 or yb-ymax>1.35:continue
            for k in range(max(0,int(math.floor(xmin))-1),min(p.columns,int(math.ceil(xmin))+2)):
                for end in range(max(k+3,int(math.floor(xmax))-1),min(p.columns,int(math.ceil(xmax))+2)):
                    if abs(k-xmin)>.95 or abs(end-xmax)>.95:continue
                    ids=[p.label(i*p.columns+c) for i in (a,b) for c in range(k,end+1)]
                    if any(i not in by for i in ids):continue
                    leads=[E[i] for i in ids if i in E and E[i]['score']>=.50 and E[i]['support']>=.65]
                    L=set(e['site'] for e in leads);m=end-k+1
                    lr=[sum(i in L for i in ids[:m]),sum(i in L for i in ids[m:])]
                    if min(lr)<max(2,math.ceil(.5*m)):continue
                    # End pins help disambiguate count and translation.
                    ends=sum(i in L for i in (ids[0],ids[m-1],ids[m],ids[-1]))
                    if ends<3:continue
                    fraction=len(leads)/len(ids)
                    rank=.5*fraction+.5*np.mean([e['score'] for e in leads])-.04*(abs(k-xmin)+abs(end-xmax))
                    results.append({'sites':ids,'score':float(rank),'leads':leads,'observed_fraction':fraction})
        return sorted(results,key=lambda a:a['score'],reverse=True)
    def geometry_options(self,kind,poly,center,ev):
        """Non-evidential alternatives for review, never connection claims."""
        if kind=='DIP':return []
        n=3 if kind=='Radial 3' else 2
        near=[s for s in self.sites if not s.rail and dist_poly(poly,np.array(s.plane))>=-1.25]
        near=sorted(near,key=lambda s:np.linalg.norm(np.array(s.plane)-center))[:18]
        # Axial alternatives need at least one confidently visible end.
        supported={e['site']:e for e in ev if e['score']>=.58 and e['support']>=.70 and e['continuation']<=.33}
        if kind=='Axial 2':
            if not supported:return []
            ids={s.id for s in near};near += [s for s in self.sites if s.id in supported and s.id not in ids and not s.rail]
        options=[]
        for g in combinations(near,n):
            pts=np.array([s.plane for s in g]);v=pts-center;ss=[np.linalg.norm(pts[i]-pts[j]) for i,j in combinations(range(n),2)]
            if kind=='Axial 2':
                if not any(s.id in supported for s in g) or max(ss)>12:continue
                dot=np.dot(v[0],v[1])/max(.001,np.linalg.norm(v[0])*np.linalg.norm(v[1]))
                if dot>-.76:continue
                score=-abs(np.linalg.norm(v[0])-np.linalg.norm(v[1]))-.25*max(ss)
            else:
                if max(ss)>2.3 or min(ss)<.7:continue
                if n==3 and abs(np.linalg.det(np.stack([pts[1]-pts[0],pts[2]-pts[0]])))>.3:continue
                score=-np.linalg.norm(pts.mean(0)-center)-.2*max(ss)
            score+=sum(.75 for s in g if s.id in supported)
            options.append((float(score),[s.id for s in g]))
        options.sort(reverse=True)
        return [dict(sites=ids,reason='Geometry only; hidden lead positions are not observed.') for _,ids in options[:3]]
    def one(self,r):
        kind=package(r.label,r.package)
        result={'id':r.id,'label':r.label,'source':r.source,'box':list(r.box),'package':kind,'status':'Unresolved','reason':'','proposed_sites':[],'options':[],'evidence_sites':[],'manual_sites':[],'geometry_options':[],'pin_evidence':[]}
        if kind=='Manual':result['reason']='Package/pin count not reliable from class alone; manually select sites.';return result
        if self.source_pitch<10:result['reason']='Acquired hole pitch is under 10 pixels; move closer or use full-resolution snapshot.';return result
        p=self.polys[r.id];c=p.mean(0)
        if np.any(~np.isfinite(p)) or abs(cv2.contourArea(np.float32(p)))<.04:
            result['reason']='Region is invalid or too small.';return result
        if min(self.coords[:,0])>c[0]+1 or max(self.coords[:,0])<c[0]-1 or min(self.coords[:,1])>c[1]+1 or max(self.coords[:,1])<c[1]-1:
            result['reason']='Body centre is outside mapped board.';return result
        ev=self.candidates(r,p,c);result['evidence_sites']=ev[:10]
        hs=self.dip(r,p,c,ev) if kind=='DIP' else self.hypothesis(r,kind,p,c,ev)
        if not hs:
            result['geometry_options']=self.geometry_options(kind,p,c,ev);result['reason']='No complete package-consistent visible lead set. Hidden or bent pins need review.';return result
        top=hs[0];margin=top['score']-(hs[1]['score'] if len(hs)>1 else 0.)
        result['options']=hs[:3];result['rank_score']=top['score'];result['rank_margin']=float(margin)
        result['proposed_sites']=top['sites']
        leads=top['leads']
        strong=(all(e['score']>=.58 and e['support']>=.70 and e['tail_support']>=.55 and e['head_support']>=.55 and e['continuation']<=.33 for e in leads) if kind!='DIP' else top['observed_fraction']>=.75 and top['score']>=.66)
        visible={e['site'] for e in leads if e['score']>=.50 and e['support']>=.65}
        rail_ids={s.id for s in self.sites if s.rail}
        result['pin_evidence']=[{'site':i,'basis':'provisional rail' if i in rail_ids else ('lead supported' if i in visible else 'geometry only')} for i in top['sites']]
        if strong and len(visible)==len(top['sites']) and margin>=.10 and not any(i in rail_ids for i in top['sites']):
            result['status']='Strong proposal';result['reason']='Compatible package geometry, visible lead evidence and separated alternatives. Verify before use.'
        else:
            result['status']='Review candidate';result['reason']='Incomplete/ambiguous visual evidence, or provisional rail location. Do not infer a connection.'
        return result
    def run(self):
        out=[self.one(r) for r in self.regions];claims={}
        for r in out:
            if r['status']=='Strong proposal':
                for s in r['proposed_sites']:claims.setdefault(s,[]).append(r)
        for s,rs in claims.items():
            if len(rs)>1:
                for r in rs:r['status']='Review candidate';r['reason']='Multiple regions propose the same physical site '+s+'. Resolve manually.'
        return out

def export_map(reg,results):
    return {'schema':'eps-v16-pin-proposals-1','grid':reg.export(),'warning':'Visual proposals only. Manual confirmation records user review, not electrical continuity. No polarity, IC pin numbers, rail continuity, wire tracing or schematic. Never assume hidden pins are connected.','components':results}

def overlay(image,sites,results,selected=None,show_all=False):
    im=image.copy().convert('RGB');d=ImageDraw.Draw(im);by={s.id:s for s in sites}
    try:font=ImageFont.truetype('DejaVuSans.ttf',max(12,im.width//100))
    except OSError:font=ImageFont.load_default()
    for r in results:
        if selected is not None and r['id']!=selected and not show_all:continue
        status=r['status'];col={'Strong proposal':'#1be2aa','Manual review':'#6ec5ff','Review candidate':'#ffbd45','Unresolved':'#ff7b79'}.get(status,'#ffbd45')
        d.rectangle(r['box'],outline=col,width=max(2,im.width//550))
        d.text((r['box'][0],r['box'][1]),r['id']+' '+r['label'],fill=col,font=font,stroke_width=1,stroke_fill='#151515')
        ids=r['manual_sites'] if status=='Manual review' else r['proposed_sites']
        observed={e['site']:e for e in (r['options'][0]['leads'] if r['options'] else [])}
        geometrical={e['site'] for e in r.get('pin_evidence',[]) if e['basis']=='geometry only'}
        for k in ids:
            if k not in by:continue
            x,y=by[k].xy;rad=max(4,im.width//170)
            if k in observed and status!='Manual review':
                path=observed[k]['path'];d.line([tuple(t) for t in path],fill=col,width=max(2,im.width//700))
            if status!='Manual review' and (k not in observed or k in geometrical):
                d.rectangle((x-rad,y-rad,x+rad,y+rad),outline=col,width=2) # geometry-only point
            else:d.ellipse((x-rad,y-rad,x+rad,y+rad),outline=col,width=3)
            d.text((x+rad,y-2*rad),k,fill=col,font=font,stroke_width=1,stroke_fill='black')
    return im
