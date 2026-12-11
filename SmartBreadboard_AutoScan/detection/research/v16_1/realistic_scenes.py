"""Procedural pin-endpoint dataset: varied board textures, curved metal leads,
body heights, mixed reflectance, lighting, registration errors, and occlusions.
Geometry is known by construction; these are NOT camera photographs."""
import math
import numpy as np
import cv2
from PIL import Image,ImageDraw
from board_registration import Profile,Registration,project
from pin_mapping import Region

def scene(seed,kind,stress,return_reference=False):
    rng=np.random.default_rng(seed)
    p=Profile(17 if seed%3 else 30);P=int(rng.integers(15,41));pad=2.8
    w=int((p.columns-1+2*pad)*P);h=int((p.rows[-1]+2*pad)*P)
    H0=np.array([[P,0,pad*P],[0,P,pad*P],[0,0,1.]])
    base=np.array([[222,221,216],[190,192,187],[43,52,89],[30,29,28],[218,220,228],[122,146,145]][seed%6],float)
    im=Image.new('RGB',(w,h),tuple(map(int,base)));d=ImageDraw.Draw(im)
    def xy(q):return tuple(project(H0,[q])[0])
    def rgb(a):return tuple(np.clip(a,0,255).astype(int))
    for q in p.points:
        x,y=xy(q);s=P*rng.uniform(.14,.20);outer=P*.23
        d.rounded_rectangle((x-outer,y-outer,x+outer,y+outer),radius=max(1,int(P*.05)),fill=rgb(base+15))
        d.rectangle((x-s,y-s,x+s,y+s),fill=rgb(base*.28))
        if rng.random()<.82:
            d.line((x-s*.6,y+s*.5,x+s*.3,y+s*.5),fill=rgb(base*.65+35),width=max(1,int(P*.035)))
    d.rectangle((P*.8,xy([0,5.0])[1],w-P*.8,xy([0,6.0])[1]),fill=rgb(base*.57))
    blank=np.asarray(im).copy() if return_reference else None
    # Render each lead as a multi-shade curved metal cylinder with an actual
    # termination at its grid site. Its geometry is independent of tracer.
    def lead(a,b,visible=True,strong=False):
        if not visible:return
        a,b=np.array(a,float),np.array(b,float);v=b-a;L=np.linalg.norm(v);v=v/max(L,1e-8);n=np.array([-v[1],v[0]])
        u=np.linspace(0,1,50)
        bend=rng.uniform(-.14,.14) if stress=='normal' else rng.uniform(-.57,.57)
        twice=rng.uniform(-.20,.20) if stress in ('bent','clutter','loose','registration') else 0.
        z=a+(b-a)*u[:,None]+n*(bend*np.sin(np.pi*u)+twice*np.sin(2*np.pi*u))[:,None]
        curve=[xy(q) for q in z]
        width=max(2,round(P*rng.uniform(.065,.145)))
        # Lead can be dark, bright, or have changing contrast on dark boards.
        if base.mean()>135:metal=np.array([rng.integers(75,185)]*3,float)
        else:metal=np.array([rng.integers(120,239)]*3,float)
        if stress=='lowcontrast':metal=base*.48+metal*.52
        shade=rgb(metal-27)
        d.line(curve,fill=shade,width=width+max(1,int(P*.035)))
        d.line(curve,fill=rgb(metal),width=width)
        if width>=3:
            offsets=z+n*rng.uniform(-.038,.038)
            d.line([xy(q) for q in offsets],fill=rgb(metal+45),width=max(1,width//3))
        if stress=='clutter' and rng.random()<.3:
            # A short obstruction crossing the middle, not a new endpoint.
            r=z[len(z)//2];s=P*.08;X,Y=xy(r);d.ellipse((X-s,Y-s,X+s,Y+s),fill=rgb(base))
    def body(c,axis,L,W,color,style):
        c=np.array(c);axis=np.array(axis);n=np.array([-axis[1],axis[0]])
        q=np.array([c-axis*L/2-n*W/2,c+axis*L/2-n*W/2,c+axis*L/2+n*W/2,c-axis*L/2+n*W/2])
        if style=='led':
            pts=[xy(c+axis*L/2*np.cos(t)+n*W/2*np.sin(t)) for t in np.linspace(0,2*np.pi,42)];d.polygon(pts,fill=rgb(color));q=np.array(q)
        else:d.polygon([xy(v) for v in q],fill=rgb(color))
        if style=='resistor':
            for x,col in [(-.32,(100,53,34)),(-.10,(35,31,29)),(.21,(195,108,36)),(.38,(182,153,70))]:
                d.line([xy(c+axis*(x*L)+n*W*.47),xy(c+axis*(x*L)-n*W*.47)],fill=col,width=max(1,int(P*.09)))
        d.line([xy(c-axis*L*.4-n*W*.23),xy(c+axis*L*.4-n*W*.23)],fill=rgb(np.array(color)+25),width=max(1,int(P*.045)))
        return q
    def label(q):
        k=int(np.argmin(np.abs(p.rows-q[1])));return p.label(k*p.columns+int(round(q[0])))
    y=float(rng.choice([1,2,3,8,9,10]));x=int(rng.integers(5,p.columns-5));c=np.array([x,y],float)
    visibility=[];style='normal'
    if kind=='axial':
        # horizontal, vertical, diagonal and asymmetrically bent package mounts.
        if seed%5==0:
            y=2.;x=int(rng.integers(3,p.columns-3));ends=np.array([[x,0.],[x+int(rng.integers(-1,2)),4.]])
        else:
            span=int(rng.integers(3,8));x=int(rng.integers(4,p.columns-4));y=float(rng.choice([1,2,3,8,9,10]))
            endy=y+int(rng.choice([-1,0,0,0,1])) if stress!='normal' else y
            ends=np.array([[x-span//2,y],[x-span//2+span,endy]])
        c=ends.mean(0);axis=ends[1]-ends[0];axis/=np.linalg.norm(axis);n=np.array([-axis[1],axis[0]])
        c+=n*(rng.uniform(-.30,.30) if stress!='normal' else rng.uniform(-.08,.08))
        L=float(rng.uniform(1.25,min(2.65,np.linalg.norm(ends[1]-ends[0])-.4)));W=float(rng.uniform(.55,.92))
        cl=['Resistor','Diode','Fuse'][seed%3];color=[(177,132,82),(50,55,58),(64,102,151)][seed%3];style='resistor' if cl=='Resistor' else 'normal'
        starts=[c-axis*L*.48,c+axis*L*.48]
    elif kind in ('radial','triple'):
        n=2 if kind=='radial' else 3
        axis=np.array([1.,0.]) if seed%5 else np.array([0.,1.])
        # terminal sites always on actual grid.
        if axis[1]:
            y=1. if n==2 else 0.;x=int(rng.integers(3,p.columns-3))
        ends=np.array([np.array([x,y])+j*axis for j in range(n)])
        normal=np.array([-axis[1],axis[0]])
        sign=-1 if seed%2 else 1
        offset=rng.uniform(.80,1.6) if stress!='hidden' else .0
        c=ends.mean(0)+normal*sign*offset
        L=float(max(1.25,n-1+rng.uniform(.45,1.05)));W=float(rng.uniform(.70,1.25))
        starts=[c+axis*((q-ends.mean(0))@axis)*.85-normal*sign*W*.45 for q in ends]
        cl='Transistor / TO-92' if kind=='triple' else ['LED','Ceramic capacitor','Electrolytic capacitor'][seed%3]
        color=(38,40,41) if kind=='triple' else [(184,44,50),(222,154,35),(50,76,91)][seed%3];style='led' if cl=='LED' else 'normal'
    else:
        n=int(rng.integers(4,9));x=int(rng.integers(2,p.columns-n-1));ends=np.array([[x+j,y] for y in [4.,7.] for j in range(n)])
        c=np.array([x+(n-1)/2,5.5]);axis=np.array([1.,0.]);L=n-1+rng.uniform(.42,.75);W=rng.uniform(1.35,2.25)
        starts=[np.array([q[0],c[1]+np.sign(q[1]-c[1])*W*.47]) for q in ends];cl='DIP integrated circuit';color=(29,31,34)
    for j,(a,b) in enumerate(zip(starts,ends)):
        visible=stress!='hidden' and not (stress=='one_missing' and j==len(ends)-1)
        visibility.append(bool(visible));lead(a,b,visible)
    q=body(c,axis,L,W,color,style)
    if stress in ('clutter','registration'):
        # Several unrelated bent conductors at nearby pitches.
        for k in range(2):
            a=np.array([max(0,min(p.columns-1,c[0]+rng.uniform(-3,3))),float(rng.choice([0,1,2,3,4,7,8,9,10,11]))])
            b=a+np.array([rng.uniform(-2,2),rng.uniform(-1,1)])
            lead(a,b)
    arr=np.asarray(im).astype(np.float32)
    gx=np.linspace(-1,1,w)[None,:];gy=np.linspace(-1,1,h)[:,None]
    shade=1+float(rng.uniform(-.17,.17))*gx+float(rng.uniform(-.14,.14))*gy
    arr=np.clip(arr*shade[:,:,None]+rng.normal(0,rng.uniform(.8,3.3),arr.shape),0,255).astype('uint8')
    if seed%4==0 or stress=='lowcontrast':arr=cv2.GaussianBlur(arr,(3,3),rng.uniform(.5,1.05))
    theta=rng.uniform(-.39,.39);Wout=w+int(P*5);Hout=h+int(P*5)
    src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    dest=(src-[w/2,h/2])@R.T+[Wout/2,Hout/2]+rng.uniform(-P*.5,P*.5,(4,2))
    H1=cv2.getPerspectiveTransform(src,dest.astype('float32'));arr=cv2.warpPerspective(arr,H1,(Wout,Hout),borderValue=(70,72,74))
    H=H1@H0;image=Image.fromarray(arr)
    z=project(H,q);lo=z.min(0);hi=z.max(0)
    margin=P*rng.uniform(.06,.35) if stress=='loose' else P*.035
    lo-=margin;hi+=margin
    region=Region('C1',cl,tuple(np.round(np.r_[lo,hi]).astype(int)),'Synthetic package body')
    Hr=H.copy()
    if stress=='registration':
        # Perturb the fitted grid slightly while preserving known site labels.
        Hr[:2,2]+=rng.uniform(-.14,.14,2)*P
    reg=Registration(p,image.size,Hr,project(H,p.points),{'valid':True},True,'Synthetic fixture','Known grid')
    reg._rail_cache=[]
    answer=(image,reg,[region],[[label(e) for e in ends]],[[label(e) for e,v in zip(ends,visibility) if v]])
    if return_reference:
        ref=np.clip(blank*shade[:,:,None],0,255).astype('uint8')
        if seed%4==0 or stress=='lowcontrast':ref=cv2.GaussianBlur(ref,(3,3),.65)
        ref=cv2.warpPerspective(ref,H1,(Wout,Hout),borderValue=(70,72,74))
        return (*answer,Image.fromarray(ref))
    return answer

