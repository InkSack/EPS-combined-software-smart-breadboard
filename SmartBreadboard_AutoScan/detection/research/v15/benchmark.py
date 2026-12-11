"""Reproducible independent exact-coordinate geometry stress tests. Synthetic is not camera accuracy."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from board_registration import *
from board_map import build
from PIL import Image,ImageDraw,ImageFilter
import argparse

def render(seed,columns=30,stress='normal'):
    r=np.random.default_rng(seed);p=Profile(columns);s=int(r.integers(12,27));m=round(s*1.4);rail=columns in (30,63)
    pad=3.5*s if rail else 0;oy=m+pad
    w=int((columns-1)*s+2*m);h=int(p.rows[-1]*s+2*(m+pad))
    dark=seed%7==0;bg=tuple(r.integers(38,125,3).tolist());body=(53,70,108) if dark else tuple(r.integers(198,241,3).tolist());hole=(11,14,25) if dark else tuple(r.integers(33,75,3).tolist())
    im=Image.new('RGB',(w,h),body);d=ImageDraw.Draw(im)
    d.rectangle((m//2,oy+4.6*s,w-m//2,oy+6.4*s),fill=tuple(max(0,c-25) for c in body))
    rad=max(2,int(s*.19))
    for row in p.rows:
        for col in range(columns):
            x,y=m+col*s,oy+row*s
            if seed%3:d.rectangle((x-rad,y-rad,x+rad,y+rad),fill=hole)
            else:d.ellipse((x-rad,y-rad,x+rad,y+rad),fill=hole)
    if rail:
        g=5 if columns==30 else 10;xs=np.concatenate([np.arange(5)+i*6 for i in range(g)]).astype(float);xs+=(columns-1-xs[-1])/2
        for row in [-3,-2,p.rows[-1]+2,p.rows[-1]+3]:
            for col in xs:
                x,y=m+col*s,oy+row*s;d.rectangle((x-rad,y-rad,x+rad,y+rad),fill=hole)
        for row,color in [(-3.5,'red'),(-1.55,'blue'),(p.rows[-1]+1.55,'red'),(p.rows[-1]+3.5,'blue')]:
            d.line((m,oy+row*s,w-m,oy+row*s),fill=color,width=max(1,s//10))
    # Printed-number lookalikes and actual raised part bodies.
    for c in range(0,columns,5):
        d.text((m+c*s-4,oy-s*.9),str(c+1),fill=hole)
    for _ in range(int(r.integers(3,9)) if stress!='heavy' else 18):
        x=r.uniform(m,w-m);y=r.uniform(oy,oy+p.rows[-1]*s)
        d.line((x-2*s,y,x+2*s,y),fill=(100,105,103),width=2)
        d.rounded_rectangle((x-s,y-s*.48,x+s,y+s*.48),radius=max(2,s//4),fill=tuple(r.integers(45,180,3).tolist()))
        if r.random()<.45:d.line((x,y,x+s*r.uniform(-4,4),y+s*r.uniform(-4,4)),fill=tuple(r.integers(30,245,3).tolist()),width=max(2,s//5))
    angle=r.uniform(-math.pi,math.pi);c=np.cos(angle);si=np.sin(angle)
    q=np.float32([[0,0],[w,0],[w,h],[0,h]])
    q2=(q-q.mean(0))@np.array([[c,si],[-si,c]])
    q2+=r.uniform(-1,1,(4,2))*np.array([min(w,h)*.10,min(w,h)*.13])
    low=q2.min(0);span=np.ptp(q2,axis=0);margin=int(s*3.5);q2=q2-low+margin
    W,H=np.ceil(span+2*margin).astype(int);M=cv2.getPerspectiveTransform(q,q2.astype('float32'))
    a=cv2.warpPerspective(np.array(im),M,(W,H),borderValue=bg)
    if seed%3==0:
        light=np.linspace(.66,1.12,W)[None,:,None];a=np.clip(a.astype(float)*light,0,255).astype('uint8')
    if seed%4==0:a=cv2.GaussianBlur(a,(3,3),.7)
    if seed%5==0:a=np.clip(a.astype(float)+r.normal(0,3,a.shape),0,255).astype('uint8')
    true=M@np.array([[s,0,m],[0,s,oy],[0,0,1.]])
    if stress=='cropped':
        # Deliberately remove ~30% of one projected terminal axis.
        a=a[:,int(W*.30):];true=np.array([[1,0,-int(W*.30)],[0,1,0],[0,0,1]])@true
    if stress=='background':
        a[:]=bg
        # Texture and label distractors, not a terminal lattice.
        for _ in range(180):
            x=r.integers(0,a.shape[1]);y=r.integers(0,a.shape[0]);cv2.circle(a,(int(x),int(y)),int(r.integers(1,4)),(30,30,30),-1)
    if stress=='regular':
        # A perforated panel with no centre trench.
        for row in (5,6):
            for col in range(columns):
                xx,yy=project(true,[[col,row]])[0];cv2.circle(a,(round(xx),round(yy)),rad,hole,-1)
    return Image.fromarray(a),p,true

def error(r,true):
    if not r.valid:return None
    p=r.profile;pred=project(r.H,p.points);gt=project(true,p.points).reshape(10,p.columns,2)
    scores=[]
    for flip in ((False,False),(True,False),(False,True),(True,True)):
        g=gt[::-1] if flip[1] else gt;g=g[:,::-1] if flip[0] else g
        e=np.linalg.norm(project(np.linalg.inv(true),pred)-project(np.linalg.inv(true),g.reshape(-1,2)),axis=1)
        scores.append((float(np.median(e)),float(np.percentile(e,95)),float(e.max())))
    return min(scores)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--count',type=int,default=60);ap.add_argument('--seed',type=int,default=6100);ap.add_argument('--out',default='research/v15/benchmark.json');args=ap.parse_args()
    out=[]
    for k in range(args.count):
        stress=['normal']*5+['heavy','cropped','background','regular'];stress=stress[k%len(stress)];seed=args.seed+k;n=[17,30,63][(k//9+k)%3]
        im,p,H=render(seed,n,stress);t=time.perf_counter();r=register(im,p);e=error(r,H)
        row=dict(seed=seed,columns=n,stress=stress,valid=r.valid,correct=(bool(e and e[1]<.35) if stress not in ('cropped','background','regular') else not r.valid),error_pitch=e,seconds=round(time.perf_counter()-t,3),quality=r.quality)
        out.append(row)
        print(seed,n,stress,r.valid,'correct',row['correct'],'error',None if e is None else [round(x,3) for x in e],flush=True)
    Path(args.out).write_text(json.dumps(out,indent=2));print('Correct/total',sum(x['correct'] for x in out),len(out),flush=True)
if __name__=='__main__':main()
