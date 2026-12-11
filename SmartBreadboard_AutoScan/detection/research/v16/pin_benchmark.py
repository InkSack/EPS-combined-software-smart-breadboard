"""Reproducible annotated synthetic component-to-hole data, not physical camera images."""
import sys,math,json,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFilter
from board_registration import Profile,Registration,project,register
from pin_mapping import Region,PinMapper,overlay

def scene(seed,kind='axial',stress='normal'):
    rng=np.random.default_rng(seed);columns=17 if seed%3 else 30
    p=Profile(columns);pitch=int(rng.integers(19,32));pad=2.0
    w=round((columns-1+2*pad)*pitch);h=round((p.rows[-1]+2*pad)*pitch)
    H0=np.array([[pitch,0,pad*pitch],[0,pitch,pad*pitch],[0,0,1.]])
    bg=int(rng.integers(177,238)) if seed%6 else int(rng.integers(55,96))
    image=Image.new('RGB',(w,h),(bg,bg,min(255,bg+3)));d=ImageDraw.Draw(image)
    def xy(z):return tuple(project(H0,[z])[0])
    for q in p.points:
        x,y=xy(q);rad=pitch*.17
        d.rectangle((x-rad,y-rad,x+rad,y+rad),fill=(max(5,bg-95),)*3)
    d.rectangle((pitch*.6,xy([0,5.1])[1],w-pitch*.6,xy([0,5.9])[1]),fill=(max(6,bg-34),)*3)
    regions=[];truth=[];labels=[]
    def wire(a,b,visible=True):
        if not visible:return
        a=np.array(a);b=np.array(b);v=b-a;v=v/max(np.linalg.norm(v),1e-8);n=np.array([-v[1],v[0]])
        bend=rng.uniform(-.12,.12) if stress not in ('bent','complex') else rng.uniform(-.3,.3)
        curve=[xy(a+(b-a)*t+n*np.sin(np.pi*t)*bend) for t in np.linspace(0,1,17)]
        # Metal lead is dark on white or bright on black; specularity varies.
        lead=int(np.clip(bg+(-1 if bg>130 else 1)*rng.integers(40,118),8,245));width=max(2,round(pitch*rng.uniform(.075,.13)))
        d.line(curve,fill=(lead,lead,min(255,lead+4)),width=width)
    def body(bounds,c):
        x1,y1=xy(bounds[:2]);x2,y2=xy(bounds[2:]);d.rounded_rectangle((x1,y1,x2,y2),radius=max(2,int(pitch*.17)),fill=c)
    def add(label,box,ids):
        regions.append((label,box));truth.append(ids)
    def label(q):
        a=int(np.argmin(np.abs(p.rows-q[1])));return p.label(a*columns+round(q[0]))
    if kind=='axial':
        x=int(rng.integers(4,columns-4));y=float(rng.choice([1,2,3,8,9,10]));vertical=seed%3==0
        if vertical:y=2 if seed%2 else 9;ends=[(x,y-2),(x,y+2)];half=.95;box=(x-.40,y-half,x+.40,y+half)
        else:
            spans=int(rng.integers(4,7));a=x-spans//2;b=a+spans;ends=[(a,y),(b,y)];x=(a+b)/2;box=(x-1.05,y-.40,x+1.05,y+.40)
        c=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2]);wire(c,ends[0],stress!='hidden');wire(c,ends[1],stress not in ('hidden','one_missing'))
        body(box,(173,129,87) if seed%2 else (43,68,142))
        # resistor bands
        if vertical:
            for delta,color in [(-.6,(100,49,34)),(-.2,(25,22,20)),(.35,(210,121,39))]:
                d.line([xy([x-.39,y+delta]),xy([x+.39,y+delta])],fill=color,width=max(2,int(pitch*.11)))
        else:
            for delta,color in [(-.7,(100,49,34)),(-.25,(25,22,20)),(.35,(210,121,39))]:
                d.line([xy([x+delta,y-.38]),xy([x+delta,y+.38])],fill=color,width=max(2,int(pitch*.11)))
        add('Resistor' if seed%4 else 'Diode',box,[label(q) for q in ends])
    elif kind in ('radial','triple'):
        n=2 if kind=='radial' else 3;x=int(rng.integers(3,columns-4));y=float(rng.choice([2,3,9,10]));ends=[(x+j,y) for j in range(n)];mid=x+(n-1)/2
        # offset projected package leaving actual leads visible under it
        box=(mid-max(.85,(n-1)/2+.35),y-1.9,mid+max(.85,(n-1)/2+.35),y-.74)
        if stress=='hidden':box=(mid-1.25,y-.9,mid+1.25,y+.9)
        for j,q in enumerate(ends):wire((q[0],y-1),q,stress!='hidden' and not(stress=='one_missing' and j==n-1))
        body(box,(31,34,38) if n==3 else (179,42,34))
        add('Transistor / TO-92' if n==3 else 'LED',box,[label(q) for q in ends])
    elif kind=='dip':
        n=int(rng.integers(4,8));x=int(rng.integers(2,columns-n-1));box=(x-.32,4.83,x+n-1+.32,6.17)
        ends=[(x+j,y) for y in [4.,7.] for j in range(n)]
        for j,q in enumerate(ends):
            wire((q[0],5.5),q,stress!='hidden' and not(stress=='one_missing' and j==n-1))
        body(box,(31,33,38));add('DIP integrated circuit',box,[label(q) for q in ends])
    if stress=='complex':
        # Nearby visible conductor and disconnected distraction (not a second component).
        b=regions[0][1];y=b[3]+.75
        if y<11:wire((max(0,b[0]-1),y),(min(columns-1,b[2]+1),y))
    arr=np.asarray(image);theta=rng.uniform(-.30,.30) if seed%2 else 0
    # Mild perspective, independent scale/rotation and translation.
    W=w+int(pitch*4);T=h+int(pitch*4)
    src=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    center=np.array([w/2,h/2]);R=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    dest=(src-center)@R.T+np.array([W/2,T/2])+rng.uniform(-pitch*.28,pitch*.28,(4,2))
    H1=cv2.getPerspectiveTransform(src,dest.astype('float32'));a=cv2.warpPerspective(arr,H1,(W,T),borderValue=(70,80,90))
    if seed%4==0:a=cv2.GaussianBlur(a,(3,3),.65)
    if seed%5==0:a=np.clip(a.astype(float)+rng.normal(0,2.1,a.shape),0,255).astype('uint8')
    H=H1@H0;im=Image.fromarray(a)
    boxes=[]
    for i,(cl,b) in enumerate(regions):
        z=project(H,[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]]);lo=z.min(0);hi=z.max(0)
        if stress in ('loose','complex'):lo-=pitch*.13;hi+=pitch*.13
        boxes.append(Region(f'C{i+1}',cl,tuple(np.round(np.r_[lo,hi]).astype(int)),'Synthetic exact body'))
    # Supply true homography to isolate mapping. V15 integration tested separately.
    reg=Registration(p,im.size,H,project(H,p.points),{'valid':True},True,'Exact synthetic fixture','Known grid')
    reg._rail_cache=[]
    return im,reg,boxes,truth

def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=2000);a.add_argument('--count',type=int,default=48);a.add_argument('--out',default='research/v16/development.json');arg=a.parse_args()
    res=[]
    for i in range(arg.count):
        seed=arg.seed+i;kind=['axial','radial','triple','dip'][i%4];stress=['normal','normal','bent','hidden','one_missing','complex','loose','normal'][i//4%8]
        im,reg,regions,truth=scene(seed,kind,stress);t=time.time();m=PinMapper(im,reg,regions);r=m.run()[0];actual=set(truth[0]);pred=set(r['proposed_sites']);strong=r['status']=='Strong proposal'
        row={'seed':seed,'kind':kind,'stress':stress,'expected':truth[0],'status':r['status'],'predicted':r['proposed_sites'],'correct':actual==pred,'strong':strong,'seconds':round(time.time()-t,3),'rank_score':r.get('rank_score'),'rank_margin':r.get('rank_margin')}
        res.append(row);print(seed,kind,stress,r['status'],actual==pred,r['proposed_sites'],truth[0],flush=True)
    Path(arg.out).write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
