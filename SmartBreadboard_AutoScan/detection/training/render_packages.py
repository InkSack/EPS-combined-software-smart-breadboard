"""Offline training scene generator; no user test photos, no network.
Synthetic sprites model packages in units of breadboard hole pitch (2.54 mm).
Optional photographic body cutouts from the separately attributed ElectroCom61 atlas.
"""
from pathlib import Path
import math, random, json
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont

CLASSES=("Resistor","LED","Capacitor","Transistor","IC","Switch","Diode","Inductor","Crystal","Header","Resistor network","TO-220 package","Potentiometer","Buzzer","Fuse")
WEIGHTS=[4,3,3,2,2,2,1.7,1.2,1.2,1,0.8,1.1,0.8,0.6,0.6]
COLORS=[(184,29,25),(27,39,41),(33,99,158),(24,140,76),(219,176,25),(235,231,218),(118,73,37),(131,60,140)]
RGB=[(39,32,28),(116,54,34),(171,39,25),(216,93,17),(202,168,25),(45,117,54),(38,81,166),(103,51,130),(138,138,138),(224,220,212),(186,144,73),(178,178,170)]
S=128
def shade(c,x):return tuple(int(max(0,min(255,v*x))) for v in c)
def u(r,a,b):return r.uniform(a,b)
def rect(d,xy,fill,rad=0,outline=None,width=1):
 xy=tuple(round(x) for x in xy)
 if rad:d.rounded_rectangle(xy,radius=max(1,round(rad)),fill=fill,outline=outline,width=width)
 else:d.rectangle(xy,fill=fill,outline=outline,width=width)
def ellipse(d,xy,fill,outline=None,width=1):d.ellipse(tuple(round(x) for x in xy),fill=fill,outline=outline,width=width)
def line(d,pts,c,w):d.line([(round(x),round(y)) for x,y in pts],fill=c,width=max(1,round(w)),joint="curve")
def cylinder(im,box,c,rad):
 # Cylindrical body shading from broad reflected highlight; rounded ends.
 x,y,x2,y2=map(int,box);w=x2-x+1;h=y2-y+1
 yy=np.arange(h)[:,None]/max(1,h-1)
 factor=.56+.43*np.sin(np.pi*yy)**.55+.15*np.exp(-((yy-.27)/.16)**2)
 arr=np.clip(np.array(c)[None,None,:]*factor[:,:,None]*np.ones((1,w,1)),0,255).astype(np.uint8)
 m=Image.new('L',(w,h));ImageDraw.Draw(m).rounded_rectangle((0,0,w-1,h-1),radius=rad,fill=255)
 im.paste(Image.fromarray(arr),(x,y),m)
def dome(im,box,c,lit=False):
 x,y,x2,y2=map(int,box);w=x2-x+1;h=y2-y+1
 yy,xx=np.mgrid[-1:1:complex(0,h),-1:1:complex(0,w)]
 rr=xx**2+yy**2;z=np.sqrt(np.clip(1-rr,0,1));fac=.42+.64*z+.16*(-xx-yy)
 col=np.clip(np.array(c)[None,None,:]*fac[:,:,None],0,255)
 spot=np.exp(-((xx+.28)**2+(yy+.38)**2)/.013)*.92
 if lit:spot=np.maximum(spot,.6*np.exp(-rr*2.2))
 col=col*(1-spot[:,:,None])+255*spot[:,:,None]
 a=np.stack([col[:,:,0],col[:,:,1],col[:,:,2],(rr<=1)*255],-1).astype(np.uint8)
 im.alpha_composite(Image.fromarray(a,'RGBA'),(x,y))
def package(r,kind):
 """RGBA body only; size width/height in pitches, lead type."""
 w,h=2.,1.;lead='radial'
 im=Image.new('RGBA',(S,S));d=ImageDraw.Draw(im)
 # Build body into 112 x 112, then the generator scales its aspect ratio.
 if kind=='Resistor':
  w=u(r,2,3.2);h=u(r,.68,1.05);lead='axial'
  c=r.choice([(180,150,101),(207,182,132),(177,155,117),(55,129,180),(137,143,153),(45,117,151),(178,177,169),(92,144,142)])
  cylinder(im,(7,16,120,111),c,30)
  # Thin (non-uniform) bands and shoulder bulges.
  for x in [26,45,64,87,103][:r.choice([4,4,5])]:
   x+=r.randint(-5,5);bw=r.randint(4,10);col=r.choice(RGB)
   for y in range(22,106):line(d,[(x,y),(x+bw,y)],shade(col,.60+.46*math.sin(math.pi*(y-14)/100)),1)
  ellipse(d,(10,27,24,98),shade(c,.85));ellipse(d,(106,25,118,101),shade(c,.82))
 elif kind=='Diode':
  w=u(r,1.1,2.5);h=u(r,.50,.9);lead='axial';glass=r.random()<.35;c=(154,81,42) if glass else r.choice([(27,30,32),(34,38,43),(53,48,44)])
  cylinder(im,(8,17,119,111),c,19);rect(d,(93,18,107,110),(187,184,171) if not glass else (43,32,28))
  line(d,[(24,37),(88,37)],shade(c,1.55),3)
 elif kind=='LED':
  w=u(r,1.25,2.15);h=w*u(r,.85,1.4);lead='radial'
  c=r.choice([(211,30,20),(229,49,23),(25,160,40),(203,161,14),(230,115,15),(73,150,214),(196,204,193),(215,207,141),(65,198,80)])
  lit=r.random()<.18
  # Circular flange and perspective dome.
  dome(im,(4,16,123,124),shade(c,.75),False);dome(im,(10,2,117,111),c,lit)
  if r.random()<.30:rect(d,(111,66,123,87),shade(c,.70),2)
 elif kind in ('Capacitor','Electrolytic capacitor','Ceramic capacitor','Film capacitor'):
  v={'Electrolytic capacitor':0.1,'Ceramic capacitor':0.6,'Film capacitor':0.95}.get(kind,r.random())
  if v<.39:
   w=u(r,1.5,3.0);h=w*u(r,.9,1.6);lead='radial';c=r.choice([(29,38,44),(33,59,100),(31,42,38),(45,45,43),(36,66,123)])
   ellipse(d,(4,16,124,124),shade(c,.55))
   rect(d,(6,36,122,111),shade(c,.8),22)
   rect(d,(90,35,110,109),(149,172,177),1)
   for y in [50,72,92]:line(d,[(94,y),(106,y)],shade(c,.5),2)
   dome(im,(5,2,122,85),shade(c,1.12))
   ellipse(d,(20,10,108,74),(157,160,153),(205,210,206),3)
   line(d,[(42,37),(87,37)],(95,98,94),2);line(d,[(64,23),(64,59)],(108,108,105),2)
  elif v<.82:
   w=u(r,.8,1.8);h=w*u(r,.8,1.45);lead='radial'
   c=r.choice([(164,65,24),(188,99,46),(133,72,51),(213,162,19),(170,50,24),(41,114,185),(218,177,46),(157,79,26)])
   dome(im,(9,5,118,121),c);rect(d,(57,104,84,121),shade(c,.72),5)
   if r.random()<.45:
    d.text((42,48),r.choice(['104','22','103','47']),fill=shade(c,.52))
  else:
   w=u(r,1.3,3);h=u(r,.9,1.7);c=r.choice([(177,51,25),(186,58,32),(213,168,44),(35,70,132),(118,73,55)])
   cylinder(im,(3,7,124,120),c,12)
   d.text((33,52),r.choice(['104','223','100n']),fill=shade(c,.56))
 elif kind=='Transistor':
  w=u(r,1.45,2.4);h=w*u(r,.68,1.04);lead='three';c=r.choice([(30,32,33),(35,40,43),(39,37,34),(56,55,53),(22,23,23)])
  dome(im,(5,5,122,124),c)
  rect(d,(7,58,120,116),shade(c,.82),5)
  line(d,[(14,58),(113,58)],shade(c,1.4),2)
  if r.random()<.24:rect(d,(13,62,114,113),(140,144,145),4)
  else:d.text((31,73),r.choice(['2N3904','BC547','S8050','']),fill=shade(c,2.2))
 elif kind=='IC':
  n=r.choice([4,4,7,8,14,16]);w=n*.95;h=u(r,2.6,5.4) if n>=14 else u(r,2.3,3.3);lead='dip'+str(n)
  c=r.choice([(25,27,29),(36,36,37),(45,43,44),(52,55,55),(37,43,52)])
  rect(d,(1,5,125,122),shade(c,.60),4);rect(d,(3,4,123,114),c,3);line(d,[(6,6),(120,6)],shade(c,1.35),3)
  ellipse(d,(9,51,22,66),shade(c,.60));ellipse(d,(9,88,18,102),shade(c,.84))
  if r.random()<.28:rect(d,(4,14,123,102),(214,211,196),1);d.text((15,35),'ATMEGA',fill=(40,38,36))
  else:d.text((24,43),r.choice(['NE555P','74HC00','LM358','ATMEGA','TL072','']),fill=shade(c,1.75))
 elif kind in ('Switch','DIP switch'):
  if kind=='Switch':
   w=u(r,2,3.2);h=w*u(r,.9,1.1);lead='quad'
   rect(d,(2,7,125,125),(34,36,38),5);rect(d,(8,8,118,116),r.choice([(163,170,166),(112,119,123),(177,174,156),(88,91,88)]),3)
   c=r.choice([(25,27,28),(32,34,34),(203,145,55),(174,176,167),(169,163,157)])
   dome(im,(26,24,102,101),c)
   for x in [15,111]:
    for y in [16,109]:ellipse(d,(x-8,y-8,x+8,y+8),(37,39,38))
  else:
   n=r.choice([2,4,6,8]);w=n*1.;h=u(r,2.5,3.1);lead='dip'+str(n);c=r.choice([(186,38,30),(213,68,32),(33,85,163),(32,37,40)])
   rect(d,(1,4,125,124),shade(c,.66),3);rect(d,(2,3,125,111),c,3)
   for k in range(n):
    x=8+116*k/n;ww=116/n
    rect(d,(x,27,x+ww*.6,100),shade(c,.5),1);rect(d,(x+2,r.choice([33,52]),x+ww*.57,89),(222,221,207),1)
 elif kind=='Crystal':
  w=u(r,3.1,4.8);h=u(r,1.4,2.1);lead='axial'
  cylinder(im,(2,7,125,120),r.choice([(165,169,165),(177,157,135),(167,171,173)]),25)
  rect(d,(8,16,119,110),None,25,(218,219,210),3);rect(d,(15,22,112,103),None,20,(113,114,112),2);d.text((40,55),r.choice(['16.000','8.000','12.000']),fill=(117,117,112))
 elif kind=='Inductor':
  if r.random()<.45:
   w=u(r,1.6,3);h=u(r,.85,1.4);lead='axial';c=r.choice([(41,117,93),(76,138,92),(41,80,132),(104,128,86)])
   cylinder(im,(6,12,121,117),c,20)
   for x in (35,57,82):rect(d,(x,16,x+7,114),r.choice(RGB))
  else:
   w=u(r,1.7,3.4);h=w*u(r,.8,1.2);lead='radial'
   ellipse(d,(4,5,122,124),(28,33,40));rect(d,(12,36,113,91),(119,63,30),9)
   for y in range(40,90,6):line(d,[(15,y),(111,y)],(181,104,45),2)
   dome(im,(6,2,122,75),(48,58,67))
 elif kind=='Header':
  n=r.choice([3,4,6,8]);w=n;h=.85;lead='header'+str(n)
  for i in range(n):
   x=1+126*i/n;xx=1+126*(i+1)/n
   rect(d,(x,16,xx-1,112),(31,32,34),2);rect(d,(x+4,25,xx-4,103),(56,56,56),1);rect(d,((x+xx)/2-2,28,(x+xx)/2+2,93),(166,171,162))
 elif kind=='Resistor network':
  n=r.choice([5,6,8,9]);w=n;h=u(r,.8,1.3);lead='header'+str(n);c=r.choice([(207,162,27),(204,134,47),(176,92,40),(30,44,48)])
  cylinder(im,(1,6,126,119),c,8);d.text((18,51),r.choice(['103','472','1321','1333']),fill=shade(c,.5))
 elif kind=='TO-220 package':
  w=u(r,3.3,4.4);h=u(r,3.4,5.4);lead='three';c=r.choice([(30,35,37),(22,24,27),(40,42,43)])
  rect(d,(6,2,121,73),(148,153,151),6);ellipse(d,(48,17,80,43),(30,32,34),(188,190,187),3)
  rect(d,(5,45,123,124),c,4);line(d,[(7,47),(120,47)],shade(c,1.5),3)
 elif kind=='Potentiometer':
  w=u(r,2.6,4.4);h=w*u(r,.85,1.12);lead='three'
  c=r.choice([(31,95,167),(55,131,167),(31,41,43),(115,113,101)])
  rect(d,(4,5,123,124),c,5);dome(im,(29,30,99,98),(201,202,188));line(d,[(38,60),(89,68)],(75,75,67),9)
 elif kind=='Buzzer':
  w=u(r,3,5.6);h=w*u(r,.9,1.1);lead='radial';c=r.choice([(29,31,32),(30,43,54),(46,46,43)])
  dome(im,(3,3,125,124),c);dome(im,(11,9,117,113),shade(c,1.12));ellipse(d,(55,45,75,66),(14,15,16))
 elif kind=='Photoresistor':
  w=u(r,1.4,2.2);h=w*u(r,.75,1.10);lead='radial'
  dome(im,(4,5,124,123),r.choice([(188,154,91),(176,133,86),(193,175,133)]))
  for y in range(32,98,11):
   line(d,[(33,y),(94,y),(94 if (y//11)%2 else 33,y+8)],(117,66,38),5)
 elif kind=='Thermistor':
  w=u(r,.7,1.8);h=w*u(r,.85,1.25);lead='radial'
  dome(im,(5,4,123,124),r.choice([(33,38,35),(50,99,67),(47,85,129),(156,73,44)]))
  if r.random()<.4:d.text((30,52),'NTC',fill=(181,184,171))
 elif kind=='Bridge rectifier':
  w=u(r,2.8,5);h=u(r,1.8,3.8);lead='header4';c=r.choice([(31,32,33),(44,44,43),(65,62,58)])
  rect(d,(4,4,125,124),c,6);d.text((17,43),'~ + - ~',fill=(190,191,185));d.text((35,70),'DB107',fill=(154,155,147))
 elif kind=='IC socket':
  n=r.choice([4,7,8,14]);w=n;h=u(r,2.5,3.8);lead='dip'+str(n)
  rect(d,(3,3,125,124),(35,37,36),5);d.rectangle((9,32,119,94),fill=(225,221,209))
  for i in range(n):
   x=9+110*(i+.5)/n
   for y in (17,110):ellipse(d,(x-5,y-7,x+5,y+7),(164,163,151),(23,25,24),2)
 elif kind=='Rocker switch':
  w=u(r,3,5);h=u(r,3,5);lead='three';c=r.choice([(34,36,36),(173,44,30),(47,65,107)])
  rect(d,(1,2,126,126),(36,37,35),7);rect(d,(12,14,115,114),c,8)
  d.text((51,28),'I',fill=(228,225,210));d.text((49,81),'O',fill=(228,225,210))
 elif kind=='7-segment display':
  w=u(r,3,5);h=u(r,4,6);lead='dip5';c=r.choice([(33,34,34),(103,105,102)])
  rect(d,(2,2,126,126),c,5)
  segs=[(39,16,86,23),(39,59,86,66),(39,102,86,109),(30,26,37,56),(89,26,96,56),(30,70,37,99),(89,70,96,99)]
  for b in segs:rect(d,b,r.choice([(153,33,22),(216,209,191),(75,30,25)]),2)
  ellipse(d,(103,102,113,112),(188,45,29))
 else: # fuse
  w=u(r,2.3,4.6);h=u(r,.8,1.4);lead='axial';c=r.choice([(168,188,181),(189,199,197),(89,119,129)])
  cylinder(im,(2,13,125,115),c,12);cylinder(im,(2,13,25,115),(160,169,169),6);cylinder(im,(102,13,125,115),(160,169,169),6);line(d,[(24,64),(102,64)],(111,115,114),3)
 bbox=im.getbbox()
 return im.crop(bbox),w,h,lead

@lru_cache(maxsize=1)
def library():
 r=random.Random(1093)
 result={c:[package(r,c) for _ in range(60)] for c in CLASSES}
 return result

def wire(d,r,pts,pitch):
 c=r.choice(COLORS[:6]);ww=max(2,int(pitch*u(r,.31,.58)))
 a=[(x+pitch*.12,y+pitch*.16) for x,y in pts]
 line(d,a,(116,111,98),ww+2)
 line(d,pts,shade(c,.62),ww+2);line(d,pts,c,ww)
 line(d,[(x-ww*.12,y-ww*.17) for x,y in pts],shade(c,1.36),max(1,ww*.16))
 for x,y in pts[::max(1,len(pts)-1)]:ellipse(d,(x-ww/2,y-ww/2,x+ww/2,y+ww/2),c)
def body_leads(d,r,cx,cy,w,h,angle,typ,pitch):
 ca,sa=math.cos(math.radians(angle)),math.sin(math.radians(angle))
 def rot(x,y):return cx+x*ca+y*sa,cy-x*sa+y*ca
 pin=[]
 if typ=='axial':
  pin=[[(w*.40,0),(w*.60+pitch*u(r,.25,1.2),u(r,-.3,.3)*pitch)],[(-w*.40,0),(-w*.60-pitch*u(r,.25,1.2),u(r,-.3,.3)*pitch)]]
 elif typ=='radial' or typ=='three':
  n=2 if typ=='radial' else 3
  for i in range(n):
   t=(i-(n-1)/2)*min(pitch,w*.30)
   pin.append([(t,h*.32),(t+u(r,-.15,.15)*pitch,h*.50+pitch*u(r,.1,.85))])
 elif typ.startswith('dip') or typ.startswith('header'):
  n=int(typ[3:] if typ.startswith('dip') else typ[6:])
  for i in range(n):
   t=(i-(n-1)/2)*w/n
   for a in [-1,1] if typ.startswith('dip') else [1]:
    pin.append([(t,a*h*.40),(t,a*(h*.5+pitch*u(r,.2,.52)))])
 elif typ=='quad':
  for x in [-w*.3,w*.3]:
   for y in [-1,1]:pin.append([(x,y*h*.4),(x,y*(h*.5+.25*pitch))])
 for pts in pin:
  p=[rot(x,y) for x,y in pts]
  line(d,[(x+.12*pitch,y+.10*pitch) for x,y in p],(96,91,83),pitch*.13)
  line(d,p,(103,108,106),pitch*.13);line(d,p,(207,211,204),pitch*.055)

def scene(seed,size=384,photographic_sprites=None):
 r=random.Random(seed);rng=np.random.default_rng(seed+829)
 pitch=u(r,8,26);pitch= r.choice([pitch,u(r,5.2,9),u(r,26,38)]) if r.random()<.16 else pitch
 # Whole board or close-up. Rail / groove locations are anchored to grid.
 board=r.random()<.94
 c=r.choice([(229,225,210),(214,214,206),(242,240,228),(191,194,191),(220,216,211),(207,197,171),(229,228,221)])
 base=r.choice([(192,184,172),(141,151,134),(117,120,119),(201,198,189),(96,132,92)])
 im=Image.new('RGB',(size,size),c if board else base);d=ImageDraw.Draw(im)
 theta=r.choice([0,0,90,90]) + u(r,-4,4)
 x0=u(r,-pitch*2,pitch*1.5);y0=u(r,-pitch*2,pitch*2)
 # 5 columns per terminal bank. Hole profiles have chamfer, side shadow, metallic highlight.
 ys=[];xs=[]
 if board:
  y=y0
  gap=r.randint(3,11)
  while y<size+pitch:
   ys.append(y);y+=pitch
  x=x0
  while x<size+pitch:
   xs.append(x);x+=pitch
  groove=int(u(r,3,13))%max(1,len(ys))
  railidx=[i for i in [groove-7,groove-6,groove+6,groove+7] if 0<=i<len(ys)]
  if groove<len(ys):
   gy=ys[groove]
   rect(d,(0,gy-pitch*.5,size,gy+pitch*.49),shade(c,.82))
   rect(d,(0,gy-pitch*.46,size,gy-pitch*.29),shade(c,.69));rect(d,(0,gy+pitch*.30,size,gy+pitch*.47),shade(c,1.12))
  for iy,y in enumerate(ys):
   if iy==groove:continue
   if iy in railidx:
    col=(157,50,44) if iy%2 else (45,103,160)
    line(d,[(0,y+pitch*.47),(size,y+pitch*.47)],col,max(1,pitch*.065))
   for ix,x in enumerate(xs):
    if iy in railidx and ix%6==5:continue
    rad=pitch*u(r,.115,.185);dark=shade(c,u(r,.26,.48))
    rect(d,(x-rad-1,y-rad-1,x+rad+1,y+rad+1),shade(c,.86))
    rect(d,(x-rad,y-rad,x+rad,y+rad),dark)
    line(d,[(x-rad,y+rad),(x+rad,y+rad)],shade(c,1.16),max(1,pitch*.04))
    if r.random()<.22:line(d,[(x-rad*.5,y-rad*.55),(x+rad*.6,y-rad*.55)],shade(c,1.2),1)
   if iy%5==0 and r.random()<.5:d.text((max(1,x0),y-pitch*.45),str(r.randrange(1,61)),fill=shade(c,.48))
 else:
  xs=list(np.arange(0,size+pitch,pitch));ys=xs[:]
 # random wires curve / horizontal / vertical, some outside view
 for _ in range(r.randint(1,15) if board else r.randint(0,3)):
  x=r.choice(xs);y=r.choice(ys);length=pitch*u(r,1.8,11);a=r.choice([0,90,180,270])+u(r,-12,12)
  ex=x+math.cos(math.radians(a))*length;ey=y+math.sin(math.radians(a))*length
  if r.random()<.48:pts=[(x,y),(x+(ex-x)*.18+u(r,-1,1)*pitch,y+(ey-y)*.2+u(r,-1,1)*pitch),(ex-(ex-x)*.18,ey-(ey-y)*.18),(ex,ey)]
  else:pts=[(x,y),(ex,ey)]
  wire(d,r,pts,pitch)
 im=im.convert('RGBA');d=ImageDraw.Draw(im)
 labels=[];lib=library()
 n=r.randint(3,17) if pitch<20 else r.randint(2,10)
 if r.random()<.06:n=0
 for _ in range(n*4):
  if len(labels)>=n:break
  name=r.choices(CLASSES,WEIGHTS)[0];sp,wp,hp,lead=r.choice(lib[name])
  if photographic_sprites and name in photographic_sprites and r.random()<.25:
   sp,wp,hp,lead=r.choice(photographic_sprites[name])
  scl=u(r,.75,1.22);w,h=max(6,wp*pitch*scl),max(6,hp*pitch*scl)
  if max(w,h)>size*.70:continue
  angle=r.choice([0,0,0,90,90,180,270])+u(r,-12,12) if r.random()<.82 else u(r,0,360)
  if name=='IC' and board:angle=r.choice([0,180,90,270])+u(r,-6,6)
  sp=sp.resize((round(w),round(h)),Image.Resampling.LANCZOS).rotate(angle,resample=Image.Resampling.BICUBIC,expand=True)
  cx=r.choice(xs)+u(r,-.3,.3)*pitch;cy=r.choice(ys)+u(r,-.3,.3)*pitch
  x=int(cx-sp.width/2);y=int(cy-sp.height/2)
  x2=x+sp.width;y2=y+sp.height
  if x<2 or y<2 or x2>size-2 or y2>size-2:continue
  if any(max(0,min(x2,b[3])-max(x,b[1]))*max(0,min(y2,b[4])-max(y,b[2]))>0.12*min((x2-x)*(y2-y),(b[3]-b[1])*(b[4]-b[2])) for b in labels):continue
  shadow=Image.new('RGBA',sp.size,(24,22,19,0));shadow.putalpha(sp.getchannel('A').point(lambda z:int(z*.25)))
  im.alpha_composite(shadow,(x+max(1,int(pitch*.13)),y+max(1,int(pitch*.20))))
  body_leads(d,r,cx,cy,w,h,angle,lead,pitch)
  im.alpha_composite(sp,(x,y))
  labels.append([CLASSES.index(name),x,y,x2,y2])
 # occasional thin wire crosses a part, as on a populated board
 if r.random()<.35 and labels:
  b=r.choice(labels);cx=(b[1]+b[3])/2;cy=(b[2]+b[4])/2
  wire(d,r,[(cx-pitch*3,cy-pitch*2),(cx+pitch*2,cy+pitch*1.5),(cx+pitch*4,cy+pitch*3)],pitch)
 # Camera orientation, mild perspective jitter through affine changes avoided for bbox exactness.
 # Global rotations by 90 degrees yield exact label transform.
 k=r.choice([0,0,0,1,2,3]);im=im.convert('RGB')
 if k:
  im=im.rotate(90*k)
  labs=[]
  for cl,x,y,x2,y2 in labels:
   for _ in range(k):x,y,x2,y2=y,size-x2,y2,size-x
   labs.append([cl,x,y,x2,y2])
  labels=labs
 arr=np.array(im).astype(np.float32)
 xx=np.linspace(-1,1,size)[None,:];yy=np.linspace(-1,1,size)[:,None]
 illum=u(r,.68,1.20)+u(r,-.15,.15)*xx+u(r,-.15,.15)*yy
 arr=arr*illum[:,:,None]*np.array([u(r,.89,1.1),u(r,.92,1.08),u(r,.88,1.12)])[None,None,:]
 arr+=rng.normal(0,u(r,.8,5.0),arr.shape)
 arr=np.clip(arr,0,255).astype(np.uint8);im=Image.fromarray(arr)
 if r.random()<.33:im=im.filter(ImageFilter.GaussianBlur(u(r,.25,1.3)))
 return im,labels
