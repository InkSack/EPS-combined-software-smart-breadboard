"""Reproducible independent real-crop / synthetic / board-negative training."""
import sys,json,csv,random,collections,io,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from PIL import Image,ImageDraw,ImageEnhance,ImageFilter
import numpy as np
import cv2
from sklearn.ensemble import ExtraTreesClassifier
from component_model_v162 import descriptor,encode_forest,predict_forest,BACKGROUND
from training.render_packages import package,body_leads
from board_registration import register,Profile
from board_scene_v162 import body_candidates,warp_board
R=random.Random(16202);N=np.random.default_rng(16202);rows=[]
def add(im,c,g,source,split='train'):
    if min(im.size)<5:return
    rows.append((im.convert('RGB'),c,g,source,'train' if split=='train' else 'test'))
# All previous explicitly reserved groups remain test-only.
p=ROOT/'research/v11_photos'
for r in json.load(open(p/'manifest.json')):
 im=Image.open(p/r['file'])
 for c,b in r['annotations']:
  if c in ('Other','Other / negative','Background','Breadboard'):c=BACKGROUND
  add(im.crop(b) if b else im,c,r['file'],'mounted photo' if r['category']=='board' else 'isolated photo',r['split'])
p=ROOT/'research/V12_photo_library'
for file in ('source_manifest.csv','specialist_source_manifest.csv'):
 d=collections.defaultdict(list)
 for q in csv.DictReader(open(p/file)):d[(q['class'],q['split'])].append(q)
 for (cl,sp),rr in d.items():
  for q in R.sample(rr,min(220 if sp=='train' else 100,len(rr))):add(Image.open(p/q['filename']),cl,q['source_group'],'existing real crop',sp)
for name in ('V13_photo_library','V13_targeted_library','V14_photo_library','v16_2/new_photo_crops'):
 p=ROOT/'research'/name
 for r in json.load(open(p/'manifest.json')):
  add(Image.open(p/(r.get('crop') or r['filename'])),r['class_name'],r.get('source_group') or r['group'],'new curated real crop' if name.startswith('v16_2') else 'existing real crop',r['split'])
# Source board negatives. These images contain no mounted components.
# board_16 is held out as a completely independent white-board negative scene.
empty={'board_04.jpg':30,'board_05.jpg':63,'board_08.jpg':63,'board_10.jpg':30,'board_12.jpg':17,'board_14.jpg':30,'board_16.jpg':17}
p=ROOT/'research/v11_photos'
for name,n in empty.items():
 im=Image.open(p/name);a='test' if name=='board_16.jpg' else 'train';r=register(im,Profile(n))
 if not r.valid:
  # Random crops from the component-free board are still valid negatives, but
  # not used as evidence of exact lattice accuracy.
  for i in range(65):
   w=R.randint(12,max(13,im.width//10));h=R.randint(12,max(13,im.height//10));x=R.randint(0,im.width-w);y=R.randint(0,im.height-h)
   add(im.crop((x,y,x+w,y+h)),BACKGROUND,name,'empty-board random',a)
  continue
 cs,plane,T=body_candidates(im,r)
 for q in cs:add(Image.fromarray(q.crop),BACKGROUND,name,'empty-board mined proposal',a)
 plane=Image.fromarray(plane)
 for i in range(100):
  w=R.randint(14,100);h=R.randint(14,94);x=R.randint(40,max(40,plane.width-w-40));y=R.randint(40,max(40,plane.height-h-40))
  add(plane.crop((x,y,x+w,y+h)),BACKGROUND,name,'empty-board sampled',a)
 print(name,'valid',r.valid,len(cs),'hard negatives',flush=True)
# Procedural mounted crops and unusually hard negatives: pinhole periodicity,
# rail lines, labels, loose wires, specular holes and shadows. Distinct groups.
mapping={'DIP integrated circuit':'IC','Pin header':'Header','TO-220 semiconductor':'TO-220 package','Transistor / TO-92':'Transistor','Push button':'Switch','Crystal / resonator':'Crystal'}
labels=sorted({r[1] for r in rows if r[1]!=BACKGROUND})
# exclude unsupported isolated negative spellings or broad old component families.
valid=set(['Resistor','Diode','LED','Ceramic capacitor','Electrolytic capacitor','Film capacitor','Inductor','Transistor / TO-92','TO-220 semiconductor','DIP integrated circuit','Pin header','Push button','Potentiometer','Buzzer','Fuse','Crystal / resonator','DIP switch','Rocker switch','IC socket','Bridge rectifier','Resistor network','7-segment display','Photoresistor','Thermistor'])
labels=[c for c in labels if c in valid]
rows=[r for r in rows if r[1] in valid or r[1]==BACKGROUND]
def boardpatch():
 s=R.randint(13,30);w=R.randint(5,8)*s;h=R.randint(5,8)*s
 bg=R.choice([(212,211,205),(228,222,199),(175,173,154),(52,61,108),(218,215,225),(162,169,161),(247,245,239)])
 im=Image.new('RGB',(w,h),bg);d=ImageDraw.Draw(im)
 for x in range(R.randint(0,s-1),w,s):
  for y in range(R.randint(0,s-1),h,s):
   rr=s*R.uniform(.13,.19);d.rectangle((x-rr,y-rr,x+rr,y+rr),fill=tuple(max(8,int(v*.35)) for v in bg))
 if R.random()<.45:
  y=R.randint(0,h-1);d.line((0,y,w,y+R.randint(-5,5)),fill=R.choice(['#9b4949','#3f7192','#403728']),width=max(1,s//8))
 if R.random()<.4:
  d.text((R.randint(0,w-15),R.randint(0,h-14)),R.choice(['10','15','30','A','J','+']),fill=(45,44,41))
 return im,s
def augment(im):
 # Size degradation includes compressed phone and camera bodies 7-34 pixels.
 if R.random()<.8:
  k=min(1,R.uniform(7,34)/min(im.size));im=im.resize(tuple(max(5,round(z*k)) for z in im.size),Image.Resampling.BILINEAR)
 if R.random()<.7:im=im.rotate(R.choice([0,90,180,270]),Image.Resampling.BILINEAR,expand=True)
 if R.random()<.6:im=im.filter(ImageFilter.GaussianBlur(R.uniform(.1,.65)))
 a=np.asarray(im,np.float32)*np.array([R.uniform(.85,1.18),R.uniform(.88,1.13),R.uniform(.78,1.12)])[None,None,:]*R.uniform(.65,1.16)
 a+=N.normal(0,R.uniform(.3,3.0),a.shape)
 return Image.fromarray(np.clip(a,0,255).astype('uint8'))
for c in labels:
 # Some packages lack explicit renderer; use only real crops rather than
 # generating a wrong lookalike under a real class name.
 if c not in ('Resistor','Diode','LED','Ceramic capacitor','Electrolytic capacitor','Film capacitor','Inductor','Transistor / TO-92','TO-220 semiconductor','DIP integrated circuit','Pin header','Push button','Potentiometer','Buzzer','Fuse','Crystal / resonator','Photoresistor','Thermistor','Resistor network'):continue
 for i in range(85):
  im,s=boardpatch();spr,w,h,lead=package(R,mapping.get(c,c));w=max(7,round(w*s*R.uniform(.64,1.23)));h=max(7,round(h*s*R.uniform(.64,1.23)))
  spr=spr.resize((w,h),Image.Resampling.LANCZOS);angle=R.uniform(0,360);spr=spr.rotate(angle,Image.Resampling.BICUBIC,expand=True)
  x,y=im.width//2,im.height//2
  # Cast shadows of parts, shifted away from covered holes.
  alpha=spr.getchannel('A').filter(ImageFilter.GaussianBlur(R.uniform(.3,2.4)))
  sh=Image.new('RGB',spr.size,(42,36,26));alpha=alpha.point(lambda a:int(a*.55))
  im.paste(sh,(x-spr.width//2+round(.40*s),y-spr.height//2+round(.30*s)),alpha)
  body_leads(ImageDraw.Draw(im),R,x,y,w,h,angle,lead,s);im.paste(spr,(x-spr.width//2,y-spr.height//2),spr)
  box=(max(0,x-spr.width//2-R.randint(0,s//3)),max(0,y-spr.height//2-R.randint(0,s//3)),min(im.width,x+spr.width//2+R.randint(0,s//3)+1),min(im.height,y+spr.height//2+R.randint(0,s//3)+1))
  add(augment(im.crop(box)),c,f'synth-{c}-{i}','simulated mounted','train' if i<75 else 'test')
for i in range(1000):
 im,s=boardpatch();d=ImageDraw.Draw(im)
 if i%3==0:
  xy=(R.randint(0,im.width//2),R.randint(0,im.height//2));d.line((xy,(xy[0]+s*3,xy[1]+s*2)),fill=R.choice(['#666','#342913','#ccccbd']),width=max(1,s//8))
 if i%4==0:
  a=Image.new('L',im.size,0);e=ImageDraw.Draw(a);x=R.randint(0,im.width//2);y=R.randint(0,im.height//2);e.ellipse((x,y,x+s*2,y+s*3),fill=R.randint(60,160));im.paste(Image.new('RGB',im.size,(49,31,18)),(0,0),a.filter(ImageFilter.GaussianBlur(s*.15)))
 w=R.randint(max(6,s//2),s*4);h=R.randint(max(6,s//2),s*4);x=R.randint(0,im.width-w);y=R.randint(0,im.height-h)
 add(augment(im.crop((x,y,x+w,y+h))),BACKGROUND,f'negative-{i}','simulated structure','train' if i<900 else 'test')
# Training augmented views only. Keep all derivative views in source group.
orig=list(rows)
for im,c,g,s,t in orig:
 if t!='train' or 'simulated' in s:continue
 add(augment(im),c,g,'augmented '+s,t)
 if c!=BACKGROUND:add(augment(im),c,g,'augmented '+s,t)
print('extract',len(rows),'views',flush=True)
X=np.stack([descriptor(im) for im,*_ in rows]);Y=np.array([c for _,c,*_ in rows]);G=np.array([g for _,_,g,*_ in rows]);S=np.array([s for _,_,_,s,_ in rows]);T=np.array([t=='train' for _,_,_,_,t in rows])
# prevent multiple sampled views of one group swamping rare classes
counts=collections.Counter(zip(Y[T],G[T]));cn=collections.Counter(Y[T])
w=np.array([np.clip(140/cn[c],.20,3)*min(1,8/counts[c,g]) for c,g in zip(Y[T],G[T])])
bodyY=np.where(Y==BACKGROUND,'background','body')
m1=ExtraTreesClassifier(n_estimators=140,max_depth=19,min_samples_leaf=2,max_features=.65,random_state=162,n_jobs=4,class_weight='balanced').fit(X[T],bodyY[T],sample_weight=w)
m=T&(Y!=BACKGROUND)
m2=ExtraTreesClassifier(n_estimators=180,max_depth=21,min_samples_leaf=2,max_features=.72,random_state=163,n_jobs=4,class_weight='balanced').fit(X[m],Y[m])
out={};encode_forest(m1,'body_',out);encode_forest(m2,'label_',out)
np.savez_compressed(ROOT/'models/component_context_v162.npz',**out)
b=predict_forest(X[~T],out,'body_')[:,list(out['body_classes']).index('body')]
p=predict_forest(X[~T],out,'label_');labs=out['label_classes'];pred=labs[p.argmax(1)];truth=Y[~T];real=~np.char.startswith(S[~T],'simulated')
body=truth!=BACKGROUND
top=np.sort(p,axis=1);accept=(b>=.67)&(top[:,-1]>=.55)&((top[:,-1]-top[:,-2])>=.12)
def quant(mask):
 z=mask&body;neg=mask&~body
 return dict(n=int(mask.sum()),positive=int(z.sum()),negative=int(neg.sum()),body_recall=float((b[z]>=.67).mean()) if z.any() else None,background_reject=float((b[neg]<.67).mean()) if neg.any() else None,top1=int((pred[z]==truth[z]).sum()),accepted=int((z&accept).sum()),accepted_correct=int((z&accept&(pred==truth)).sum()))
report=dict(training_views=int(T.sum()),training_base=int(sum(t=='train' for *_,t in orig)),new_curated_real_crops=sum(s=='new curated real crop' for _,_,_,s,_ in orig),test_views=int((~T).sum()),train_groups=len(set(G[T])),classes=labs.tolist(),real=quant(real),synthetic=quant(~real),per_class={c:quant((truth==c)&real) for c in labs})
(ROOT/'research/v16_2/component_training.json').write_text(json.dumps(report,indent=2))
with (ROOT/'research/v16_2/component_training_manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['class','group','source','split']);w.writerows((c,g,s,t) for _,c,g,s,t in rows)
np.savez_compressed(ROOT/'research/v16_2/component_training_features.npz',X=X,Y=Y,G=G,S=S,T=T)
print(json.dumps(report,indent=2),flush=True)
