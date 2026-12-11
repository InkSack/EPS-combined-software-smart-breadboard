"""Additional manually audited new real photo regions for LED/diode/fuse/capacitor specialists."""
import sys,json,re,hashlib,csv,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
from neural import tensor,features
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1];D=Path(sys.argv[1])
rows=[];orig=[]
def add(im,c,g,s,b):
    if min(im.size)>=6:rows.append((im.convert('RGB'),c,g,s,b))
def split(g):return int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%5==0
# Manual package subtype review of actual annotated capacitor photos; ambiguous tantalum beads excluded.
manual={'Film capacitor':[0,2,4,7,9,13,15,17,18,22,23,27,29,30,31,33,35,46,53,57,68,73,77,82,87,91,95],
        'Electrolytic capacitor':[6,14,20,54,70,74,83,88],
        'Ceramic capacitor':[41,44,55,59,64,65]}
caps=json.load(open(D/'cap_crops.json'))
for c,ids in manual.items():
    for i in ids:
        fn,b=caps[i];p=D/'mme'/fn;n=int(re.findall(r'\d+',p.stem)[-1])
        g='MME:'+p.stem.split(str(n))[0]+str(n//40)
        if not split(g):add(Image.open(p).crop(b),c,g,'MMEWaste reviewed capacitor package',b);orig.append(fn)
# Thumb coordinates manually reviewed against selected source photos.
# (source id, class, thumbnail dimensions, crop rects) 
specs=[
(1,'Diode',(233,175),[(81,70,99,102),(105,69,122,103),(133,69,152,103)]),
(3,'Diode',(190,175),[(124,55,146,92),(97,75,121,106),(76,92,105,128),(53,113,83,142),(150,37,168,74)]),
(5,'Diode',(240,98),[(109,24,125,35),(107,37,125,48),(107,49,125,61)]),
(11,'Fuse',(240,160),[(18,42,230,96)]),
(24,'Fuse',(202,175),[(87,58,115,150),(114,24,143,154),(147,6,185,148)]),
(25,'Fuse',(233,175),[(29,43,61,83),(69,38,102,82),(104,21,148,81),(149,29,190,82)]),
(29,'Fuse',(240,138),[(2,1,43,47),(83,30,151,61),(108,73,170,120),(202,0,237,119)]),
(34,'Fuse',(132,175),[(28,31,56,134),(56,32,85,134)]),
(37,'Fuse',(240,163),[(13,51,57,112),(28,34,77,100),(52,24,92,77),(81,21,100,73),(100,18,118,73),(124,13,142,76),(144,16,165,80),(165,28,184,88),(178,36,204,104),(195,61,225,113)]),
(22,'Fuse',(175,175),[(37,43,144,145)]),
(60,'LED',(233,175),[(63,22,83,43),(116,27,139,48),(177,35,219,75),(42,103,68,130),(96,121,120,146),(160,150,181,174)]),
]
# Avoid over-counting near-duplicate LED display photos: same arrangement group.
manifest=json.load(open(D/'commons/manifest.json'));attr=[]
for n,c,sz,boxes in specs:
    r=manifest[n];im=Image.open(D/'commons'/r['file']).convert('RGB');new=[]
    for b in boxes:
        bb=[round(v*im.size[j%2]/sz[j%2]) for j,v in enumerate(b)]
        add(im.crop(bb),c,'Commons LED display arrangement' if c=='LED' else r['title'],'Commons manually reviewed',bb);new.append(bb);orig.append(r['url'])
    attr.append({**r,'crop_boxes':new})
# Keep separate sample sheet and attributions. All are training images, not a claimed new test.
(ROOT/'research/V12_targeted_sources.json').write_text(json.dumps(attr,indent=2))
with open(ROOT/'research/V12_targeted_manifest.csv','w') as o:
    wr=csv.writer(o);wr.writerow(['class','source_group','source','crop','split']);wr.writerows((c,g,s,b,'train') for _,c,g,s,b in rows)
sheet=Image.new('RGB',(900,((len(rows)+8)//9)*104),'#eeeeee');d=ImageDraw.Draw(sheet)
for i,(im,c,g,s,b) in enumerate(rows):
    im=im.copy();im.thumbnail((96,76));x=i%9*100;y=i//9*104;sheet.paste(im,(x,y));d.text((x,y+78),c[:17],fill='black')
sheet.save(ROOT/'research/V12_atlas_targeted_samples.jpg',quality=88)
if '--export-real' in sys.argv:
    target=ROOT/'research/V12_photo_library';target.mkdir(exist_ok=True)
    with (target/'specialist_source_manifest.csv').open('w',newline='') as out:
        wr=csv.writer(out);wr.writerow(['filename','class','split','source','source_group','original_source','crop_in_source'])
        for i,((im,c,g,s,b),o) in enumerate(zip(rows,orig)):
            name=f'target_{i:03d}.jpg';im=im.copy();im.thumbnail((360,360));im.save(target/name,quality=92)
            wr.writerow([name,c,'train',s,g,o,b])
    print('Exported',len(rows),'specialist crops');sys.exit()
from tools.native_ort_check import Session
enc=Session(ROOT/'models/dinov2_small_quantized.onnx')
z=np.concatenate([features(enc.run(tensor([r[0] for r in rows[i:i+8]]))) for i in range(0,len(rows),8)])
f={k:v for k,v in np.load(ROOT/'models/ensemble_v12.npz').items()};old=np.load(ROOT/'models/ensemble_v11.npz')
base_n=json.loads((ROOT/'research/V12_training.json').read_text())['train_views'];f['new_refs']=f['new_refs'][:base_n];f['new_indices']=f['new_indices'][:base_n]
cls=f['classes'];X=np.concatenate((f['new_refs'].astype(np.float32),old['refs'],z));Y=np.concatenate((cls[f['new_indices']],cls[old['indices']],np.array([r[1] for r in rows])))
weights=np.ones(len(X));weights[-len(rows):]=2.5
# Refit the two specialist classifiers only: preserve the global classifier.
for k in range(2):
    ids=f['special_ids'+str(k)];m=np.isin(Y,cls[ids]);counts=collections.Counter(Y[m]);w=np.array([max(.25,min(4,180/counts[c])) for c in Y[m]])*weights[m]
    lr=LogisticRegression(C=6,max_iter=350).fit(X[m],Y[m],sample_weight=w)
    assert np.array_equal(lr.classes_,cls[ids])
    f['special_w'+str(k)]=lr.coef_.astype(np.float32);f['special_b'+str(k)]=lr.intercept_.astype(np.float32)
f['new_refs']=np.concatenate((f['new_refs'],z.astype(np.float16)));f['new_indices']=np.concatenate((f['new_indices'],np.array([list(cls).index(r[1]) for r in rows])))
np.savez_compressed(ROOT/'models/ensemble_v12.npz',**f)
report={'training_crops':len(rows),'by_class':dict(collections.Counter(r[1] for r in rows)),'by_source':dict(collections.Counter(r[3] for r in rows)),'note':'Training only; grouped MME test rows excluded; Commons LED photos share an arrangement. Additional examples, not independent validation. Global head unchanged; lookalike specialists refitted.'}
(ROOT/'research/V12_targeted_training.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
