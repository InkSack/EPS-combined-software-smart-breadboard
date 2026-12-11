"""Manual visual adjudication of new public photo crops, not their noisy source categories."""
import json, shutil
from pathlib import Path
from PIL import Image,ImageDraw
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]; base=ROOT.parent; out=ROOT/'research/V14_photo_library';out.mkdir(exist_ok=True)
rows=[]
def add(im,record,c,group,split='train',box=None):
    filename=f'{len(rows):04}.jpg'
    if box:
        w,h=im.size;b=tuple(round(v*(w if i%2==0 else h)) for i,v in enumerate(box));im=im.crop(b)
    im.thumbnail((400,400));im.convert('RGB').save(out/filename,quality=93)
    rows.append(dict(record,filename=filename,class_name=c,source_group=group,split=split,normalized_manual_crop=box))
# Images reviewed individually in contact sheets. Select only clearly visible physical packages.
src=json.load(open(base/'v14_source/manifest.json'))
# Original ID, class, normalized box (None = entire single component photo), group, split.
C=[
(0,'Diode',(.21,.08,.80,.28),'1n4007-group','train'),(0,'Diode',(.25,.39,.78,.57),'1n4007-group','train'),(0,'Diode',(.22,.69,.79,.89),'1n4007-group','train'),
(2,'Diode',(.13,.10,.87,.93),'1n4007-macro','test'),
(8,'Diode',(.36,.06,.49,.92),'diodes-collection','train'),(8,'Diode',(.49,.05,.63,.95),'diodes-collection','train'),
(14,'Diode',None,'zener-screw','train'),(17,'Diode',None,'zener-soviet','train'),(18,'Diode',None,'zener-soviet','train'),(19,'Diode',(.17,.12,.82,.89),'zener-glass','test'),
(24,'DIP integrated circuit',(.05,.08,.35,.56),'74hc595','train'),(25,'DIP integrated circuit',None,'74hc595','train'),
(26,'DIP integrated circuit',None,'chiprail-board','train'),(29,'DIP integrated circuit',(.01,.03,.48,.48),'hfo-ceramic','train'),(29,'DIP integrated circuit',(.27,.50,.78,.96),'hfo-ceramic','train'),
(32,'DIP integrated circuit',None,'silicore-board','train'),(33,'DIP integrated circuit',None,'y3014','train'),(34,'DIP integrated circuit',None,'ym3016','train'),(36,'DIP integrated circuit',None,'lm555','test'),
(39,'Transistor / TO-92',(.22,.53,.84,.95),'transistor-selection','train'),(40,'Transistor / TO-92',None,'bc258','test'),(41,'Transistor / TO-92',(.13,.08,.50,.81),'2t3604','train'),(41,'Transistor / TO-92',(.48,.08,.93,.81),'2t3604','train'),(42,'Transistor / TO-92',(.60,.04,.97,.99),'to92-size','train'),
(43,'Transistor / TO-92',(.08,.06,.47,.96),'to92-length','train'),(43,'Transistor / TO-92',(.51,.06,.91,.96),'to92-length','train'),
(44,'Transistor / TO-92',(.02,.06,.33,.98),'to92-footprint','train'),(44,'Transistor / TO-92',(.34,.03,.67,.98),'to92-footprint','train'),(44,'Transistor / TO-92',(.67,.03,.97,.99),'to92-footprint','train'),
(47,'TO-220 semiconductor',None,'7809-onsemi','train'),(48,'TO-220 semiconductor',None,'7809-onsemi','train'),(49,'TO-220 semiconductor',(.12,.03,.86,.91),'7805-mounted','test'),(50,'TO-220 semiconductor',None,'ka317-board','train'),(51,'TO-220 semiconductor',None,'kia78-board','train'),(52,'TO-220 semiconductor',None,'lm317-onsemi','train'),(53,'TO-220 semiconductor',None,'lm317-onsemi','train'),(54,'TO-220 semiconductor',(.00,.00,.45,.59),'to220-projections','train'),(54,'TO-220 semiconductor',(.48,.01,.99,.52),'to220-projections','train'),(55,'TO-220 semiconductor',None,'ts7805','train'),(56,'TO-220 semiconductor',None,'lm2940-mounted','train'),
(58,'Push button',(.27,.22,.77,.87),'button-board','test'),(59,'Push button',None,'single-tactile','train'),(66,'Push button',(.03,.03,.31,.72),'three-switches','train'),(66,'Push button',(.34,.03,.66,.72),'three-switches','train'),(66,'Push button',(.69,.03,.96,.72),'three-switches','train')]
for i,c,b,g,s in C:
 r=src[i];add(Image.open(base/'v14_source'/r['file']),r,c,'Commons:'+g,s,b)
# MMEWaste source class is NOT the visual family. Manual hand-reviewed indices
# correspond to source-class filtered order; all are train-only because exact
# physical specimen identity across capture sessions is unavailable.
r=json.load(open(base/'v14_mme/manifest.json'))
choices={
0:{'Fuse':[2,4,5],'LED':[11,12,13,14,15,16,17,19,20,22,23,24,26,27,31,40,42,43,46,51,53],'Diode':[28,36],'TO-220 semiconductor':[18,21,25,29,32,35,38,39,44,50,52,54]},
1:{'Resistor':[2,3,5,6,11,12,15],'Film capacitor':[7,19,21,24,25,26,27,29,30,31,33,38,43,47,51,52,53,54,57,58,61,66,67,68,70],'Ceramic capacitor':[37,41,44,50,62],'Electrolytic capacitor':[35,56,64,71],'Potentiometer':[14,17,18]},
2:{'Film capacitor':[3,7,10,13,18,21],'Ceramic capacitor':[1,6,9,14,19,22],'TO-220 semiconductor':[24,26,28,29,30,31,33,36,38,42,43,45,46,48,49,51,56,57,58,59,61],'Crystal / resonator':[34,39,40,41,44,47,50,60,62,63,64]},
4:{'Inductor':[0,1,3,4,5,7,8,9,10,11,12,13,14,15,18,21,22,23,24,26,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,50,52,53,54,55,56,57,58]},
5:{'DIP integrated circuit':[3,4,5,6,8,10,12,14,16,18,21,23,24,27,30]},
6:{'Push button':[0,13,16,30,38]},
7:{'Potentiometer':[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21]}
}
for k,by in choices.items():
 rr=[x for x in r if x['source_class']==k]
 for c,indices in by.items():
  for j in indices:
   rec=rr[j];add(Image.open(base/'v14_mme'/rec['file']),rec,c,rec['group'])
(out/'manifest.json').write_text(json.dumps(rows,indent=2))
print('Crops',len(rows),'classes',Counter(x['class_name'] for x in rows),'train/test',Counter(x['split'] for x in rows))
# Contact sheet with real sources and explicit user-readable captions.
for start in range(0,len(rows),72):
 group=rows[start:start+72];sheet=Image.new('RGB',(1350,((len(group)+8)//9)*122),'#f5f6f8');d=ImageDraw.Draw(sheet)
 for j,r in enumerate(group):
  im=Image.open(out/r['filename']);im.thumbnail((144,96));x=j%9*150;y=j//9*122;sheet.paste(im,(x+(150-im.width)//2,y));d.text((x+3,y+98),r['filename']+' '+r['class_name'][:20],fill='#142840')
 sheet.save(ROOT/'research'/f'V14_atlas_{start//72+1:02}.jpg',quality=90)
