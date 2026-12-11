"""Export manually inspected Wikimedia crops, with precise provenance."""
import json,sys,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
src=Path(sys.argv[1]);dest=Path(__file__).resolve().parents[1]/'research/V13_photo_library';dest.mkdir(exist_ok=True)
# Normalized manually reviewed body boxes; photos of diagrams and unsuitable
# products were excluded. Same author/related series stay in one split.
items={
3:('7-segment display','display',[(.29,.09,.53,.83),(.53,.09,.79,.83)]),
10:('LED','clear-led',[(.35,.37,.64,.79)]),
22:('Diode','metal-diode',[(.30,.16,.59,.44),(.47,.36,.77,.66),(.09,.49,.41,.78),(.12,.76,.44,.99)]),
23:('Diode','1n5349',[(.44,.44,.58,.56)]),
25:('Diode','1n829',[(.27,.02,.79,.75)]),
26:('Diode','ammo-zener',[]),
29:('Diode','metal-zener',[(.23,.08,.75,.84)]),
33:('Diode','zener-glass',[(.36,.34,.63,.64)]),
34:('Diode','zener-glass-2',[(.37,.28,.63,.47),(.40,.49,.66,.73)]),
41:('Diode','kc547',[(.06,.13,.48,.52),(.50,.13,.92,.52)]),
42:('Diode','kc547',[(.10,.23,.58,.79)]),
43:('Diode','kc547',[(.18,.11,.80,.49)]),
51:('Film capacitor','small-film',[(.26,.22,.57,.76)]),
55:('Film capacitor','blue-box-array',[(.08,.32,.18,.52),(.22,.31,.31,.48),(.34,.29,.43,.47),(.47,.27,.56,.46),(.61,.25,.71,.44),(.76,.23,.85,.42)]),
56:('Film capacitor','red-film',[(.06,.17,.94,.87)]),
59:('Film capacitor','small-box',[(.10,.20,.43,.79),(.52,.13,.93,.85)]),
61:('Film capacitor','variety-capacitors',[(.04,.15,.22,.40),(.24,.12,.40,.40),(.57,.13,.72,.45),(.76,.03,.99,.68),(.03,.52,.20,.87),(.62,.65,.82,.96)]),
63:('Film capacitor','knb1560',[(.12,.16,.92,.88)]),
65:('Film capacitor','epcos',[(.15,.18,.83,.84)]),
66:('Film capacitor','epcos',[(.13,.15,.88,.82)]),
68:('Film capacitor','yellow-film-mounted',[(.06,.29,.47,.56)]),
73:('Electrolytic capacitor','small-electro',[(.31,.39,.66,.67)]),
74:('Electrolytic capacitor','small-electro',[(.19,.38,.55,.67)]),
75:('Electrolytic capacitor','small-electro',[(.31,.35,.72,.74)]),
78:('Electrolytic capacitor','rating-can',[(.16,.16,.46,.33),(.49,.14,.89,.35),(.09,.39,.46,.60),(.53,.39,.93,.60),(.07,.65,.48,.90),(.50,.65,.95,.93)]),
79:('Electrolytic capacitor','47uf',[(.15,.13,.49,.58)]),
88:('Electrolytic capacitor','sal',[(.07,.04,.31,.36),(.40,.03,.65,.35),(.72,.06,.94,.36),(.18,.56,.45,.96),(.54,.55,.80,.95)]),
92:('Electrolytic capacitor','oscon',[(.27,.04,.71,.42),(.43,.36,.91,.79)])
}
# Hold out complete source groups; related angles/crops never split.
held={'metal-diode','small-box','rating-can','clear-led','zener-glass-2','oscon'}
rows=[]
for r in json.load(open(src/'manifest.json')):
    idx=int(r['file'][:3])
    if idx not in items:continue
    c,g,boxes=items[idx];im=Image.open(src/r['file']).convert('RGB');w,h=im.size
    for b in boxes:
        box=tuple(round(v*(w if i%2==0 else h)) for i,v in enumerate(b));crop=im.crop(box)
        if min(crop.size)<12:continue
        fn=f'{idx:03d}_{len(rows):03d}.jpg';crop.save(dest/fn,quality=94)
        rows.append(dict(**r,crop=fn,class_name=c,group=g,split='test' if g in held else 'train',crop_box=box))
json.dump(rows,open(dest/'manifest.json','w'),indent=2)
# Audit sheet for human inspection of actual crops.
sheet=Image.new('RGB',(1000,((len(rows)+7)//8)*118),'#eee');d=ImageDraw.Draw(sheet)
for i,r in enumerate(rows):
    im=Image.open(dest/r['crop']);im.thumbnail((118,90));x=i%8*125;y=i//8*118;sheet.paste(im,(x+(125-im.width)//2,y));d.text((x+2,y+91),r['crop'][:7]+' '+r['class_name'][:13],fill='black')
sheet.save('/tmp/v13data/curated.jpg',quality=87)
print('Crops',len(rows),'sources',len(set(r['file'] for r in rows)))
