"""Constructed integration test with a synthetic grid and three archived photographic cutouts.
Not a real camera benchmark, and not an independent specimen test."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from neural import NeuralModel
from detector import scan
ROOT=Path(__file__).resolve().parents[1]
if '--native' in sys.argv:
    from tools.native_ort_check import Session
    kw={'session_factory':Session}
else:kw={}
model=NeuralModel(**kw)
base=Image.open(ROOT/'demo/synthetic_empty_board.png').convert('RGB')
after=base.copy()
parts=[('01_1-4_Resistor.png','Resistor',(190,100),(75,50)),
       ('03_1-2_LED.png','LED',(415,140),(44,66)),
       ('02_2-3_Capacitor.png','Capacitor (any subtype)',(530,310),(59,95))]
for fname,label,xy,size in parts:
    im=Image.open(ROOT/'reference/sprites'/fname).convert('RGBA').resize(size,Image.Resampling.BICUBIC)
    after.paste(im,xy,im)
found,info=scan(base,after,model,None)
blank,_=scan(base,base,model,None)
report={'note':'Constructed synthetic grid with archived photo cutouts; not measured real-world accuracy.','known_placements':[{'file':f,'expected':label,'box':[*xy,xy[0]+size[0],xy[1]+size[1]]} for f,label,xy,size in parts],
        'detections':[{'box':d.box,'candidate':d.prediction.candidate,'accepted':d.prediction.label,'score':d.prediction.score} for d in found],
        'blank_board_detections':len(blank),'scan':info}
print(json.dumps(report,indent=2))
if '--save' in sys.argv:
    (ROOT/'tests/constructed_board_replay.json').write_text(json.dumps(report,indent=2))
    after.save(ROOT/'demo/constructed_photographic_grid.png')
assert len(blank)==0
