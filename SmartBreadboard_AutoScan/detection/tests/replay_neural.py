"""Replay existing archived photographs; this is not an independent field benchmark."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from neural import NeuralModel
from locator import Locator
from scene import direct_scan
ROOT=Path(__file__).resolve().parents[1]
if '--native' in sys.argv:
    from tools.native_ort_check import Session
    kwargs={'session_factory':Session}
else:kwargs={}
m=NeuralModel(**kwargs)
loc=Locator(ROOT/'models/circuitcoach-yolo26n.onnx',**kwargs)
truth={'single_ceramic_capacitor.jpg':'Ceramic capacitor','single_diode.jpg':'Diode','single_electrolytic_capacitor.jpg':'Electrolytic capacitor','single_led.jpg':'LED','single_resistor.jpg':'Resistor','single_transistor_to-92.jpg':'Transistor / TO-92'}
rows=[];t=time.monotonic()
for name,expected in truth.items():
    im=Image.open(ROOT/'examples'/name).convert('RGB')
    p=m.predict(im)
    rows.append({'file':name,'expected':expected,'label':p.label,'score':p.score,'correct':p.label==expected})
    print(name,p.label,p.score,flush=True)
direct=[]
for file in sorted((ROOT/'examples').glob('test_scene*.jpg')):
    im=Image.open(file).convert('RGB')
    result,info=direct_scan(im,m,loc)
    direct.append({'file':file.name,'proposals':len(result),'accepted':[{'label':d.prediction.label,'box':d.box,'score':d.prediction.score} for d in result if d.prediction.label]})
    print(file.name,info,flush=True)
blank,info=direct_scan(Image.new('RGB',(640,480),'white'),m,loc)
report={'note':'Replay of archived examples previously tested during development; not independent data. Direct scenes inspected as smoke tests, not measured precision/recall.','runtime':'Linux native C API CPU' if kwargs else 'Python ONNX Runtime CPU','single_part':rows,'correct':sum(x['correct'] for x in rows),'direct_scenes':direct,'blank_accepted':sum(d.prediction.label is not None for d in blank),'elapsed_seconds':round(time.monotonic()-t,2)}
print(json.dumps(report,indent=2))
if '--save' in sys.argv:(ROOT/'tests/neural_replay.json').write_text(json.dumps(report,indent=2))
assert all(x['correct'] for x in rows)
assert report['blank_accepted']==0
