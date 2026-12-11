"""Compare a partially annotated real board at two scales with the new detector."""
from pathlib import Path
import sys,json,time,io
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw,ImageFilter
from neural import NeuralModel,MODELS
from neural import CPUModel
from locator import Locator
from autoscan import scan
from scene import overlap
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'research/v11_photos';rows=json.loads((source/'manifest.json').read_text())
m=NeuralModel();l=Locator(MODELS/'circuitcoach-yolo26n.onnx')
row=next(r for r in rows if r['file']=='board_18.jpg')
results=[]
for size in ([float(x) for x in sys.argv[1:]] or [.55,1]):
    im=Image.open(source/row['file']).convert('RGB')
    if size<1:
        im=im.resize((round(im.width*size),round(im.height*size)),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(.60))
        buf=io.BytesIO();im.save(buf,format='JPEG',quality=67);buf.seek(0);im=Image.open(buf).convert('RGB')
    truth=[(c,tuple(round(x*size) for x in b)) for c,b in row['annotations']]
    t=time.time();ds,info=scan(im,m,l,detailed=True,progress=lambda msg,p:print(msg,flush=True) if int(p*100)%5==0 else None)
    pairs=sorted([(overlap(d.box,b)[0],i,j) for i,d in enumerate(ds) for j,(c,b) in enumerate(truth)],reverse=True)
    used=set();seen=set();tp=0;matches=[]
    for iou,i,j in pairs:
        if iou<.25:break
        if i in used or j in seen:continue
        used.add(i);seen.add(j);d=ds[i];c,bb=truth[j];tp+=d.prediction.label==c
        matches.append({'truth':c,'label':d.prediction.label,'candidate':d.prediction.candidate,'iou':round(iou,3)})
    result={'file':row['file'],'scale':size,'truth':len(truth),'localized':len(seen),'correct':tp,'accepted':sum(x.prediction.label is not None for x in ds),'review':sum(x.prediction.label is None for x in ds),'time_s':round(time.time()-t,1),'matches':matches,'info':info}
    print(json.dumps(result),flush=True);results.append(result)
    d=ImageDraw.Draw(im)
    for det in ds:
        label=det.prediction.label or '? '+det.prediction.candidate
        d.rectangle(det.box,outline='lime' if det.prediction.label else 'orange',width=2)
        d.text((det.box[0],max(0,det.box[1]-12)),label,fill='white',stroke_width=2,stroke_fill='black')
    im.save(ROOT/'research'/f'V13_test_board_18_{size}.jpg')
    (ROOT/'research/V13_board_replay.json').write_text(json.dumps(results,indent=2))
