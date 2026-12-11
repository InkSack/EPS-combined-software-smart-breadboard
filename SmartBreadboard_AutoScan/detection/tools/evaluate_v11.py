"""Paired whole-scene development replay. Known, pre-annotated visible bodies.
Board18 has partial annotations: extra accepted boxes are not necessarily false.
"""
from pathlib import Path
import sys,json,time,io
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw,ImageFilter
from tools.native_ort_check import Session
from neural import NeuralModel,MODELS
from locator import Locator
from autoscan import scan
from scene import overlap
ROOT=Path(__file__).resolve().parents[1]
source=Path(sys.argv[1]);version=sys.argv[2]
rows=json.loads((source/'manifest.json').read_text())
m=NeuralModel(session_factory=Session);l=Locator(MODELS/'circuitcoach-yolo26n.onnx',session_factory=Session)
results=[]
for fn in (sys.argv[3:] or ('board_03.jpg','board_18.jpg')):
    row=next(r for r in rows if r['file']==fn)
    for size in (1,.55):
        im=Image.open(source/fn).convert('RGB')
        if size<1:
            im=im.resize((round(im.width*size),round(im.height*size)),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(.60))
            b=io.BytesIO();im.save(b,format='JPEG',quality=67);b.seek(0);im=Image.open(b).convert('RGB')
        truth=[(c,tuple(round(x*size) for x in b)) for c,b in row['annotations']]
        t=time.time();ds,info=scan(im,m,l,detailed=True)
        # Find one-to-one localization matches, highest IoU first.
        pairs=sorted([(overlap(d.box,b)[0],i,j) for i,d in enumerate(ds) for j,(c,b) in enumerate(truth)],reverse=True)
        a=set();b=set();tp=0;matches=[]
        for iou,i,j in pairs:
            if iou<.25:break
            if i in a or j in b:continue
            a.add(i);b.add(j);d=ds[i];c,bb=truth[j];ok=d.prediction.label==c
            tp+=ok;matches.append({'truth':c,'label':d.prediction.label,'candidate':d.prediction.candidate,'iou':round(iou,3)})
        row_result={'file':fn,'scale':size,'truth':len(truth),'localized':len(b),'correct':tp,'accepted':sum(x.prediction.label is not None for x in ds),'review':sum(x.prediction.label is None for x in ds),'time_s':round(time.time()-t,1),'matches':matches,'boxes':[(d.box,d.prediction.label,d.prediction.candidate) for d in ds],'info':info}
        print(json.dumps(row_result),flush=True);results.append(row_result)
        if version.startswith('V11'):
            d=ImageDraw.Draw(im)
            for det in ds:
                label=det.prediction.label or '? '+det.prediction.candidate
                d.rectangle(det.box,outline='lime' if det.prediction.label else 'orange',width=2)
                d.text((det.box[0],max(0,det.box[1]-12)),label,fill='white',stroke_width=2,stroke_fill='black')
            im.save(ROOT/'research'/f'V11_test_{Path(fn).stem}_{size}.jpg')
out=ROOT/'research'/f'{version}_new_board_replay.json';out.write_text(json.dumps(results,indent=2))
