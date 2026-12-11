"""Development photo comparison, real model inference with native ORT here."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw,ImageFilter
from neural import NeuralModel,MODELS
from locator import Locator
from autoscan import scan
from tools.native_ort_check import Session
root=Path(__file__).resolve().parents[1]
m=NeuralModel(session_factory=Session);l=Locator(MODELS/'circuitcoach-yolo26n.onnx',session_factory=Session)
for n,path in enumerate([root/'research/eeg_rectified_input.jpg',root/'research/board_photos/eeg.jpg',root/'examples/test_scene_2.jpg',root/'research/eeg_rectified_input.jpg']):
    if not path.exists():continue
    im=Image.open(path).convert('RGB')
    stem=path.stem if n!=3 else 'eeg_simulated_camera'
    if n==3:
        import io
        im=im.resize((600,173),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(.65));b=io.BytesIO();im.save(b,format='JPEG',quality=65);b.seek(0);im=Image.open(b).convert('RGB')
    if path.name=='test_scene_2.jpg':
        k=min(1,850/max(im.size));im=im.resize(tuple(round(v*k) for v in im.size)).filter(ImageFilter.GaussianBlur(.55))
    t=time.time()
    ds,info=scan(im,m,l,detailed=True,progress=lambda s,p: print(path.name,s,flush=True) if int(p*100)%10==0 else None)
    print('RESULT',stem,im.size,round(time.time()-t,2),info,[(d.prediction.label,d.prediction.candidate,d.box,round(d.prediction.score or 0,3)) for d in ds],flush=True)
    d=ImageDraw.Draw(im)
    for item in ds:
        b=item.box;label=item.prediction.label or '?'+item.prediction.candidate
        d.rectangle(b,outline='lime' if item.prediction.label else 'orange',width=2);d.text((b[0],max(0,b[1]-12)),label,fill='white',stroke_width=2,stroke_fill='black')
    im.save(root/'research'/('V10_test_'+stem+'.jpg'),quality=93)
