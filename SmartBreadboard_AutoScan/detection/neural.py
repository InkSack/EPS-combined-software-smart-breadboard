"""Bundled, frozen DINOv2 feature model + supervised family classifier.

No model acquisition, downloads, telemetry, or camera storage. On Windows,
standard ONNX Runtime CPU dependency must be installed in the Python environment.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from detector import Prediction

MODELS=Path(__file__).resolve().parent/'models'
MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)

def prepare(im):
    im=im.convert('RGB');w,h=im.size
    a=np.asarray(im)
    edge=np.concatenate((a[0],a[-1],a[:,0],a[:,-1]))
    fill=tuple(np.median(edge,axis=0).astype(np.uint8).tolist())
    s=204/max(w,h);rw,rh=max(1,round(w*s)),max(1,round(h*s))
    # Preserve original V5 OpenCV resize when installed; Pillow fallback has
    # equivalent dimensions and colour normalization but minor pixel differences.
    try:
        import cv2
        scaled=Image.fromarray(cv2.resize(a,(rw,rh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC))
    except ImportError:
        scaled=im.resize((rw,rh),Image.Resampling.BOX if s<1 else Image.Resampling.BICUBIC)
    pad=Image.new('RGB',(224,224),fill);pad.paste(scaled,((224-rw)//2,(224-rh)//2))
    return np.asarray(pad)

def tensor(images):
    a=np.stack([prepare(x) for x in images]).astype(np.float32)/255.
    return np.ascontiguousarray(((a-MEAN)/STD).transpose(0,3,1,2))

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def features(z):
    if z.ndim!=3 or z.shape[2]!=384 or z.shape[1]<2:raise ValueError(f'Unexpected encoder output {z.shape}')
    return np.concatenate([normalize(z[:,0]),normalize(z[:,1:].mean(axis=1))],axis=1).astype(np.float32)
def softmax(a):
    e=np.exp(a-a.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)

class CPUModel:
    def __init__(self,path):
        try:import onnxruntime as ort
        except ImportError as e:raise RuntimeError('ONNX Runtime is missing. Run SETUP_Windows.bat or install the requirements in your approved Python environment.') from e
        ort.disable_telemetry_events()
        so=ort.SessionOptions();so.intra_op_num_threads=3;so.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider'])
        self.input=self.session.get_inputs()[0].name
    def run(self,x):return self.session.run(None,{self.input:x})[0]

class NeuralModel:
    """Uses the V5 trained head and reference bank; no user training required."""
    def __init__(self,model_dir=MODELS,session_factory=CPUModel):
        self.dir=Path(model_dir)
        with np.load(self.dir/'classifier.npz',allow_pickle=False) as f:
            self.classes=f['classes'].tolist();self.weights=f['weights'];self.bias=f['bias']
            self.threshold=float(f['threshold']);self.margin=float(f['margin']);self.blend=float(f['reference_blend'])
        with np.load(self.dir/'visual_reference_bank.npz',allow_pickle=False) as r:
            self.refs=r['vectors'];self.indices=r['indices']
        if self.weights.shape!=(len(self.classes),768) or self.refs.ndim!=2 or self.refs.shape[1]!=768 or len(self.indices)!=len(self.refs):
            raise ValueError('Invalid pretrained model weights')
        self.encoder=session_factory(self.dir/'dinov2_small_quantized.onnx')
        self.adapter=None
        if (self.dir/'board_adapter.npz').exists():
            with np.load(self.dir/'board_adapter.npz',allow_pickle=False) as a:
                if a['classes'].tolist()!=self.classes:raise ValueError('Board adapter class order mismatch')
                self.adapter=(a['weights'],a['bias'])
        self.camera_adapter=None
        if (self.dir/'camera_adapter.npz').exists():
            with np.load(self.dir/'camera_adapter.npz',allow_pickle=False) as a:
                if a['classes'].tolist()!=self.classes:raise ValueError('Camera adapter class order mismatch')
                self.camera_adapter=(a['weights'],a['bias'],a['object_weights'],a['object_bias'])
        self.base_classes=list(self.classes)
        self.ensemble=None
        if (self.dir/'ensemble_v11.npz').exists():
            with np.load(self.dir/'ensemble_v11.npz',allow_pickle=False) as f:
                self.ensemble={k:f[k] for k in f.files}
            self.classes=self.ensemble['classes'].tolist()
            self.old_indices=[self.classes.index(c) for c in self.base_classes]
            if self.ensemble['weights'].shape!=(len(self.classes),768):raise ValueError('V11 ensemble weights invalid')
        self.v12=None;self.patch_head=None
        if (self.dir/'ensemble_v12.npz').exists():
            with np.load(self.dir/'ensemble_v12.npz',allow_pickle=False) as f:
                if f['classes'].tolist()!=self.classes:raise ValueError('V12 class order mismatch')
                self.v12={k:f[k] for k in f.files if k not in ('new_refs','new_indices')}
        if (self.dir/'patch_locator_v12.npz').exists():
            with np.load(self.dir/'patch_locator_v12.npz',allow_pickle=False) as f:
                self.patch_head={k:f[k] for k in f.files}
        self.v13=None
        if (self.dir/'ensemble_v13.npz').exists():
            with np.load(self.dir/'ensemble_v13.npz',allow_pickle=False) as f:
                if f['classes'].tolist()!=self.classes:raise ValueError('V13 class order mismatch')
                self.v13={k:f[k] for k in f.files if k not in ('new_refs','new_indices')}
        self.v13_targeted=None
        if (self.dir/'ensemble_v13_targeted.npz').exists():
            with np.load(self.dir/'ensemble_v13_targeted.npz',allow_pickle=False) as f:
                if f['classes'].tolist()!=self.classes:raise ValueError('V13 targeted class order mismatch')
                self.v13_targeted={k:f[k] for k in f.files if k not in ('new_refs','new_indices')}
        self.visual_cues=None
        if (self.dir/'visual_cues_v14.npz').exists():
            with np.load(self.dir/'visual_cues_v14.npz',allow_pickle=False) as f:
                self.visual_cues={k:f[k] for k in f.files}
        self.threshold=max(self.threshold,.60);self.margin=max(self.margin,.20)
        self.calibration_status='Pretrained crop model; physical-camera accuracy not yet validated'
    def embeddings(self,images):
        return np.concatenate([features(self.encoder.run(tensor(images[i:i+8]))) for i in range(0,len(images),8)])
    def camera_probabilities(self,images):
        z=self.embeddings(images)
        if self.ensemble is not None:
            from shape_features import shapes
            f=self.ensemble
            main=softmax(z@f['weights'].T+f['bias'])
            w,b,ow,ob=self.camera_adapter
            old=softmax(z@w.T+b)
            prior=np.zeros_like(main);prior[:,self.old_indices]=old
            sh=softmax(((shapes(images)-f['shape_mean'])/f['shape_std'])@f['shape_weights'].T+f['shape_bias'])
            sim=z@f['refs'].T*.5
            rs=[]
            for i in range(len(self.classes)):
                m=sim[:,f['indices']==i];k=min(3,m.shape[1])
                rs.append(np.partition(m,-k,axis=1)[:,-k:].mean(1))
            ref=softmax(np.column_stack(rs)*30)
            p=.72*main+.12*prior+.07*sh+.09*ref
            obj=1/(1+np.exp(-np.clip(z@f['object_weights'].reshape(-1)+f['object_bias'],-40,40)))
            if self.v12 is not None:
                from v12_head import combine
                p,obj=combine(p,obj,z,self.v12)
            if self.v13 is not None:
                from v13_head import combine
                p,obj=combine(p,obj,z,self.v13)
            if self.v13_targeted is not None:
                t=self.v13_targeted
                p=.75*p+.25*softmax(z@t['weights'].T+t['bias'])
                q=1/(1+np.exp(-np.clip(z@t['object_weights'].reshape(-1)+t['object_bias'],-40,40)))
                obj=.75*obj+.25*q.reshape(-1)
            if self.visual_cues is not None:
                from visual_cues import refine_probabilities
                p=refine_probabilities(p,images,self.classes,self.visual_cues)
            return p,obj.reshape(-1),z
        base=softmax(z@self.weights.T+self.bias)
        if self.adapter:
            w,b=self.adapter;base=.30*base+.70*softmax(z@w.T+b)
        if self.camera_adapter:
            w,b,ow,ob=self.camera_adapter
            p=.40*base+.60*softmax(z@w.T+b)
            obj=1/(1+np.exp(-np.clip(z@ow.reshape(-1)+ob,-40,40)))
            return p,obj.reshape(-1),z
        return base,1-base[:,self.classes.index('Other')],z
    def probabilities(self,images,board=False):
        if self.ensemble is not None:return self.camera_probabilities(images)[0]
        results=[]
        # Limit batch memory on a normal university computer.
        for start in range(0,len(images),8):
            z=features(self.encoder.run(tensor(images[start:start+8])))
            probs=softmax(z@self.weights.T+self.bias)
            sim=z@self.refs.T*.5
            ranks=[]
            for i in range(len(self.classes)):
                mat=sim[:,self.indices==i]
                if not mat.shape[1]:raise ValueError('Missing class reference vectors')
                k=min(3,mat.shape[1]);ranks.append(np.partition(mat,-k,axis=1)[:,-k:].mean(axis=1))
            ref=softmax(np.column_stack(ranks)*30)
            base=(1-self.blend)*probs+self.blend*ref
            if self.adapter is not None:
                w,b=self.adapter;adapted=softmax(z@w.T+b)
                alpha=.73 if board else .35
                base=(1-alpha)*base+alpha*adapted
            results.append(base)
        return np.concatenate(results)
    def decisions(self,probabilities,group_sizes):
        out=[];pos=0
        for n in group_sizes:
            rows=probabilities[pos:pos+n];pos+=n
            p=rows.mean(axis=0);order=np.argsort(p)[::-1];i,j=order[:2]
            score=float(p[i]);gap=score-float(p[j]);candidate=self.classes[i]
            # Multiple crop views must agree. No label from a single optimistic view.
            votes=rows.argmax(axis=1);agree=int(np.count_nonzero(votes==i))
            accepted=(candidate!='Other' and score>=self.threshold and gap>=self.margin and agree>=max(2,(n+1)//2))
            status='Pretrained match' if accepted else ('Other / negative' if candidate=='Other' else 'Uncertain')
            out.append(Prediction(candidate if accepted else None,candidate,status,None,gap,0,score))
        return out
    def classify_regions(self,im,boxes):
        views=[];sizes=[]
        for x,y,r,b in boxes:
            crop=im.crop((x,y,r,b))
            # tight, rotated, context: don't trust a single accidental crop.
            p=max(2,round(min(r-x,b-y)*.12));wide=im.crop((max(0,x-p),max(0,y-p),min(im.width,r+p),min(im.height,b+p)))
            views.extend([crop,crop.transpose(Image.Transpose.ROTATE_90),wide]);sizes.append(3)
        if not views:return []
        return self.decisions(self.probabilities(views),sizes)
    def classify_board_regions(self,im,boxes):
        views=[]
        for x,y,r,b in boxes:
            p=max(1,round(min(r-x,b-y)*.12))
            crop=im.crop((x,y,r,b))
            views.extend([crop,im.crop((max(0,x-p),max(0,y-p),min(im.width,r+p),min(im.height,b+p)))])
        if not views:return []
        probs=self.probabilities(views,board=True)
        out=[]
        for rows in probs.reshape(-1,2,len(self.classes)):
            p=rows.mean(axis=0);i,j=np.argsort(p)[-2:][::-1]
            c=self.classes[i];score=float(p[i]);gap=score-float(p[j])
            ok=c!='Other' and score>=.54 and gap>=.15
            out.append(Prediction(c if ok else None,c,'Board model match' if ok else 'Uncertain',None,gap,0,score))
        return out
    def predict(self,crop):return self.classify_regions(crop,[(0,0,*crop.size)])[0]
