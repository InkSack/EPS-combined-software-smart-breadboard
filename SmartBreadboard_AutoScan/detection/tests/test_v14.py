"""V14 geometry, selective cues and consensus verification tests; no runtime network."""
import sys,unittest,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from board_map import build
from refine import strong_first_pass
from memory import Memory
from visual_cues import GROUPS,features,compare,refine_probabilities
ROOT=Path(__file__).resolve().parents[1]
class TestV14(unittest.TestCase):
    def test_dark_blue_board(self):
        im=Image.open(ROOT/'research/v11_photos/board_03.jpg').convert('RGB');m=build(im)
        self.assertTrue(m.valid);self.assertGreaterEqual(len(m.holes),70)
        rows=json.loads((ROOT/'research/v11_photos/manifest.json').read_text())
        for c,b in next(x for x in rows if x['file']=='board_03.jpg')['annotations']:
            self.assertFalse(m.board_only(b),c)
    def test_strong_first_pass_requires_three_agreements(self):
        p=np.tile([.92,.06,.02],(3,1));o=np.ones(3);cs=['Diode','Fuse','Other']
        self.assertTrue(strong_first_pass(p,o,cs,.55,'Diode'))
        self.assertFalse(strong_first_pass(p,o,cs,.55,'Fuse'))
        p[2]=[.20,.78,.02]
        self.assertFalse(strong_first_pass(p,o,cs,.55,'Diode'))
    def test_memory_cannot_override_from_one_view(self):
        with tempfile.TemporaryDirectory() as d:
            mem=Memory(Path(d)/'local.npz');a=np.zeros((1,768),np.float32);a[:,0]=np.sqrt(2);mem.add('Diode',a)
            b=np.zeros((2,768),np.float32);b[0]=a;b[1,1]=np.sqrt(2)
            self.assertIsNone(mem.match(b));self.assertEqual(mem.match(np.repeat(a,2,axis=0))[0],'Diode')
    def test_cue_shape_finite(self):
        a=Image.new('RGB',(90,50),'#eaeaea');d=ImageDraw.Draw(a);d.rectangle((18,15,72,35),fill='#151515');d.rectangle((58,15,63,35),fill='#bdbdbd')
        v=features(a);self.assertTrue(np.isfinite(v).all());self.assertEqual(v.ndim,1)
        self.assertLess(np.mean((v-features(a.transpose(Image.Transpose.ROTATE_180)))**2),.006)
    def test_cues_mass_and_high_certainty_preserved(self):
        path=ROOT/'models/visual_cues_v14.npz'
        with np.load(path) as f:head={k:f[k] for k in f.files}
        with np.load(ROOT/'models/ensemble_v11.npz') as f:classes=f['classes'].tolist()
        im=Image.open(ROOT/'research/V14_photo_library/0001.jpg')
        v=features(im);p=np.full((2,len(classes)),.0,dtype=np.float32)
        ids=[classes.index(x) for x in ('Diode','Fuse')]
        p[0,ids]=[.56,.44];p[1,ids]=[.94,.06]
        q=refine_probabilities(p,[im,im],classes,head)
        np.testing.assert_allclose(q.sum(1),1,atol=1e-6);np.testing.assert_allclose(q[1],p[1]);self.assertTrue((q>=0).all())
        for k,g in enumerate(GROUPS):
            a,b,c,sim=compare(v.reshape(1,-1),head,k)
            self.assertEqual(a.shape,(1,len(g)));self.assertTrue(np.isfinite(a).all());self.assertAlmostEqual(float(a.sum()),1,places=5)
    def test_ensemble_interface_with_stub_encoder(self):
        # Exercise V14 wiring without starting the third-party ONNX runtime.
        from neural import NeuralModel
        class StubEncoder:
            def __init__(self,path):pass
            def run(self,x):
                z=np.zeros((len(x),257,384),np.float32);z[:,:,1]=1
                return z
        model=NeuralModel(session_factory=StubEncoder)
        p,o,z=model.camera_probabilities([Image.new('RGB',(60,40),'white')])
        self.assertEqual(p.shape,(1,25));self.assertEqual(z.shape,(1,768))
        self.assertAlmostEqual(float(p.sum()),1,places=5);self.assertTrue(np.isfinite(o).all())
    def test_evaluation_groups_disjoint(self):
        r=json.loads((ROOT/'research/V14_photo_library/manifest.json').read_text())
        tr={x['source_group'] for x in r if x['split']=='train'};te={x['source_group'] for x in r if x['split']=='test'}
        self.assertFalse(tr&te)
if __name__=='__main__':unittest.main()
