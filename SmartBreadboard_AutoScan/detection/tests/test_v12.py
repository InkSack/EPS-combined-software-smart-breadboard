import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from refine import evidence,verify
from patch_locator import centers
from autoscan import confirmed_holes
class V12Tests(unittest.TestCase):
    def test_no_confidence_cherry_pick(self):
        cls=['Diode','Fuse','Other']
        rows=np.array([[.98,.01,.01],[.30,.65,.05],[.30,.65,.05],[.35,.60,.05],[.30,.66,.04]])
        self.assertFalse(evidence(rows,np.ones(5),cls,.60)[0])
    def test_threshold_respected(self):
        cls=['Diode','Fuse','Other']
        rows=np.tile([.70,.25,.05],(5,1))
        self.assertTrue(evidence(rows,np.ones(5),cls,.55)[0])
        self.assertFalse(evidence(rows,np.ones(5),cls,.70)[0])
    def test_bounded_retries(self):
        class Model:
            classes=['Diode','Fuse','Other']
            calls=0
            def camera_probabilities(self,ims):
                self.calls+=1
                return np.tile([.47,.48,.05],(len(ims),1)),np.ones(len(ims)),None
        m=Model();p=np.tile([.47,.48,.05],(5,1));o=np.ones(5)
        ans=verify(m,Image.new('RGB',(60,60)),[((5,5,50,50),None,p,o)],.6,2)
        self.assertEqual(m.calls,2);self.assertEqual(ans[0][1],2);self.assertFalse(ans[0][0][0])
    def test_holes_only_regular(self):
        g=np.full((140,140),225.,np.float32);bg=g.copy();sat=np.zeros_like(g)
        for y in range(10,131,12):
            for x in range(10,131,12):g[y:y+4,x:x+4]=45
        g[2:7,100:105]=45;sat[2:7,100:105]=90
        mask=confirmed_holes(g,bg,sat,12)
        self.assertGreater(mask.sum(),1200);self.assertFalse(mask[3,102])
    def test_patch_centers_letterbox(self):
        a=centers(400,200)
        self.assertEqual(a.shape,(256,2))
        self.assertGreater((a[:,1]<0).sum(),0);self.assertGreater((a[:,1]>1).sum(),0)
    def test_model_files(self):
        root=Path(__file__).resolve().parents[1]/'models'
        v=np.load(root/'patch_locator_v12.npz')
        self.assertTrue(np.isfinite(v['weight']).all())
        if not (root/'ensemble_v12.npz').exists():self.skipTest('head training')
        f=np.load(root/'ensemble_v12.npz')
        self.assertEqual(f['weights'].shape,(25,768))
        self.assertEqual(f['new_refs'].shape[1],768)
        self.assertTrue(np.isfinite(f['weights']).all())
if __name__=='__main__':unittest.main()
