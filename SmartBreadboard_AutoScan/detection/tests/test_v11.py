import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from camera import Camera
from camera_quality import metric
from shape_features import shapes
from autoscan import scan
from test_v9 import FakePort
class V11Test(unittest.TestCase):
    def test_fast_af(self):
        c=Camera.__new__(Camera);c.info='EPSINFO 1 protocol=4'
        c.port=FakePort(b'EPSFOCUS 1 continuous=1 status=0x00\n')
        self.assertTrue(c.modern and c.continuous and c.fast_focus)
        self.assertIn('continuous=1',c.focus_start());self.assertEqual(c.port.sent,[b'AFSTART\n'])
        c.port=FakePort(b'EPSFOCUS 1 continuous=1 status=0x10\n')
        self.assertIn('status=0x10',c.focus_status());self.assertEqual(c.port.sent,[b'AFSTATUS\n'])
    def test_shape_channels(self):
        a=Image.new('RGB',(40,20),'#cc2233');b=Image.new('RGB',(40,40),'#8b8b8b')
        z=shapes([a,b]);self.assertEqual(z.shape[0],2);self.assertTrue(np.isfinite(z).all());self.assertTrue(np.linalg.norm(z[0]-z[1])>1)
    def test_quality_nine_regions(self):
        m=metric(Image.new('RGB',(100,100),'#bbbbbb'));self.assertEqual(len(m['regions']),9);self.assertTrue(np.isfinite(m['rank']))
    def test_ensemble_schema(self):
        path=Path(__file__).resolve().parents[1]/'models/ensemble_v11.npz'
        if not path.exists():self.skipTest('Training not yet complete')
        with np.load(path,allow_pickle=False) as d:
            self.assertEqual(len(d['classes']),25);self.assertEqual(d['weights'].shape,(25,768))
            self.assertEqual(set(d['indices']),set(range(25)))
            self.assertTrue(np.isfinite(d['refs']).all())
            self.assertEqual(d['shape_weights'].shape[1],shapes([Image.new('RGB',(12,20))]).shape[1])
if __name__=='__main__':unittest.main()
