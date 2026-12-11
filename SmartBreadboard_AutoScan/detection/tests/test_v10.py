import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from autoscan import tiles,proposals,scan
from memory import Memory
from camera_quality import best_frame,motion
from camera import Camera,controls_from_port,BASE_CONTROL_KEYS
from test_v9 import FakePort,stream
class V10Tests(unittest.TestCase):
    def test_tiles_cover_every_pixel(self):
        for size in (420,720):
            roi=(13,21,2573,1941);coverage=np.zeros((1941,2573),bool)
            for x,y,r,b in tiles(roi,size):coverage[y:b,x:r]=1
            self.assertTrue(coverage[21:,13:].all())
    def test_memory_persist_conflict_and_delete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'memory.npz';m=Memory(p)
            z=np.zeros((3,768),np.float32);z[:,0]=2**.5
            m.add('New part',z);m=Memory(p);self.assertEqual(m.match(z)[0],'New part')
            self.assertEqual(set(np.load(p).files),{'labels','vectors'})
            other=np.zeros_like(z);other[:,1]=2**.5
            self.assertIsNone(m.match(other))
            m.add('Conflicting label',z);self.assertIsNone(m.match(z))
            m.clear();self.assertFalse(p.exists());self.assertIsNone(m.match(z))
    def test_sharp_frame(self):
        im=Image.new('RGB',(400,250),'#ebebeb');d=ImageDraw.Draw(im)
        for x in range(15,390,15):
            for y in range(15,240,15):d.rectangle((x,y,x+4,y+4),fill='#222')
        blurred=im.filter(ImageFilter.GaussianBlur(2.5))
        self.assertIs(best_frame([blurred,im])[0],im)
        a,n=motion(im,None);self.assertEqual(motion(im,a)[1],0)
    def test_v3_usb_protocol(self):
        c=Camera.__new__(Camera);c.info='EPSINFO 1 ready=1 protocol=3'
        c.port=FakePort(b'EPSFOCUS 1 continuous=1 focused=1\n');self.assertIn('continuous=1',c.focus());self.assertEqual(c.port.sent,[b'AFON\n'])
        c.port=FakePort(b'EPSFOCUS 1 continuous=0\n');self.assertIn('continuous=0',c.focus_off());self.assertEqual(c.port.sent,[b'AFOFF\n'])
        c.port=FakePort(stream((2560,1920)));self.assertEqual(c.capture(True).size,(2560,1920))
    def test_legacy_controls_optional(self):
        p=FakePort(('EPSCTRL 1 '+' '.join(k+'=0' for k in BASE_CONTROL_KEYS)+'\n').encode())
        self.assertEqual(set(controls_from_port(p)),BASE_CONTROL_KEYS)
    def test_autoscan_no_empty_board(self):
        from locator import Detection
        class L:
            def predict(self,im,confidence):
                return [Detection('Resistor','Resistor',.95,(40,50,80,67))]
        class M:
            classes=['Resistor','Other']
            def camera_probabilities(self,imgs):
                n=len(imgs);return np.tile([.93,.07],(n,1)),np.repeat(.97,n),np.zeros((n,768))
        im=Image.new('RGB',(180,130),'#ddd');ImageDraw.Draw(im).rectangle((40,50,80,67),fill='#8b5c2f')
        d,info=scan(im,M(),L());self.assertTrue(any(q.prediction.label=='Resistor' for q in d));self.assertIn('snapshot',info['reason'])
if __name__=='__main__':unittest.main()
