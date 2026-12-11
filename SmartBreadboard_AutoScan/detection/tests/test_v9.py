import io, unittest, zlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
from camera import frame_from_port,Camera
from board_regions import proposals
from scene import overlap, direct_scan
from detector import Prediction
class FakePort:
    def __init__(self,b):self.data=io.BytesIO(b);self.sent=[]
    def write(self,b):self.sent.append(b);return len(b)
    def readline(self,n):return self.data.readline(n)
    def read(self,n):return self.data.read(n)
def stream(size=(640,480),bad=False):
    f=io.BytesIO();Image.new('RGB',size,'white').save(f,format='JPEG');b=f.getvalue()
    return f'EPSJPEG 1 {len(b)} {size[0]} {size[1]} {zlib.crc32(b)+(1 if bad else 0):08x}\n'.encode()+b
class V9Tests(unittest.TestCase):
    def test_preview(self):
        p=FakePort(stream());self.assertEqual(frame_from_port(p,command='PREV').size,(640,480));self.assertEqual(p.sent,[b'PREV\n'])
    def test_capture(self):
        p=FakePort(stream((1600,1200)));self.assertEqual(frame_from_port(p).size,(1600,1200));self.assertEqual(p.sent,[b'CAP\n'])
    def test_high_resolution(self):
        camera=Camera.__new__(Camera);camera.info='EPSINFO 1 ready=1 protocol=2';camera.port=FakePort(stream((2560,1920)))
        self.assertEqual(camera.capture(high=True).size,(2560,1920));self.assertEqual(camera.port.sent,[b'CAP5\n'])
    def test_preview_checksum(self):
        with self.assertRaisesRegex(ValueError,'checksum'):frame_from_port(FakePort(stream(bad=True)),command='PREV')
    def test_focus(self):
        camera=Camera.__new__(Camera);camera.info='EPSINFO 1 ready=1 protocol=2';camera.port=FakePort(b'EPSFOCUS 1 status=0x10 focused=1 paused=1\n')
        self.assertIn('focused=1',camera.focus());self.assertEqual(camera.port.sent,[b'AF\n'])
    def test_old_fw_focus(self):
        camera=Camera.__new__(Camera);camera.info='EPSINFO 1 ready=1';camera.port=FakePort(b'')
        with self.assertRaisesRegex(RuntimeError,'included camera firmware'):camera.focus()
    def test_grid_proposal(self):
        im=Image.new('RGB',(500,300),'#ddd9d0');d=ImageDraw.Draw(im)
        for x in range(15,490,15):
            for y in range(15,290,15):d.rectangle((x-2,y-2,x+2,y+2),fill='#444444')
        d.ellipse((150,120,180,151),fill='#155dcd')
        boxes,p=proposals(im)
        self.assertTrue(any(overlap(b,(150,120,181,152))[0]>.5 for _,b in boxes))
        self.assertLess(len(boxes),30)
    def test_other_never_shown_in_direct(self):
        class Locator:
            def predict(self,*a,**k):return []
        class Model:
            def classify_regions(self,im,boxes):return [Prediction(None,'Other','Uncertain',score=.95) for _ in boxes]
        im=Image.new('RGB',(250,200),'#eeeeee');ImageDraw.Draw(im).rectangle((80,80,110,100),fill='red')
        found,_=direct_scan(im,Model(),Locator())
        self.assertEqual(found,[])
if __name__=='__main__':unittest.main()
