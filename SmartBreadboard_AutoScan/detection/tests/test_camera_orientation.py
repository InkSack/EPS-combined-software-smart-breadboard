"""Asymmetric-image checks for the USB orientation correction."""
import io,sys,unittest,zlib,tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
from camera import Camera,DEFAULT_ORIENTATION,ORIENTATIONS,orient_frame,read_orientation,save_orientation,open_image,frame_from_port

class FakePort:
    def __init__(self,raw):self.data=io.BytesIO(raw);self.commands=[]
    def write(self,b):self.commands.append(b);return len(b)
    def read(self,n):return self.data.read(n)
    def readline(self,n):return self.data.readline(n)

def sample(size=(80,48)):
    im=Image.new('RGB',size);d=ImageDraw.Draw(im)
    w,h=size;d.rectangle((0,0,w//2-1,h//2-1),fill='red');d.rectangle((w//2,0,w-1,h//2-1),fill='green')
    d.rectangle((0,h//2,w//2-1,h-1),fill='blue');d.rectangle((w//2,h//2,w-1,h-1),fill='yellow')
    return im

def stream(im):
    out=io.BytesIO();im.save(out,format='JPEG',quality=98,subsampling=0)
    b=out.getvalue();w,h=im.size
    return f'EPSJPEG 1 {len(b)} {w} {h} {zlib.crc32(b):08x}\n'.encode()+b

def fake_camera(raw,mode=DEFAULT_ORIENTATION,protocol=4):
    c=Camera.__new__(Camera);c.info=f'EPSINFO 1 ready=1 protocol={protocol}';c.port=FakePort(raw);c.set_orientation(mode)
    return c

class OrientationTests(unittest.TestCase):
    def test_default_preview_and_both_snapshot_modes(self):
        im=sample();raw=stream(im);decoded=frame_from_port(FakePort(raw))
        c=fake_camera(raw*3)
        expected=decoded.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        for frame in (c.preview_frame(),c.capture(),c.capture(high=True)):
            self.assertEqual(frame.tobytes(),expected.tobytes())
            self.assertEqual(frame.size,im.size)
        self.assertEqual(c.port.commands,[b'PREV\n',b'CAP\n',b'CAP5\n'])
    def test_each_orientation(self):
        im=sample();raw=stream(im);decoded=frame_from_port(FakePort(raw))
        for label,method in ORIENTATIONS.items():
            c=fake_camera(raw*2,label)
            expected=decoded if method is None else decoded.transpose(method)
            self.assertEqual(c.preview_frame().tobytes(),expected.tobytes())
            self.assertEqual(c.capture(high=True).size,expected.size)
    def test_retry_does_not_double_flip(self):
        raw=stream(sample());c=fake_camera(b'EPSERR stale_resolution_frame\n'+raw)
        actual=c.capture(high=True);expected=frame_from_port(FakePort(raw)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertEqual(actual.tobytes(),expected.tobytes());self.assertEqual(c.port.commands,[b'CAP5\n',b'CAP5\n'])
    def test_old_protocol_preview(self):
        raw=stream(sample());c=fake_camera(raw,protocol=1)
        self.assertEqual(c.preview_frame().tobytes(),frame_from_port(FakePort(raw)).transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes())
        self.assertEqual(c.port.commands,[b'CAP\n'])
    def test_change_and_restore(self):
        raw=stream(sample());decoded=frame_from_port(FakePort(raw));c=fake_camera(raw*2)
        self.assertEqual(c.preview_frame().tobytes(),decoded.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes())
        c.set_orientation('As received (no correction)')
        self.assertEqual(c.capture().tobytes(),decoded.tobytes())
    def test_preferences_and_imported_photo(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'orientation.json'
            self.assertEqual(read_orientation(p),DEFAULT_ORIENTATION)
            save_orientation('Rotate 180°',p)
            self.assertEqual(read_orientation(p),'Rotate 180°')
            p.write_text('{"orientation": ["invalid"]}')
            self.assertEqual(read_orientation(p),DEFAULT_ORIENTATION)
            with self.assertRaises(ValueError):save_orientation('nonsense',p)
            photo=Path(d)/'photo.png';im=sample();im.save(photo)
            self.assertEqual(open_image(photo).tobytes(),im.tobytes())

if __name__=='__main__':unittest.main()
