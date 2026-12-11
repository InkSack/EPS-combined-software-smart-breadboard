"""Host protocol and batch-control tests; no live ESP32 needed."""
import sys, unittest, io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from camera import CONTROL_RANGES, ControlRejected, controls_from_port, set_control_on_port
from camera_controls import apply_controls,slider_values

DEFAULTS={k:0 for k in CONTROL_RANGES}
DEFAULTS.update(jpeg_quality=7,preview_quality=19,awb=1,awb_gain=1,aec=1,agc=1,aec_value=240,agc_gain=4)
class Port:
    def __init__(self,raw):self.data=io.BytesIO(raw);self.sent=[]
    def write(self,b):self.sent.append(b);return len(b)
    def readline(self,n):return self.data.readline(n)
def status(values):
    return ('EPSCTRL 1 '+' '.join(f'{k}={v}' for k,v in values.items())+'\n').encode()
class FakeCamera:
    def __init__(self):self.values=DEFAULTS.copy();self.log=[]
    def set_control(self,key,v):
        self.log.append((key,v))
        if key=='sharpness':raise ControlRejected('sharpness: unsupported')
        self.values[key]=v;return v
    def controls(self):self.log.append('GETCTRL');return self.values.copy()
    def capture(self):self.log.append('CAP');return 'fresh frame'
class TestControls(unittest.TestCase):
    def test_get(self):
        p=Port(b'boot log\n'+status(DEFAULTS))
        self.assertEqual(controls_from_port(p),DEFAULTS)
        self.assertEqual(p.sent,[b'GETCTRL\n'])
    def test_get_old_firmware(self):
        with self.assertRaisesRegex(ControlRejected,'included USB camera firmware'):
            controls_from_port(Port(b'EPSERR unknown_command\n'))
    def test_get_malformed(self):
        for line in [b'EPSCTRL 1 brightness=2\n',status(DEFAULTS).strip()+b' brightness=1\n',status(DEFAULTS).replace(b'brightness=0',b'brightness=NaN')]:
            with self.subTest(line=line):
                with self.assertRaises(ValueError):controls_from_port(Port(line))
    def test_control_ack(self):
        p=Port(b'EPSACK 1 brightness -2\n')
        self.assertEqual(set_control_on_port(p,'brightness',-2),-2)
        self.assertEqual(p.sent,[b'SET brightness -2\n'])
    def test_control_invalid(self):
        p=Port(b'')
        for key,v in [('brightness',3),('fake',0),('awb',2),('aec_value',-1)]:
            with self.assertRaises(ValueError):set_control_on_port(p,key,v)
        self.assertEqual(p.sent,[])
        with self.assertRaises(ValueError):set_control_on_port(Port(b'EPSACK 1 contrast 0\n'),'brightness',0)
        with self.assertRaises(ControlRejected):set_control_on_port(Port(b'EPSERR control_unsupported\n'),'sharpness',1)
    def test_batch_order(self):
        c=FakeCamera();v,w,img=apply_controls(c,{'aec_value':100,'aec':0,'sharpness':1,'brightness':-1})
        self.assertEqual(c.log,[('brightness',-1),('sharpness',1),('aec',0),('aec_value',100),'GETCTRL','CAP'])
        self.assertEqual(v['brightness'],-1);self.assertEqual(v['sharpness'],0);self.assertEqual(v['aec_value'],100);self.assertEqual(img,'fresh frame');self.assertEqual(len(w),1)
    def test_slider_limits(self):
        v=DEFAULTS.copy();v['aec_value']=2200;v['agc_gain']=51
        self.assertEqual(controls_from_port(Port(status(v))),v)
        display,notes=slider_values(v)
        self.assertEqual(display['aec_value'],1200);self.assertEqual(display['agc_gain'],30)
        self.assertEqual(len(notes),2);self.assertEqual(v['agc_gain'],51)
if __name__=='__main__':unittest.main(verbosity=2)
