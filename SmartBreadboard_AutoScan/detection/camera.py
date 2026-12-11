"""USB JPEG protocol client. No networking. pyserial imported only on actual connection."""
import io, re, time, zlib, json
from pathlib import Path
from PIL import Image, ImageOps

# Host-only correction keeps the preview, photographs and detector coordinates in
# the same orientation. The sensor and USB protocol need no changes.
ORIENTATIONS={
    'Correct mirror (left/right)':Image.Transpose.FLIP_LEFT_RIGHT,
    'As received (no correction)':None,
    'Flip top/bottom':Image.Transpose.FLIP_TOP_BOTTOM,
    'Rotate 180°':Image.Transpose.ROTATE_180,
    'Rotate 90° clockwise':Image.Transpose.ROTATE_270,
    'Rotate 90° counterclockwise':Image.Transpose.ROTATE_90,
}
DEFAULT_ORIENTATION='Correct mirror (left/right)'
ORIENTATION_FILE=Path(__file__).resolve().parent/'camera_orientation.json'

def orient_frame(im,orientation):
    if orientation not in ORIENTATIONS:raise ValueError('Unknown camera orientation')
    method=ORIENTATIONS[orientation]
    return im if method is None else im.transpose(method)

def read_orientation(path=None):
    try:
        value=json.loads(Path(path or ORIENTATION_FILE).read_text(encoding='utf-8')).get('orientation')
        if value in ORIENTATIONS:return value
    except (OSError,ValueError,AttributeError,TypeError):pass
    return DEFAULT_ORIENTATION

def save_orientation(orientation,path=None):
    if orientation not in ORIENTATIONS:raise ValueError('Unknown camera orientation')
    path=Path(path or ORIENTATION_FILE)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps({'orientation':orientation},ensure_ascii=False),encoding='utf-8')
    temp.replace(path)

MAX_BYTES=4_000_000
# Insertion order matters: disable automatic modes before writing manual values.
CONTROL_RANGES={
    'brightness':(-2,2),'contrast':(-2,2),'saturation':(-2,2),'sharpness':(-2,2),
    'awb':(0,1),'awb_gain':(0,1),'wb_mode':(0,4),
    'aec':(0,1),'ae_level':(-2,2),'aec_value':(0,1200),
    'agc':(0,1),'agc_gain':(0,30),
}
BASE_CONTROL_KEYS=set(CONTROL_RANGES)
CONTROL_RANGES.update({'denoise':(0,4),'lenc':(0,1),'raw_gma':(0,1),'bpc':(0,1),'wpc':(0,1),'hmirror':(0,1),'vflip':(0,1),'jpeg_quality':(5,30),'preview_quality':(5,30)})
class ControlRejected(RuntimeError):
    """Explicit, framed error for unsupported or rejected controls."""
def valid_control(key,value):
    return key in CONTROL_RANGES and type(value) is int and CONTROL_RANGES[key][0]<=value<=CONTROL_RANGES[key][1]
def controls_from_port(port):
    port.write(b'GETCTRL\n')
    try:line=read_line(port,time.monotonic()+5,b'EPSCTRL ')
    except RuntimeError as e:
        if str(e)=='EPSERR unknown_command':
            raise ControlRejected('Camera controls require the included USB camera firmware. Upload the sketch, then reconnect.') from e
        raise
    words=line.decode('ascii').split()
    if words[:2]!=['EPSCTRL','1']:raise ValueError('Invalid camera controls response')
    result={}
    for word in words[2:]:
        k,v=word.split('=',1)
        if k in result or k not in CONTROL_RANGES:raise ValueError('Invalid camera control key')
        result[k]=int(v)
        # Driver startup status may exceed our portable slider range (e.g. OV5640 auto gain).
        if not -128<=result[k]<=65535:raise ValueError(f'Invalid camera setting: {k}')
    if not BASE_CONTROL_KEYS.issubset(result):raise ValueError('Incomplete camera controls response')
    return result
def set_control_on_port(port,key,value):
    if not valid_control(key,value):raise ValueError(f'Invalid setting: {key}={value}')
    port.write(f'SET {key} {value}\n'.encode('ascii'))
    try:line=read_line(port,time.monotonic()+5,b'EPSACK ')
    except RuntimeError as e:
        if str(e) in ('EPSERR control_unsupported','EPSERR control_range','EPSERR unknown_control'):
            raise ControlRejected(f'{key}: rejected by camera sensor ({e})') from e
        raise
    fields=line.decode('ascii').split()
    if len(fields)!=4 or fields[:3]!=['EPSACK','1',key]:raise ValueError('Invalid camera setting acknowledgement')
    actual=int(fields[3])
    if not valid_control(key,actual):raise ValueError('Camera returned an out-of-range setting')
    return actual

HEAD=re.compile(rb"EPSJPEG 1 (\d+) (\d+) (\d+) ([0-9a-fA-F]{8})")
def read_line(port, deadline, prefix):
    while time.monotonic()<deadline:
        line=port.readline(512).strip()
        if line.startswith(b'EPSERR '):raise RuntimeError(line.decode('ascii','replace'))
        if line.startswith(prefix):return line
    raise TimeoutError('No camera response. Check COM port, USB CDC, firmware and close Serial Monitor.')
def read_exact(port,n,deadline):
    data=bytearray()
    while len(data)<n and time.monotonic()<deadline:
        b=port.read(min(n-len(data),8192))
        if b:data.extend(b)
    if len(data)!=n:raise TimeoutError(f'Incomplete JPEG ({len(data)}/{n} bytes). Reconnect and retry.')
    return bytes(data)
def frame_from_port(port,timeout=30,command="CAP"):
    deadline=time.monotonic()+timeout
    if command not in ('CAP','PREV','CAP5'):raise ValueError('Invalid JPEG command')
    port.write((command+'\n').encode('ascii'))
    line=read_line(port,deadline,b'EPSJPEG ')
    m=HEAD.fullmatch(line)
    if not m:raise ValueError('Invalid firmware JPEG header')
    n,w,h=map(int,m.groups()[:3]);crc=int(m.group(4),16)
    if not 4<=n<=MAX_BYTES or not 1<=w<=3000 or not 1<=h<=3000:raise ValueError('Invalid JPEG dimensions or length')
    data=read_exact(port,n,deadline)
    if len(data)<4 or data[:2]!=b'\xff\xd8' or data[-2:]!=b'\xff\xd9' or zlib.crc32(data)!=crc:
        raise ValueError('JPEG checksum/framing failed. Reconnect and retry.')
    with Image.open(io.BytesIO(data)) as im:
        if im.format!='JPEG' or im.size!=(w,h):raise ValueError('Image did not match firmware header')
        im.load();return im.convert('RGB')
class Camera:
    def __init__(self,device,orientation=None):
        self.set_orientation(read_orientation() if orientation is None else orientation)
        import serial
        self.port=serial.Serial(device,115200,timeout=.20,write_timeout=3)
        try:
            time.sleep(1.2);self.port.reset_input_buffer()
            self.port.write(b'PING\n')
            read_line(self.port,time.monotonic()+8,b'EPSPONG 1')
            self.port.write(b'INFO\n')
            self.info=read_line(self.port,time.monotonic()+5,b'EPSINFO 1 ').decode()
            if 'ready=1' not in self.info:raise RuntimeError(self.info+' — enable PSRAM/check camera and reset')
        except:
            self.close();raise
    def set_orientation(self,orientation):
        if orientation not in ORIENTATIONS:raise ValueError('Unknown camera orientation')
        self.orientation=orientation
    def _read_frame(self,command,timeout):
        # Apply the same host transform exactly once, including a firmware
        # stale-resolution retry. Incoming JPEG dimensions/CRC are verified first.
        orientation=getattr(self,'orientation',DEFAULT_ORIENTATION)
        try:im=frame_from_port(self.port,timeout=timeout,command=command)
        except RuntimeError as e:
            if str(e)!='EPSERR stale_resolution_frame':raise
            im=frame_from_port(self.port,timeout=timeout,command=command)
        return orient_frame(im,orientation)
    def capture(self,high=False):
        if high and not self.modern:raise RuntimeError('Upload included camera firmware for 5 MP snapshots.')
        return self._read_frame('CAP5' if high else 'CAP',30)
    def preview_frame(self):
        return self._read_frame('PREV' if self.modern else 'CAP',15)
    @property
    def modern(self):return any(f'protocol={n}' in self.info for n in (2,3,4))
    @property
    def continuous(self):return any(f'protocol={n}' in self.info for n in (3,4))
    @property
    def fast_focus(self):return 'protocol=4' in self.info
    def focus_start(self):
        if not self.fast_focus:return self.focus()
        self.port.write(b'AFSTART\n')
        return read_line(self.port,time.monotonic()+45,b'EPSFOCUS 1 ').decode()
    def focus_status(self):
        if not self.continuous:raise RuntimeError('Continuous focus not available')
        self.port.write(b'AFSTATUS\n')
        return read_line(self.port,time.monotonic()+5,b'EPSFOCUS 1 ').decode()
    def focus(self):
        if not self.modern:raise RuntimeError('Upload the included camera firmware to enable OV5640 autofocus.')
        self.port.write(b'AFON\n' if self.continuous else b'AF\n')
        return read_line(self.port,time.monotonic()+45,b'EPSFOCUS 1 ').decode()
    def focus_off(self):
        if not self.continuous:raise RuntimeError('Upload included camera firmware for autofocus on/off')
        self.port.write(b'AFOFF\n')
        return read_line(self.port,time.monotonic()+10,b'EPSFOCUS 1 ').decode()
    def controls(self):return controls_from_port(self.port)
    def set_control(self,key,value):return set_control_on_port(self.port,key,value)
    def close(self):self.port.close()
def list_ports():
    try:
        from serial.tools.list_ports import comports
        return [p.device for p in comports()]
    except ImportError:return []
def open_image(path):
    with Image.open(path) as im:
        if im.width*im.height>30_000_000:raise ValueError('Image too large for this tool')
        im=ImageOps.exif_transpose(im);im.load();return im.convert('RGB')
