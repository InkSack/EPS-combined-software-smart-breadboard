"""Local component-recognition backend; no image or prediction persistence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_NAME = "circuitcoach-yolo26n.onnx"
MODEL_PAGE = "https://huggingface.co/JatheelMHD/circuitcoach-yolo26n"
# Class IDs from the published CircuitCoach detector, used only if metadata is absent.
CLASS_NAMES = (
    "1-5-Volt-Battery", "3-3-Volt-Battery", "7-Segment-Display", "9-Volt-Battery",
    "Arduino-Mega", "Arduino-Nano", "Arduino-Uno", "BJT-Transistor",
    "Bluetooth-Module", "Breadboard", "Bridge-Rectifier", "Buck-Converter",
    "Buzzer", "Capacitor-10mf", "Capacitor-470mf", "DC-Motor", "Diode",
    "ESP32", "ESP32-CAM", "FT-232-USB-Serial-Module", "Film-Capacitor",
    "Fuse", "Fuse-Base", "GSM-Module", "Gas-Sensor", "Heat-Sink",
    "High-Voltage-Ceramic-Capacitor", "Humidity-Sensor", "IC-Base-14-Pin",
    "IC-Base-28-Pin", "IC-Chip", "IGBT", "IR-Sensor", "Inductor",
    "Keypad", "LCD-Display", "LDR-Sensor", "LED-Light",
    "Low-Voltage-Ceramic-Capacitor", "MLC-Capacitor", "MOSFET",
    "Motion-Sensor", "Motor-Driver", "NTC-Thermistor", "OLED-Display",
    "Pin-Header", "Push-Switch", "RFID-Scanner", "Raindrops-Module",
    "Relay-Module", "Resistor", "Rocker-Switch", "Servo-Motor",
    "Soil-Moisture-Sensor", "Sonar-Sensor", "TCRT5000", "Tact-Switch",
    "Taper-Potentiometer", "Trimmer-Potentiometer", "Water-Sensor", "Zener-Diode",
)

# Group similar visual subtypes, without claiming an exact value or polarity.
def display_class(name: str) -> str:
    n = name.casefold()
    if "capacitor" in n:
        return "Capacitor"
    if n == "led-light":
        return "LED"
    if n == "ic-chip":
        return "IC"
    if n == "bjt-transistor":
        return "BJT transistor"
    return name.replace("-", " ")

@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    scale: float
    left: int
    top: int

@dataclass(frozen=True)
class Detection:
    label: str
    raw_label: str
    confidence: float
    box: tuple[int, int, int, int]

def prepare(image: Image.Image, size: int = 640):
    """RGB float32 NCHW, letterboxed with value 114."""
    image = image.convert("RGB")
    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError("Empty image")
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    data = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)
    return data, Geometry(w, h, scale, left, top)

def decode(output, geometry: Geometry, names=CLASS_NAMES, confidence=.4):
    """Decode the documented embedded-NMS output [1,N,6] in model pixels."""
    result = np.asarray(output)
    if result.ndim != 3 or result.shape[0] != 1 or result.shape[2] != 6:
        raise ValueError(f"Expected embedded-NMS output [1,N,6], got {result.shape}")
    g = geometry
    detections = []
    for row in result[0]:
        if not np.isfinite(row).all():
            continue
        x1, y1, x2, y2, score, cls = map(float, row)
        if score < confidence or score > 1 or cls < 0:
            continue
        c = int(round(cls))
        if abs(c - cls) > .01 or c >= len(names):
            continue
        x1 = round(max(0, min(g.width - 1, (x1 - g.left) / g.scale)))
        x2 = round(max(0, min(g.width - 1, (x2 - g.left) / g.scale)))
        y1 = round(max(0, min(g.height - 1, (y1 - g.top) / g.scale)))
        y2 = round(max(0, min(g.height - 1, (y2 - g.top) / g.scale)))
        if x2 <= x1 or y2 <= y1:
            continue
        raw = names[c]
        detections.append(Detection(display_class(raw), raw, score, (x1, y1, x2, y2)))
    return sorted(detections, key=lambda d: d.confidence, reverse=True)

class Locator:
    def __init__(self,path,session_factory=None):
        if session_factory is None:
            from neural import CPUModel
            session_factory=CPUModel
        self.session=session_factory(path)
    def predict(self,image,confidence=.30):
        data,geometry=prepare(image)
        return decode(self.session.run(data),geometry,confidence=confidence)
