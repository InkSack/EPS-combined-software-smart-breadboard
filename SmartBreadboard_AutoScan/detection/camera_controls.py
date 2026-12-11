"""Non-modal USB camera tuning. All serial operations go through App.work."""
import time
import tkinter as tk
from tkinter import ttk
from camera import CONTROL_RANGES,ControlRejected

WB_MODES=('Auto','Sunny','Cloudy','Office','Home')
LABELS={'brightness':'Brightness','contrast':'Contrast','saturation':'Saturation',
        'sharpness':'Sharpness','awb':'Auto white balance','awb_gain':'White balance gain',
        'wb_mode':'White balance preset','aec':'Auto exposure','ae_level':'Exposure compensation',
        'aec_value':'Manual exposure (sensor units)','agc':'Auto gain','agc_gain':'Manual gain (sensor units)'}
AUTO_DEFAULT={'brightness':0,'contrast':0,'saturation':0,'sharpness':0,
              'awb':1,'awb_gain':1,'wb_mode':0,'aec':1,'ae_level':0,'agc':1}
LABELS.update({'denoise':'Noise reduction','lenc':'Lens correction','raw_gma':'Gamma correction','bpc':'Black pixel correction','wpc':'White pixel correction','hmirror':'Sensor mirror H (advanced)','vflip':'Sensor flip V (advanced)','jpeg_quality':'Snapshot JPEG (lower = finer)','preview_quality':'Preview JPEG (lower = finer)'})
TOGGLES={'awb','awb_gain','aec','agc','lenc','raw_gma','bpc','wpc','hmirror','vflip'}

def slider_values(values):
    # Clamp only the displayed starting point, never silently write a setting.
    clipped={k:min(CONTROL_RANGES[k][1],max(CONTROL_RANGES[k][0],v)) for k,v in values.items()}
    notes=[f'{k} reports {v} (slider limit {clipped[k]})' for k,v in values.items() if v!=clipped[k]]
    return clipped,notes

def apply_controls(camera,changes):
    """A rejected sensor setting need not break a valid serial connection."""
    warnings=[]
    for key in CONTROL_RANGES:
        if key not in changes:continue
        try:
            actual=camera.set_control(key,changes[key])
            if actual!=changes[key]:warnings.append(f'{key}: sensor returned {actual}')
        except ControlRejected as e:warnings.append(str(e))
    # Read back all statuses, since auto/manual settings can interact.
    return camera.controls(),warnings,(camera.preview_frame() if hasattr(camera,"preview_frame") else camera.capture())

class CameraControls:
    def __init__(self,app):
        self.app=app;self.camera=app.camera
        self.window=tk.Toplevel(app.root);self.window.title('XIAO | Live camera controls')
        self.window.resizable(True,True);self.window.protocol('WM_DELETE_WINDOW',self.close)
        self.window.geometry('510x720');self.window.minsize(450,480)
        self.status=tk.StringVar(value='Waiting for camera settings…')
        self.closed=False;self.initialized=False;self.running=False;self.failed=False
        self.syncing=False;self.last_edit=0.;self.actual={};self.vars={};self.widgets={}
        body=ttk.Frame(self.window,padding=12);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Live sensor tuning',font=('Segoe UI',15,'bold')).pack(anchor='w')
        ttk.Label(body,text='Changes go directly to the ESP32 over USB. The image refreshes after the camera accepts the settings.',wraplength=430).pack(anchor='w',pady=(4,8))
        tabs=ttk.Notebook(body);tabs.pack(fill='both',expand=True)
        for title, keys in (
            ('Image appearance',('brightness','contrast','saturation','sharpness')),
            ('White balance',('awb','awb_gain','wb_mode')),
            ('Exposure and gain',('aec','ae_level','aec_value','agc','agc_gain')),
            ('Optics & JPEG',('denoise','lenc','raw_gma','bpc','wpc','hmirror','vflip','jpeg_quality','preview_quality'))):
            frame=ttk.Frame(tabs,padding=10);tabs.add(frame,text=title)
            frame.columnconfigure(1,weight=1)
            for row,key in enumerate(keys):
                lo,hi=CONTROL_RANGES[key];var=tk.IntVar(value=lo);self.vars[key]=var
                ttk.Label(frame,text=LABELS[key]).grid(row=row,column=0,sticky='w',padx=(2,8))
                if key in TOGGLES:
                    widget=ttk.Checkbutton(frame,variable=var,text='On')
                elif key=='wb_mode':
                    self.wb_display=tk.StringVar(value=WB_MODES[0])
                    widget=ttk.Combobox(frame,textvariable=self.wb_display,state='readonly',values=WB_MODES,width=12)
                    widget.bind('<<ComboboxSelected>>',lambda e,v=var:v.set(WB_MODES.index(self.wb_display.get())))
                else:
                    widget=tk.Scale(frame,variable=var,from_=lo,to=hi,resolution=1,
                                    orient='horizontal',showvalue=True,length=145,highlightthickness=0)
                widget.grid(row=row,column=1,sticky='ew');self.widgets[key]=widget
                var.trace_add('write',self.edited)
        presets=ttk.Frame(body);presets.pack(fill='x')
        for label,changes in [('Balanced',{'brightness':0,'contrast':0,'saturation':0,'sharpness':0,'ae_level':0,'aec':1,'awb':1,'agc':1}),('Glare',{'aec':1,'ae_level':-1,'brightness':-1}),('Dim light',{'aec':1,'agc':1,'ae_level':1,'brightness':0})]:
            ttk.Button(presets,text=label,command=lambda c=changes:self.preset(c)).pack(side='left',padx=3)
        self.reset=ttk.Button(body,text='Restore neutral automatic settings',command=self.reset_auto);self.reset.pack(fill='x',pady=(6,3))
        ttk.Label(body,textvariable=self.status,wraplength=430,justify='left').pack(anchor='w',pady=4)
        ttk.Label(body,text='After tuning, capture and scan the populated board. No empty baseline required. Settings are not saved to flash.',wraplength=430).pack(anchor='w',pady=(4,0))
        self.update_enabled();self.window.after(50,self.tick)
    def active(self):return not self.closed and not self.failed and self.app.camera is self.camera
    def desired(self):return {k:v.get() for k,v in self.vars.items() if k in self.actual}
    def pending(self):
        return self.active() and (not self.initialized or self.running or self.desired()!=self.actual)
    def update_enabled(self):
        enabled=self.active() and self.initialized
        for k,w in self.widgets.items():
            on=enabled and k in self.actual and not (k=='aec_value' and self.vars['aec'].get()) and not (k=='agc_gain' and self.vars['agc'].get()) and not (k=='ae_level' and not self.vars['aec'].get()) and not (k=='wb_mode' and not self.vars['awb_gain'].get())
            w.configure(state=('readonly' if k=='wb_mode' else 'normal') if on else 'disabled')
        self.reset.configure(state='normal' if enabled else 'disabled')
    def edited(self,*_):
        if self.syncing or not self.active() or not self.initialized:return
        self.last_edit=time.monotonic();self.status.set('Settings queued…');self.update_enabled()
    def preset(self,changes):
        if self.initialized:
            for k,v in changes.items():
                if k in self.actual:self.vars[k].set(v)
    def reset_auto(self):
        if not self.initialized:return
        for k,v in AUTO_DEFAULT.items():self.vars[k].set(v)
        self.wb_display.set(WB_MODES[0])
    def sync(self,values):
        self.syncing=True
        try:
            for k,v in values.items():self.vars[k].set(v)
            self.wb_display.set(WB_MODES[self.vars['wb_mode'].get()])
        finally:self.syncing=False
        self.update_enabled()
    def tick(self):
        if not self.active():return
        if not self.app.busy and not self.running:
            if not self.initialized:
                self.running=True
                self.app.work(self.camera.controls,self.initial,self.error)
            elif self.desired()!=self.actual and time.monotonic()-self.last_edit>=.25:
                sent=self.desired()
                changes={k:v for k,v in sent.items() if self.actual[k]!=v}
                self.running=True
                self.status.set('Applying sensor settings and refreshing image…')
                # Image changes invalidate all previous baseline comparisons.
                self.app.invalidate_camera_baseline()
                if {'hmirror','vflip'}.intersection(changes) and hasattr(self.app,'board_reference'):
                    self.app.board_reference=None
                    self.app.clear_results()
                self.app.work(lambda:apply_controls(self.camera,changes),lambda result:self.applied(sent,result),self.error)
        if self.active():self.window.after(100,self.tick)
    def initial(self,values):
        self.running=False
        if not self.active():return
        self.actual,notes=slider_values(values);self.initialized=True;self.sync(self.actual)
        self.status.set('Connected. Sliders apply automatically.'+(' / '+ '; '.join(notes) if notes else ''))
        self.app.start_preview()
    def applied(self,sent,result):
        self.running=False
        values,warnings,im=result
        if self.app.camera is self.camera:
            self.app.loaded(im);self.app.status.set('Camera settings applied/read back. Capture & Scan when ready.')
        if not self.active():return
        # A user can keep moving a slider while a USB command is in flight.
        # Preserve that newer desired value, rather than overwriting it.
        now=self.desired();self.actual,notes=slider_values(values);warnings+=notes
        self.sync({k:self.actual[k] for k in self.actual if now[k]==sent[k]})
        self.status.set((' / '.join(warnings)+' | ' if warnings else '')+
                        ('More settings queued…' if self.desired()!=self.actual else 'Image refreshed. Sensor settings read back.'))
    def error(self,msg):
        self.running=False
        if self.app.camera is self.camera:
            self.app.stop_preview()
            if self.initialized:
                self.app.frame=None;self.app.draw()
            self.app.status.set(msg)
        if self.closed:return
        self.failed=True;self.update_enabled();self.status.set(msg+' Close this panel and reconnect if necessary.')
    def close(self):
        # Applied/in-flight commands finish normally. Unsent edits are cancelled.
        self.closed=True;self.window.destroy()
        if self.app.controls_panel is self:self.app.controls_panel=None
