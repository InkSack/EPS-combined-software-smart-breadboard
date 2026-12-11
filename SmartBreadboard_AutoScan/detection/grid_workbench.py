"""V15 numbered-grid workbench, usable without neural model or ESP32."""
import tkinter as tk
from tkinter import ttk,messagebox,filedialog,simpledialog
import threading,queue,json
from pathlib import Path
from PIL import Image,ImageTk,ImageOps
import numpy as np
from board_registration import Profile,PROFILES,register,from_anchors,from_named_anchors,overlay,project,suggest_profile
ROOT=Path(__file__).resolve().parent

class GridWorkbench:
    def __init__(self,root,im=None,observed=None,regions=None,registration=None):
        self.on_confirm=None;self.on_pins_open=None;self.pins_window=None
        self.root=root;root.title('EPS Smart Breadboard V16.2 | Numbered grid and pins');root.geometry('1200x790');root.minsize(850,570)
        self.image=None;self.original=None;self.observed=observed;self.result=None;self.annotated=None;self.anchors=[];self.anchor_mode=False;self.busy=False;self.q=queue.Queue();self.lens=None;self.marker=None
        self.anchor_labels=[];self.anchor_profile=None;self.pin_regions=[]
        self.profile=tk.StringVar(value='400 / 30 columns');self.columns=tk.StringVar(value='30');self.gap=tk.StringVar(value='3');self.status=tk.StringVar(value='Open a full, sharp populated breadboard photo. No empty baseline required.')
        self.inspect=tk.StringVar(value='Click a fitted hole to inspect its coordinates and evidence.')
        self.show_est=tk.BooleanVar(value=False);self.show_labels=tk.BooleanVar(value=True)
        header=ttk.Frame(root,padding=8);header.pack(fill='x')
        ttk.Label(header,text='V16.2  •  Terminal grid and pin mapping',font=('Segoe UI',17,'bold')).pack(side='left')
        ttk.Button(header,text='Open photo',command=self.open_photo).pack(side='right')
        ttk.Button(header,text='Map component pins',command=self.map_pins).pack(side='right',padx=5)
        a=ttk.Frame(root,padding=(8,3));a.pack(fill='x')
        ttk.Label(a,text='Board profile:').pack(side='left');cb=ttk.Combobox(a,textvariable=self.profile,values=[*PROFILES,'Custom'],state='readonly',width=22);cb.pack(side='left',padx=4);cb.bind('<<ComboboxSelected>>',self.profile_changed)
        ttk.Label(a,text='Numbered columns:').pack(side='left');ttk.Entry(a,textvariable=self.columns,width=5).pack(side='left',padx=3)
        ttk.Label(a,text='E–F spacing (pitches):').pack(side='left');ttk.Entry(a,textvariable=self.gap,width=5).pack(side='left',padx=3)
        self.fit_btn=ttk.Button(a,text='Automatic grid fit',command=self.auto);self.fit_btn.pack(side='left',padx=5)
        ttk.Button(a,text='4 named visible holes',command=self.begin_anchors).pack(side='left',padx=3)
        b=ttk.Frame(root,padding=(8,3));b.pack(fill='x')
        for label,fn in [('Reverse numbers',lambda:self.flip(True,False)),('Reverse letters',lambda:self.flip(False,True)),('Confirm printed numbering',self.confirm),('Export JSON & overlay',self.export),('Load lens calibration',self.load_lens),('Clear lens',self.clear_lens)]:
            ttk.Button(b,text=label,command=fn).pack(side='left',padx=3)
        c=ttk.Frame(root,padding=(8,3));c.pack(fill='x')
        for label,fn in [('Print tag sheet',self.tag_sheet),('Learn mounted tags',self.learn_tags),('Load tag calibration',self.load_tags),('Fit using tags',self.fit_tags),('Suggest profile',self.suggest)]:
            ttk.Button(c,text=label,command=fn).pack(side='left',padx=3)
        ttk.Checkbutton(c,text='Show estimated',variable=self.show_est,command=self.refresh).pack(side='left',padx=5);ttk.Checkbutton(c,text='Show labels',variable=self.show_labels,command=self.refresh).pack(side='left')
        ttk.Label(root,textvariable=self.status,padding=(10,5),foreground='#205a80',wraplength=1100).pack(fill='x')
        self.canvas=tk.Canvas(root,bg='#15222e',highlightthickness=0,cursor='crosshair');self.canvas.pack(fill='both',expand=True,padx=8,pady=4);self.canvas.bind('<Configure>',lambda e:self.draw());self.canvas.bind('<Button-1>',self.click)
        self.columns.trace_add('write',self.profile_edited);self.gap.trace_add('write',self.profile_edited)
        ttk.Label(root,text='Green circle = aperture candidate  |  Orange = estimated, unobserved  |  Blue square = rail candidate (no polarity/continuity)',padding=(8,3),wraplength=1100).pack(fill='x')
        ttk.Label(root,textvariable=self.inspect,padding=(8,5),wraplength=1100).pack(fill='x')
        root.after(60,self.poll)
        if im is not None:
            self.set_image(im,observed,regions,registration=registration)
            if self.result is None:root.after(150,self.suggest)
    def profile_edited(self,*args):
        if not self.busy:
            self.result=None;self.anchor_mode=False;self.anchors=[];self.refresh()
    def profile_changed(self,event=None):
        if self.profile.get() in PROFILES:
            p=PROFILES[self.profile.get()];self.columns.set(str(p.columns));self.gap.set(str(p.gap))
        if self.busy:return
        self.result=None;self.anchor_mode=False;self.anchors=[];self.refresh()
    def get_profile(self):
        return Profile(int(self.columns.get()),float(self.gap.get()),self.profile.get() if self.profile.get() in PROFILES and PROFILES[self.profile.get()].columns==int(self.columns.get()) and PROFILES[self.profile.get()].gap==float(self.gap.get()) else 'Custom terminal strip')
    def set_image(self,im,observed=None,regions=None,registration=None):
        original=im.copy().convert('RGB');current=original.copy()
        if self.lens:
            from lens_calibration import correct
            current=correct(original,self.lens);observed=None
        self.pin_regions=list(regions or []) if not self.lens else []
        if self.on_pins_open and self.pins_window is not None and self.pins_window.winfo_exists():self.pins_window.destroy()
        self.original=original;self.image=current;self.observed=observed;self.result=None;self.anchors=[];self.anchor_mode=False
        if registration is not None and registration.valid and registration.size==current.size and self.lens is None:
            import copy
            r=copy.deepcopy(registration);self.profile.set(r.profile.name);self.columns.set(str(r.profile.columns));self.gap.set(str(r.profile.gap));self.result=r
            self.describe()
        self.refresh()
    def open_photo(self):
        if self.busy:return
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Images','*.jpg *.jpeg *.png *.bmp *.webp'),('All files','*.*')])
        if path:
            try:
                self.set_image(ImageOps.exif_transpose(Image.open(path)))
                if self.marker:self.fit_tags()
                else:self.suggest()
            except Exception as e:messagebox.showerror('Open photo',str(e),parent=self.root)
    def work(self,fn):
        if self.busy or self.image is None:return
        self.busy=True;self.fit_btn.state(['disabled']);self.result=None;self.anchor_mode=False;self.refresh()
        def run():
            try:
                result=fn();result.export();self.q.put(('done',result))
            except Exception as e:self.q.put(('error',str(e)))
        threading.Thread(target=run,daemon=True).start()
    def poll(self):
        try:
            while True:
                kind,val=self.q.get_nowait()
                if kind=='progress':self.status.set(val);continue
                self.busy=False;self.fit_btn.state(['!disabled'])
                if kind=='done':
                    try:current=self.get_profile()
                    except Exception:current=None
                    if val.source=='Suggested profile':
                        if val.valid:
                            self.profile.set(val.profile.name);self.columns.set(str(val.profile.columns));self.gap.set(str(val.profile.gap))
                        self.result=val;self.refresh();self.describe()
                    elif current is None or (current.columns,current.gap)!=(val.profile.columns,val.profile.gap):
                        self.status.set('Profile changed during fit. Run Automatic grid fit again.')
                    else:self.result=val;self.refresh();self.describe()
                else:self.status.set('Grid fit stopped: '+val)
        except queue.Empty:pass
        if self.root.winfo_exists():self.root.after(70,self.poll)
    def auto(self):
        if self.image is None or self.busy:return
        try:p=self.get_profile()
        except Exception as e:messagebox.showerror('Profile',str(e),parent=self.root);return
        im=self.image.copy();obs=self.observed
        self.status.set('Finding apertures and checking perspective…')
        self.work(lambda:register(im,p,obs,lambda s:self.q.put(('progress',s))))
    def suggest(self):
        if self.image is None or self.busy:return
        im=self.image.copy();obs=self.observed;self.status.set('Comparing all three supported layouts…');self.work(lambda:suggest_profile(im,obs,lambda s:self.q.put(('progress',s))))
    def describe(self):
        r=self.result
        if not r:return
        if not r.valid:self.status.set(r.reason+' No coordinates exported.');return
        q=r.quality;rails=r.export()['rails'];self.status.set(f'{q["count"]}/{len(r.profile.points)} terminal candidate matches • median fit residual {q["median_error_pitch"]:.3f} pitch • {len(rails)} provisional rail row(s) • '+('Numbering confirmed.' if r.confirmed else 'PROVISIONAL: match A1/J1 and printed numbers, then confirm.'))
    def begin_anchors(self):
        if self.busy or self.image is None:return
        try:p=self.get_profile()
        except Exception as e:messagebox.showerror('Profile',str(e),parent=self.root);return
        labels=simpledialog.askstring('Four named visible holes','Enter four visible terminal hole labels, separated by commas. Pick holes spread across both banks and both ends. Default: the four terminal corners.\nIf a corner is covered, use a nearby known hole instead.',initialvalue=f'A1,A{p.columns},J{p.columns},J1',parent=self.root)
        if not labels:return
        labels=[x.strip().upper() for x in labels.split(',')]
        valid={p.label(k) for k in range(len(p.points))}
        if len(labels)!=4 or len(set(labels))!=4 or any(x not in valid for x in labels):messagebox.showerror('Anchors','Enter four unique valid terminal hole labels.',parent=self.root);return
        self.anchor_labels=labels;self.anchor_profile=p
        self.result=None;self.anchors=[];self.anchor_mode=True;self.refresh();self.status.set('Named anchors: click '+labels[0]+' (terminal hole centre).')
    def click(self,e):
        if self.image is None or self.busy:return
        x=(e.x-self.ox)/self.scale;y=(e.y-self.oy)/self.scale
        if not (0<=x<self.image.width and 0<=y<self.image.height):return
        if self.anchor_mode:
            self.anchors.append([x,y]);self.draw();p=self.anchor_profile
            if len(self.anchors)<4:self.status.set('Named anchors: click '+self.anchor_labels[len(self.anchors)]+' (hole centre).');return
            anchors=self.anchors.copy();self.anchor_mode=False;self.anchors=[];im=self.image.copy()
            self.status.set('Checking named anchors against independent visible aperture candidates…')
            labels=self.anchor_labels.copy();self.work(lambda:from_named_anchors(im,p,labels,anchors));return
        if self.result and self.result.valid:
            data=self.result.export();h=data['holes']+[dict(hole,id=None) for rail in data['rails'] for hole in rail['holes']]
            xy=np.array([z['image_xy'] for z in h]);dist=np.linalg.norm(xy-[x,y],axis=1);k=int(np.argmin(dist));z=h[k]
            terminal=np.array([q['image_xy'] for q in data['holes']]);pitch=float(np.median(np.linalg.norm(np.diff(terminal.reshape(10,self.result.profile.columns,2),axis=1),axis=2)))
            if dist[k]>.65*pitch:self.inspect.set('No mapped hole close to this point.');return
            self.inspect.set(f'{z["id"] or "Provisional "+z["provisional_id"]} • {z["status"]} • image ({z["image_xy"][0]:.1f}, {z["image_xy"][1]:.1f}) • no insertion/occupancy claim')
    def flip(self,x,y):
        if not self.busy and self.result and self.result.valid:self.result.flipped(x,y);self.refresh();self.describe()
    def confirm(self):
        if self.busy or not self.result or not self.result.valid:return
        if messagebox.askyesno('Confirm coordinate numbering','Have you checked the printed row letters and column numbers (including both ends) and the selected profile? Only confirm if all agree.',parent=self.root):
            self.result.confirmed=True;self.describe();self.refresh()
            if self.on_confirm:self.on_confirm(self)
    def refresh(self):
        self.annotated=overlay(self.image,self.result,self.show_labels.get(),self.show_est.get()) if self.image and self.result and self.result.valid else self.image
        self.draw()
    def draw(self):
        self.canvas.delete('all')
        if self.annotated is None:return
        w,h=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height());self.scale=min(w/self.annotated.width,h/self.annotated.height);ww,hh=max(1,round(self.annotated.width*self.scale)),max(1,round(self.annotated.height*self.scale))
        self.ox=(w-ww)/2;self.oy=(h-hh)/2;self.tkimg=ImageTk.PhotoImage(self.annotated.resize((ww,hh),Image.Resampling.LANCZOS));self.canvas.create_image(self.ox,self.oy,image=self.tkimg,anchor='nw')
        for i,(x,y) in enumerate(self.anchors):
            x=x*self.scale+self.ox;y=y*self.scale+self.oy;self.canvas.create_oval(x-5,y-5,x+5,y+5,outline='orange',width=2);self.canvas.create_text(x+14,y-10,text=str(i+1),fill='orange')
    def export(self):
        if self.busy or not self.result or not self.result.valid:messagebox.showinfo('Export','Fit a valid grid first.',parent=self.root);return
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('JSON','*.json')])
        if not path:return
        try:
            p=Path(path);data=self.result.export();data['lens_corrected']=self.lens is not None;p.write_text(json.dumps(data,indent=2),encoding='utf-8');overlay(self.image,self.result,True,True).save(p.with_suffix('.png'));self.status.set('Saved JSON and PNG. Unconfirmed IDs are provisional; no connectivity claimed.')
        except Exception as e:messagebox.showerror('Export',str(e),parent=self.root)
    def clear_lens(self):
        if self.busy:return
        self.lens=None;self.marker=None;self.result=None
        if self.original is not None:self.set_image(self.original);self.auto()
    def map_pins(self):
        if self.busy or not self.result or not self.result.valid or not self.result.confirmed:
            messagebox.showinfo('V16.2 pin mapping','Fit the grid and confirm printed numbering first.',parent=self.root);return
        from pin_workbench import PinWorkbench
        import copy
        if self.on_pins_open and self.pins_window is not None and self.pins_window.winfo_exists():
            self.pins_window.lift();return
        self.pins_window=tk.Toplevel(self.root)
        workbench=PinWorkbench(self.pins_window,self.image,copy.deepcopy(self.result),self.pin_regions)
        if self.on_pins_open:self.on_pins_open(self,workbench)
    def load_lens(self):
        if self.busy:return
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Lens JSON','*.json')])
        if path:
            try:
                from lens_calibration import correct
                cal=json.loads(Path(path).read_text());im=correct(self.original,cal) if self.original else None
                self.lens=cal;self.marker=None;self.result=None;self.image=im;self.observed=None;self.pin_regions=[];self.refresh()
                if im:self.auto()
            except Exception as e:messagebox.showerror('Lens calibration',str(e),parent=self.root)
    def tag_sheet(self):
        messagebox.showinfo('Mount tags',f'Print this included PNG, cut around each tag with a white margin, mount on the hole-entry plane at different corners.\n{ROOT / "calibration/V15_marker_sheet.png"}\nThen capture, confirm numbering, and learn tags.',parent=self.root)
    def learn_tags(self):
        if self.busy or not self.result:return
        try:
            from marker_calibration import learn
            cal=learn(self.image,self.result);path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Tag JSON','*.json')])
            if path:Path(path).write_text(json.dumps(cal,indent=2));self.marker=cal;self.status.set('Tag calibration saved. Keep tags fixed on the same board.')
        except Exception as e:messagebox.showerror('Learn tags',str(e),parent=self.root)
    def load_tags(self):
        if self.busy:return
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Tag JSON','*.json')])
        if path:
            try:self.marker=json.loads(Path(path).read_text());self.status.set('Tag calibration loaded. Capture/open photo, then Fit using tags.')
            except Exception as e:messagebox.showerror('Load tags',str(e),parent=self.root)
    def fit_tags(self):
        if self.busy or self.image is None:return
        if not self.marker:messagebox.showinfo('Tags','Learn or load a tag calibration first.',parent=self.root);return
        from marker_calibration import register_markers
        try:p=self.get_profile();im=self.image.copy();cal=self.marker
        except Exception as e:messagebox.showerror('Profile',str(e),parent=self.root);return
        self.status.set('Validating marker pose and aperture grid…');self.work(lambda:register_markers(im,p,cal))

if __name__=='__main__':
    root=tk.Tk();GridWorkbench(root);root.mainloop()
