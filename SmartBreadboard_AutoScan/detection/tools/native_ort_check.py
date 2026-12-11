"""Linux verification helper for installed ORT 1.21 shared library.
Not used on Windows or shipped as runtime dependency. C API v1, CPU only.
"""
import ctypes as c
import numpy as np
from pathlib import Path
P=c.c_void_p;S=c.c_size_t;I=c.c_int;B=c.c_char_p;L=c.c_int64
dll=c.CDLL('libonnxruntime.so.1.21')
dll.OrtGetApiBase.restype=c.POINTER(P)
api=c.CFUNCTYPE(c.POINTER(P),c.c_uint32)(dll.OrtGetApiBase()[0])(1)
def f(i,restype,*args):return c.CFUNCTYPE(restype,*args)(api[i])
def check(s):
    if s:
        msg=f(2,B,P)(s).decode(errors='replace');f(93,None,P)(s);raise RuntimeError(msg)
def call(i,args,*values):check(f(i,P,*args)(*values))
def out(i,args,*values):
    p=P();call(i,(*args,c.POINTER(P)),*values,c.byref(p));return p
class Session:
    def __init__(self,path):
        self.env=out(3,(I,B),3,b'eps-validation')
        call(6,(P,),self.env) # DisableTelemetryEvents
        self.opts=out(10,())
        call(24,(P,I),self.opts,3);call(25,(P,I),self.opts,1)
        self.s=out(7,(P,B,P),self.env,str(Path(path).resolve()).encode(),self.opts)
        self.mem=out(69,(I,I),1,0)
        self.alloc=out(78,())
        self.input=self.name(36);self.output=self.name(37)
    def name(self,i):
        a=out(i,(P,S,P),self.s,0,self.alloc)
        try:return c.string_at(a)
        finally:call(76,(P,P),self.alloc,a)
    def run(self,x):
        x=np.ascontiguousarray(x,dtype=np.float32)
        shape=(L*x.ndim)(*x.shape)
        v=out(49,(P,P,S,c.POINTER(L),S,I),self.mem,x.ctypes.data,x.nbytes,shape,x.ndim,1)
        ov=P()
        try:
            call(9,(P,P,c.POINTER(B),c.POINTER(P),S,c.POINTER(B),S,c.POINTER(P)),self.s,None,(B*1)(self.input),(P*1)(v),1,(B*1)(self.output),1,c.byref(ov))
            info=out(65,(P,),ov)
            try:
                n=S();call(61,(P,c.POINTER(S)),info,c.byref(n))
                dims=(L*n.value)();call(62,(P,c.POINTER(L),S),info,dims,n.value)
                dtype=I();call(60,(P,c.POINTER(I)),info,c.byref(dtype))
                if dtype.value!=1:raise ValueError('expected float32 output')
                data=out(51,(P,),ov)
                a=np.ctypeslib.as_array(c.cast(data,c.POINTER(c.c_float)),shape=(int(np.prod(dims[:])),))
                return a.copy().reshape(tuple(dims))
            finally:f(99,None,P)(info)
        finally:
            if ov:f(96,None,P)(ov)
            f(96,None,P)(v)
    def close(self):
        for i,p in [(94,self.mem),(95,self.s),(100,self.opts),(92,self.env)]:f(i,None,P)(p)
