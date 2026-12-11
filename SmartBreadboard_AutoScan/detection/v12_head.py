"""Additional supervised crop classifier and conditional lookalike specialists."""
import numpy as np
from neural import softmax

def combine(old,obj,z,f):
    p=.45*old+.55*softmax(z@f['weights'].T+f['bias'])
    for k in range(2):
        ids=f['special_ids'+str(k)]
        sub=p[:,ids];mass=sub.sum(1,keepdims=True)
        top=np.argsort(p,axis=1)[:,-2:]
        mask=np.isin(top,ids).all(axis=1)&(mass[:,0]>.60)
        sp=softmax(z@f['special_w'+str(k)].T+f['special_b'+str(k)])
        p[np.ix_(mask,ids)]=(.65*sub+.35*mass*sp)[mask]
    o=1/(1+np.exp(-np.clip(z@f['object_weights'].reshape(-1)+f['object_bias'],-40,40)))
    return p,.65*obj+.35*o.reshape(-1)
