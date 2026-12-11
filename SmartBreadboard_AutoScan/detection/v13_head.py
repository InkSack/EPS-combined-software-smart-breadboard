"""V13 context adaptation: supervised classifier and board-background rejection."""
import numpy as np
from neural import softmax
def combine(old,obj,z,h):
    new=softmax(z@h['weights'].T+h['bias'])
    p=.65*old+.35*new
    o=1/(1+np.exp(-np.clip(z@h['object_weights'].reshape(-1)+h['object_bias'],-40,40)))
    return p,.60*obj+.40*o.reshape(-1)
