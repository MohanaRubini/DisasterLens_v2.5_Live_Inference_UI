from pathlib import Path
from roof import Roof
import torch,numpy as np,joblib
from functools import lru_cache
from refit import inputs
root=Path(__file__).resolve().parent
@lru_cache
def roofnet():
    net=Roof()
    net.load_state_dict(torch.load(root/'roof.pt',weights_only=True,map_location='cpu'))
    return net.eval().to(memory_format=torch.channels_last)
@lru_cache
def trees(tag):
    return joblib.load(root/(tag+'.joblib'))
@torch.inference_mode()
def roofprob(z):
    x=torch.from_numpy(z).permute(0,3,1,2)
    preds=[]
    for i in range(4):
        t=torch.rot90(x,i,(2,3))
        preds.append(torch.cat([roofnet()(b.contiguous(memory_format=torch.channels_last)).softmax(1) for b in t.split(96)]))
    return torch.stack(preds).mean(0).numpy()
