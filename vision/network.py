import torch
from torch import nn
import torch.nn.functional as F

def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1=block(9,16)
        self.enc2=block(16,32)
        self.enc3=block(32,64)
        self.center=block(64,96)
        self.dec3=block(160,64)
        self.dec2=block(96,32)
        self.dec1=block(48,16)
        self.output=nn.Conv2d(16,5,1)
    def forward(self,pair):
        x=pair.float()/127.5-1
        def up(x,y): return torch.cat([F.interpolate(x,scale_factor=2),y],1)
        a=self.enc1(torch.cat((x,abs(x[:,:3]-x[:,3:])),1))
        b=self.enc2(F.max_pool2d(a,2))
        c=self.enc3(F.max_pool2d(b,2))
        d=self.center(F.max_pool2d(c,2))
        return self.output(self.dec1(up(self.dec2(up(self.dec3(up(d,c)),b)),a)))
