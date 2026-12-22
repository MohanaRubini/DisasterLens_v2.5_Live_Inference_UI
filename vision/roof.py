import torch
from torch import nn
import torch.nn.functional as F

def conv(i,o,s=1):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class Roof(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(conv(10,24,2),conv(24,24),conv(24,48,2),conv(48,48),
            conv(48,80,2),conv(80,80),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.22),nn.Linear(80,4))
    def forward(self,x):
        x=x.float()/127.5-1
        if self.training:
            n=x.shape[0]
            a,b=x[:,:3],x[:,3:6]
            a=a+torch.randn(n,1,1,1)*.045
            b=b+torch.randn(n,1,1,1)*.045
            x=torch.cat([a,b,x[:,6:]],1)
        return self.net(torch.cat((x,abs(x[:,:3]-x[:,3:6])),dim=1))
if __name__=='__main__':
    import time,numpy as np
    from sklearn.metrics import f1_score
    import sys
    torch.set_num_threads(4)
    torch.manual_seed(701)
    rng=np.random.default_rng(701)
    full='--all' in sys.argv
    x=torch.from_numpy(np.load('patches.npy')).permute(0,3,1,2)
    db=np.load('embeddings.npz')
    y=torch.from_numpy(db['y']).long()
    val=np.where(db['g']%5==0)[0]
    pool=np.arange(len(y)) if full else np.where(db['g']%5!=0)[0]
    weights=np.bincount(y[pool])[y[pool]]**(-.82)
    net=Roof().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    n_epochs=15
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,epochs=n_epochs,steps_per_epoch=96,pct_start=.15)
    t=time.time()
    for epoch in range(n_epochs):
        net.train()
        ids=rng.choice(pool,size=(96,96),p=weights/weights.sum())
        losses=[]
        for ix in ids:
            z=x[ix]
            z=torch.rot90(z,int(rng.integers(4)),(2,3))
            if rng.random()<.5:z=z.flip(3)
            z=z.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(z),y[ix],label_smoothing=.025)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        net.eval()
        metric=''
        if not full and (epoch+1)%3==0:
            with torch.inference_mode():
                p=torch.cat([net(x[v]) for v in np.array_split(val,50)]).softmax(1).numpy()
                metric=f1_score(y[val],p.argmax(1),average=None).round(3)
                np.save('roofval.npy',p)
        print(epoch+1,round(np.mean(losses),4),metric,int(time.time()-t),flush=True)
        torch.save(net.state_dict(),'vision/roof.pt' if full else 'val.pt')
