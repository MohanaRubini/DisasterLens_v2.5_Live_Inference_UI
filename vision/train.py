from network import *
from data import *
import time,random
torch.manual_seed(44)
torch.set_num_threads(5)
rng=np.random.default_rng(44)
model=UNet().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(model.parameters(),lr=.002)
def patches(k):
    a,b,m=load(k)
    pair=np.concatenate([cv2.resize(i,(512,512),interpolation=cv2.INTER_AREA) for i in (a,b)],2)
    mask=m[::2,::2]
    available=[i for i in range(1,5) if (mask==i).any()]
    for j in range(4):
        if j<len(available) or available and j<3:
            ys,xs=np.where(mask==available[j%len(available)])
            n=rng.integers(len(xs))
            x,y=np.clip([xs[n],ys[n]]-rng.integers(24,72,2),0,416)
        else:x,y=rng.integers(0,417,2)
        yield np.dstack((pair[y:y+96,x:x+96],mask[y:y+96,x:x+96])).copy()
cache={}
start=time.time()
while len(cache)<400:
    for k in keys('train'):
        if k not in cache:cache[k]=list(patches(k))
    print('loaded',len(cache),flush=True)
    if len(cache)<400:time.sleep(6)
train=torch.from_numpy(np.stack([p for k in sorted(cache) for p in cache[k]]))
del cache
hist=torch.bincount(train[:,:,:,6].reshape(-1).long(),minlength=256)[:5]
print('class pixels',hist)
weights=(hist[1]/hist.float()).pow(.55)
weights[0]=.12
lossfn=nn.CrossEntropyLoss(weight=weights,ignore_index=255)
for epoch in range(12):
    if epoch in [7,10]:
        for group in opt.param_groups:group['lr']*=.35
    model.train()
    losses=[]
    for batch in torch.randperm(len(train)).split(24):
        v=train[batch]
        v=torch.rot90(v,int(rng.integers(4)),(1,2))
        if rng.random()<.5:v=v.flip(2)
        x=v[:,:,:,:6].permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
        y=v[:,:,:,6].long()
        opt.zero_grad(set_to_none=True)
        loss=lossfn(model(x),y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print('epoch',epoch+1,'loss',round(np.mean(losses),4),'elapsed',int(time.time()-start),flush=True)
    torch.save(model.state_dict(),'vision/unet.pt.tmp')
    Path('vision/unet.pt.tmp').replace('vision/unet.pt')
