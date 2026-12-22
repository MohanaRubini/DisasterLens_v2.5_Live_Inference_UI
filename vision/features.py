from network import *
import numpy as np,cv2
@torch.inference_mode()
def features(net,a,b,polys):
    x=np.concatenate([cv2.resize(i,(512,512),interpolation=cv2.INTER_AREA) for i in (a,b)],2)
    maps=[]
    def grab(mod,args,out):maps.append(out)
    hooks=[layer.register_forward_hook(grab) for layer in (net.dec1,net.dec3)]
    scores=net(torch.from_numpy(x).permute(2,0,1)[None]).softmax(1)[0].numpy().transpose(1,2,0)
    for h in hooks:h.remove()
    deep,shallow=[t[0].numpy().transpose(1,2,0) for t in maps]
    aa,bb=x[:,:,:3].astype('float32'),x[:,:,3:].astype('float32')
    g1,g2=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY) for i in (aa,bb)]
    edges=[cv2.magnitude(cv2.Sobel(g,-1,1,0),cv2.Sobel(g,-1,0,1)) for g in (g1,g2)]
    m=np.dstack((scores,aa,bb,abs(aa-bb),*edges,abs(edges[0]-edges[1]),shallow))
    context=cv2.resize(m[:,:,:17],(32,32),interpolation=cv2.INTER_AREA)
    scene=np.r_[scores.mean((0,1)),context.mean((0,1)),context.std((0,1))]
    rows=[]
    for p in polys:
        q=p//2
        x0,y0,w,h=cv2.boundingRect(q)
        mask=np.zeros((h,w),np.uint8)
        cv2.fillPoly(mask,[q-[x0,y0]],1)
        i,j=np.where(mask)
        i+=y0;j+=x0
        v=m[i,j]
        local=context[max(0,y0//16-2):(y0+h)//16+3,max(0,x0//16-2):(x0+w)//16+3]
        rows.append(np.concatenate((v.mean(0),v.std(0),v[:,:5].max(0),deep[i//4,j//4].mean(0),local.mean((0,1)),scene,[len(i)])))
    return np.asarray(rows,dtype='float32')
