import cv2,numpy as np
cv2.setNumThreads(1)
def describe(p):
    a,b=p[:,:,:3],p[:,:,3:6]
    fg=p[:,:,6]>0
    if not fg.any():fg[20,20]=True
    ring=~fg
    if not ring.any():ring=fg
    # normalized template correlation allows small misregistration
    def channels(x):
        gray=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('float32')
        luv=cv2.cvtColor(x,cv2.COLOR_BGR2Lab)
        hsv=cv2.cvtColor(x,cv2.COLOR_BGR2HSV)
        edge=cv2.magnitude(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))
        lap=abs(cv2.Laplacian(gray,-1))
        mean=cv2.blur(gray,(7,7))
        var=np.sqrt(np.maximum(0,cv2.blur(gray**2,(7,7))-mean**2))
        col=x.astype('float32')
        return np.dstack((gray,luv[:,:,1:],hsv[:,:,1],col[:,:,0]-col[:,:,2],edge,lap,var,abs(gray-mean),edge>120,gray>175,gray<55))
    u,v=channels(a),channels(b)
    ar=[]
    for mask in [fg,ring]:
        l=u[mask];r=v[mask]
        L,R=l.mean(0),r.mean(0)
        std0,std1=l.std(0),r.std(0)
        ar.extend([L,R,(R-L)/(abs(L)+abs(R)+1),std0,std1,(std1-std0)/(std0+std1+1),abs(l-r).mean(0),((l-L)*(r-R)).mean(0)/(std0*std1+.01)])
    for j in [0,4,5]:
        m=cv2.matchTemplate(v[:,:,j],u[8:32,8:32,j],cv2.TM_CCOEFF_NORMED)
        ar.append(np.array([m.max(),m[8,8],m[5:12,5:12].max()]))
    return np.concatenate(ar)
def textures(patches):
    return np.stack([describe(p) for p in patches]).astype('float32')
if __name__=='__main__':
    x=np.load('patches.npy',mmap_mode='r')
    np.save('tex.npy',textures(x))
