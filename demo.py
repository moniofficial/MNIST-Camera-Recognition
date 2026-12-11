import argparse,time,cv2,numpy as np

def preprocess(frame,t=128):
    f=cv2.resize(frame,(320,240)).astype(np.uint32)
    g=(29*f[:,:,0]+150*f[:,:,1]+77*f[:,:,2])>>8
    mask=(g<t).astype(np.uint8)*255
    ys,xs=np.where(mask); out=np.zeros((28,28),np.uint8)
    if not len(xs): return out
    x,y=xs.min(),ys.min(); w,h=xs.max()-x+1,ys.max()-y+1;m=max(w,h)
    dw,dh=max(1,(20*w+m//2)//m),max(1,(20*h+m//2)//m)
    ox,oy=(28-dw)//2,(28-dh)//2
    out[oy:oy+dh,ox:ox+dw]=mask[y+np.arange(dh)[:,None]*h//dh,x+np.arange(dw)*w//dw]
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--image');p.add_argument('--camera',type=int,default=0);p.add_argument('--threshold',type=int,default=128);a=p.parse_args()
    z=np.load('weights.npz'); cap=None if a.image else cv2.VideoCapture(a.camera)
    try:
        while True:
            start=time.perf_counter()
            if a.image: frame=cv2.imread(a.image);ok=frame is not None
            else: ok,frame=cap.read()
            if not ok: raise RuntimeError('Brak obrazu')
            digit=preprocess(frame,a.threshold); logits=np.maximum(0,digit.ravel().astype(np.float32)/255@z['w1']+z['b1'])@z['w2']+z['b2']; pred=int(logits.argmax()) if digit.any() else None
            ms=(time.perf_counter()-start)*1000; print(f'Cyfra: {pred}; czas od odczytu: {ms:.2f} ms')
            cv2.imshow('MNIST',cv2.resize(digit,(280,280),interpolation=cv2.INTER_NEAREST));cv2.imshow('Kamera',frame)
            if cv2.waitKey(0 if a.image else 1)&255==ord('q') or a.image: break
    finally:
        if cap: cap.release()
        cv2.destroyAllWindows()
if __name__=='__main__':main()
