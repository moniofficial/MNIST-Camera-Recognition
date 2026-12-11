import argparse, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np


def preprocess(roi, mode='otsu', clahe=True, morph=True):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    if mode == 'adaptive':
        mask = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,9)
    else:
        _,mask = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    if morph:
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    H,W = mask.shape
    candidates=[]
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        # Require a central, digit-sized, isolated ink component.
        if area < max(30,H*W*.0015) or area > H*W*.30 or h < H*.18 or h > H*.80: continue
        if w < W*.025 or w > W*.75 or not .10 <= w/h <= 1.35: continue
        pad=max(3,int(min(H,W)*.04))
        if x<pad or y<pad or x+w>W-pad or y+h>H-pad: continue
        cx,cy=centers[i]
        if abs(cx-W/2)>W*.19 or abs(cy-H/2)>H*.19: continue
        if not .09 <= area/(w*h) <= .85: continue
        dist=((cx-W/2)/W)**2+((cy-H/2)/H)**2
        candidates.append((1/(1+100*dist),i))
    out=np.zeros((28,28),np.uint8)
    if not candidates: return out,mask,None
    i=max(candidates)[1]
    x,y,w,h,_=stats[i]
    crop=(labels[y:y+h,x:x+w]==i).astype(np.uint8)*255
    scale=20/max(w,h)
    dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
    digit=cv2.resize(crop,(dw,dh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    out[(28-dh)//2:(28-dh)//2+dh,(28-dw)//2:(28-dw)//2+dw]=digit
    m=cv2.moments(out)
    if m['m00']:
        dx,dy=round(13.5-m['m10']/m['m00']),round(13.5-m['m01']/m['m00'])
        # Avoid clipping the digit during center-of-mass alignment.
        xx,yy,ww,hh=cv2.boundingRect(out)
        dx=int(np.clip(dx,-xx,28-xx-ww)); dy=int(np.clip(dy,-yy,28-yy-hh))
        out=cv2.warpAffine(out,np.float32([[1,0,dx],[0,1,dy]]),(28,28))
    return out,mask,(x,y,w,h)


def predict(digit,weights):
    w1,b1,w2,b2=weights
    x=digit.ravel().astype(np.float32)/255
    z=np.maximum(0,x@w1+b1)@w2+b2
    p=np.exp(z-z.max()); return p/p.sum()


def auto_predict(roi, weights):
    variants = [('otsu',False,False), ('otsu',True,False),
                ('otsu',True,True), ('adaptive',True,False),
                ('adaptive',True,True)]
    results=[]
    for mode,c,m in variants:
        digit,mask,bbox=preprocess(roi,mode,c,m)
        if bbox is None: continue
        prob=predict(digit,weights)
        results.append((prob,digit,mask,bbox,mode+(' CLAHE' if c else '')+(' close' if m else '')))
    if not results: return None
    # Keep only variants that locate the same physical object (IoU >= 0.5).
    def iou(a,b):
        x,y,w,h=a; X,Y,W,H=b
        inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
        return inter/(w*h+W*H-inter)
    groups=[[q for q in results if iou(r[3],q[3])>=.5] for r in results]
    results=max(groups,key=len)
    if len(results)<3: return None
    avg=np.mean([r[0] for r in results],axis=0)
    cls=int(avg.argmax())
    votes=sum(int(r[0].argmax())==cls for r in results)
    best=max(results,key=lambda r:r[0][cls])
    return avg,best,votes,len(results)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--weights',default=str(Path(__file__).with_name('weights.npz')))
    p.add_argument('--flip-input',action='store_true')
    p.add_argument('--roi',type=int,default=60)
    p.add_argument('--confidence',type=float,default=.75)
    p.add_argument('--margin',type=float,default=.20)
    p.add_argument('--history',type=int,default=5)
    a=p.parse_args()
    if not 30<=a.roi<=95 or a.history<1 or not 0<=a.confidence<=1 or not 0<=a.margin<=1: p.error('Nieprawidlowe parametry')
    with np.load(a.weights) as z: weights=tuple(z[k].astype(np.float32) for k in ('w1','b1','w2','b2'))
    if tuple(x.shape for x in weights)!=((784,128),(128,),(128,10),(10,)): raise ValueError('Nieprawidlowy format wag')
    cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Nie mozna otworzyc kamery')
    history=deque(maxlen=a.history); times=deque(maxlen=30)
    last_cls=None
    try:
        while True:
            tick=time.perf_counter(); ok,frame=cap.read()
            if not ok: break
            if a.flip_input: frame=cv2.flip(frame,1)
            H,W=frame.shape[:2]; side=int(min(H,W)*a.roi/100); x,y=(W-side)//2,(H-side)//2
            roi=frame[y:y+side,x:x+side]
            start=time.perf_counter(); result=auto_predict(roi,weights)
            pred=None; conf=margin=0.; votes=n=0; accepted=False; top=''; method=''; digit=np.zeros((28,28),np.uint8); mask=np.zeros(roi.shape[:2],np.uint8)
            if result is None:
                history.clear(); last_cls=None
            else:
                avg,best,votes,n=result; _,digit,mask,bbox,method=best
                cls=int(avg.argmax())
                if cls!=last_cls or votes*3<2*n or n<2: history.clear()
                last_cls=cls
                if n>=2 and votes*3>=2*n: history.append(avg)
                smooth=np.mean(history,axis=0) if history else avg
                order=np.argsort(smooth)[::-1]; pred=int(order[0]); conf=float(smooth[pred]); margin=float(smooth[pred]-smooth[order[1]])
                accepted=len(history)==a.history and conf>=a.confidence and margin>=a.margin
                top=' | '.join(f'{i}: {smooth[i]:.0%}' for i in order[:3])
                bx,by,bw,bh=bbox; cv2.rectangle(frame,(x+bx,y+by),(x+bx+bw,y+by+bh),(255,180,0),2)
            ms=(time.perf_counter()-start)*1000
            times.append(tick); fps=(len(times)-1)/max(1e-9,times[-1]-times[0]) if len(times)>1 else 0.
            cv2.rectangle(frame,(x,y),(x+side,y+side),(0,255,0),2)
            label='Brak cyfry' if pred is None else (f'Cyfra: {pred}' if accepted else f'Niepewne: {pred}')
            panel=np.zeros((120,W,3),np.uint8)
            for j,line in enumerate([label+f' {conf:.0%}', 'TOP3: '+top, f'AUTO: {method} | votes {votes}/{n}', f'{ms:.1f} ms | FPS: {fps:.1f}', 'Q / ESC: koniec']):
                cv2.putText(panel,line,(5,20+j*23),cv2.FONT_HERSHEY_SIMPLEX,min(.55,W/850),(0,255,0) if j==0 and accepted else (230,230,230),1,cv2.LINE_AA)
            # Large prediction overlay, including tentative predictions.
            color=(0,220,0) if accepted else (0,190,255) if pred is not None else (210,210,210)
            banner=np.zeros((150,max(W,320),3),np.uint8)
            headline=str(pred) if pred is not None else '-'
            size=cv2.getTextSize(headline,cv2.FONT_HERSHEY_SIMPLEX,3.2,6)[0]
            cv2.putText(banner,headline,((banner.shape[1]-size[0])//2,90),cv2.FONT_HERSHEY_SIMPLEX,3.2,color,6,cv2.LINE_AA)
            status='ROZPOZNANA CYFRA' if accepted else 'NIEPEWNY WYNIK' if pred is not None else 'BRAK CYFRY'
            status+=f' | {conf:.0%}' if pred is not None else ''
            cv2.putText(banner,status,(10,130),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
            cv2.imshow('WYNIK - rozpoznana cyfra',banner)
            cv2.putText(frame,headline,(12,90),cv2.FONT_HERSHEY_SIMPLEX,3,color,6,cv2.LINE_AA)
            cv2.imshow('Kamera AUTO',np.vstack((frame,panel))); cv2.imshow('MNIST 28x28',cv2.resize(digit,(280,280),interpolation=cv2.INTER_NEAREST))
            if cv2.waitKey(1)&255 in (ord('q'),27): break
            if cv2.getWindowProperty('Kamera AUTO',cv2.WND_PROP_VISIBLE)<1: break
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__=='__main__': main()
