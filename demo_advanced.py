import argparse, csv, time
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
        if area < max(30,H*W*.001) or area > H*W*.55 or h < H*.12: continue
        if x<=1 or y<=1 or x+w>=W-1 or y+h>=H-1: continue
        cx,cy=centers[i]
        dist=((cx-W/2)/W)**2+((cy-H/2)/H)**2
        candidates.append((area/(1+8*dist),i))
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


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--camera',type=int,default=0); p.add_argument('--image')
    p.add_argument('--weights',default=str(Path(__file__).with_name('weights.npz')))
    p.add_argument('--flip-input',action='store_true'); p.add_argument('--roi',type=int,default=65)
    p.add_argument('--mode',choices=['otsu','adaptive'],default='otsu')
    p.add_argument('--confidence',type=float,default=.75); p.add_argument('--margin',type=float,default=.20)
    p.add_argument('--history',type=int,default=5); p.add_argument('--csv',default='wyniki_advanced.csv')
    a=p.parse_args()
    if not 30<=a.roi<=95 or a.history<1 or not 0<=a.confidence<=1 or not 0<=a.margin<=1: p.error('Nieprawidlowe parametry')
    with np.load(a.weights) as z: weights=tuple(z[k].astype(np.float32) for k in ('w1','b1','w2','b2'))
    if tuple(x.shape for x in weights)!=((784,128),(128,),(128,10),(10,)): raise ValueError('Nieprawidlowy format wag')
    cap=None if a.image else cv2.VideoCapture(a.camera)
    if cap is not None and not cap.isOpened(): cap.release(); raise RuntimeError('Nie mozna otworzyc kamery')
    still=cv2.imread(a.image) if a.image else None
    if a.image and still is None: raise RuntimeError('Nie mozna odczytac zdjecia')
    history=deque(maxlen=a.history); times=deque(maxlen=30)
    flip=a.flip_input; mode=a.mode; clahe=True; morph=True; roi_pct=a.roi; truth=None; frame_id=0
    cv2.namedWindow('Kamera',cv2.WINDOW_NORMAL)
    if not a.image: cv2.createTrackbar('ROI %','Kamera',roi_pct,95,lambda _:None)
    try:
        with open(a.csv,'a',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            if f.tell()==0: writer.writerow(['timestamp','frame','expected','prediction','accepted','correct','confidence','margin','processing_ms','fps','mode','roi_percent','flip','clahe','morph'])
            last_config=None
            while True:
                tick=time.perf_counter()
                ok,frame=(True,still.copy()) if a.image else cap.read()
                if not ok: break
                if flip: frame=cv2.flip(frame,1)
                H,W=frame.shape[:2]
                roi_pct=100 if a.image else max(30,cv2.getTrackbarPos('ROI %','Kamera'))
                side=int(min(H,W)*roi_pct/100); x,y=(W-side)//2,(H-side)//2
                roi=frame if a.image else frame[y:y+side,x:x+side]
                if a.image: x=y=0
                config=(roi_pct,flip,mode,clahe,morph)
                if config!=last_config: history.clear(); last_config=config
                start=time.perf_counter()
                digit,mask,bbox=preprocess(roi,mode,clahe,morph)
                pred=None; accepted=False; conf=margin=0.; top=[]
                if bbox is None: history.clear()
                else:
                    raw=predict(digit,weights)
                    history.append(raw)
                    avg=np.mean(history,axis=0); order=np.argsort(avg)[::-1]
                    pred=int(order[0]); conf=float(avg[pred]); margin=float(avg[pred]-avg[order[1]])
                    accepted=conf>=a.confidence and margin>=a.margin and (a.image or len(history)==a.history)
                    top=[f'{i}: {avg[i]:.0%}' for i in order[:3]]
                ms=(time.perf_counter()-start)*1000
                if not a.image:
                    if times and tick-times[-1]>2: times.clear()
                    times.append(tick)
                fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0.
                display=frame.copy()
                if not a.image: cv2.rectangle(display,(x,y),(x+side,y+side),(0,255,0),2)
                if bbox is not None:
                    bx,by,bw,bh=bbox; cv2.rectangle(display,(x+bx,y+by),(x+bx+bw,y+by+bh),(255,180,0),2)
                label='Brak cyfry' if pred is None else (f'Cyfra: {pred}' if accepted else f'Niepewne: {pred}')
                lines=[label+'  '+f'{conf:.0%}', 'TOP3: '+' | '.join(top),f'{ms:.2f} ms | FPS: {fps:.1f}',f'{mode} | flip:{int(flip)} | oczek.: {truth}', 'F:flip T:prog C:kontrast M:morf S:zapis Q:koniec']
                panel=np.zeros((120,W,3),np.uint8)
                for j,line in enumerate(lines): cv2.putText(panel,line,(5,20+j*23),cv2.FONT_HERSHEY_SIMPLEX,min(.55,W/850), (0,255,0) if j==0 and accepted else (230,230,230),1,cv2.LINE_AA)
                cv2.imshow('Kamera',np.vstack((display,panel))); cv2.imshow('Maska ROI',mask)
                cv2.imshow('MNIST 28x28',cv2.resize(digit,(280,280),interpolation=cv2.INTER_NEAREST))
                frame_id+=1
                key=cv2.waitKey(0 if a.image else 1)&255
                if key==ord('q') or key==27: break
                if key==ord('f'): flip=not flip
                if key==ord('t'): mode='adaptive' if mode=='otsu' else 'otsu'
                if key==ord('c'): clahe=not clahe
                if key==ord('m'): morph=not morph
                if ord('0')<=key<=ord('9'): truth=key-ord('0')
                if key==ord('s'):
                    writer.writerow([time.time(),frame_id,truth,pred,int(accepted),'' if truth is None else int(accepted and pred==truth),conf,margin,ms,fps,mode,roi_pct,int(flip),int(clahe),int(morph)])
                    f.flush(); print('Zapisano:',label,'oczekiwana:',truth)
    finally:
        if cap is not None: cap.release()
        cv2.destroyAllWindows()

if __name__=='__main__': main()
