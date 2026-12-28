import sys, time, numpy as np, cv2
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from selfmodel.real.droid import load, read_frames, moving_mask
from selfmodel.perception.trackers import TapirTracker
loc='/tmp/droid/cache/AUTOLab/success/2023-07-07/Fri_Jul__7_09-43-39_2023'
d=load(loc); K=25; STEP=20; NP=50
for ci,cam in enumerate(d['cams']):
    t0=time.time(); F=read_frames(cam['video']); T=len(F)
    idx=np.linspace(0,T-1,60).astype(int); med=np.median(F[idx],axis=0).astype(np.int16)
    trk=TapirTracker('/home/user/visual-robot-selfmodel/checkpoints/bootstapir_checkpoint_v2.pt',size=256,stride=1)
    allt=[];allw=[]
    for qf in range(10,T-5,STEP):
        diff=np.abs(F[qf].astype(np.int16)-med).max(-1); m=(diff>40).astype(np.uint8)
        m=cv2.erode(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),np.ones((7,7),np.uint8))
        if m.sum()<500: continue
        g=cv2.cvtColor(F[qf],cv2.COLOR_RGB2GRAY)
        pts=cv2.goodFeaturesToTrack(g,NP,0.005,8,mask=m,blockSize=5)
        if pts is None: continue
        pts=pts.reshape(-1,2)
        lo,hi=max(0,qf-K),min(T,qf+K+1)
        trk.start(F[qf],pts)
        for i in range(lo,hi):
            if i!=qf: trk.step(F[i],i,keep=True)
        ix,tr,conf=trk.finish(release=False)
        tt=np.zeros((T,len(pts),2)); ww=np.zeros((T,len(pts)))
        tt[ix]=tr; ww[ix]=conf>0.5
        allt.append(tt); allw.append(ww)
        print(ci,'query',qf,len(pts),f'{time.time()-t0:.0f}s',flush=True)
    np.savez(f'/tmp/droid/short{ci}.npz',tr=np.concatenate(allt,1),w=np.concatenate(allw,1))
