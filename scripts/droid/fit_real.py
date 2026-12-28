import sys, time, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from selfmodel.real.droid import load, NOMINAL_F
from selfmodel.real.franka import screws
from selfmodel.ident.fit_free import identify_free
d=load('/tmp/droid/cache/AUTOLab/success/2023-07-07/Fri_Jul__7_09-43-39_2023')
r=109; c0,c1=d['cams']
import os
z=[np.load(f'/tmp/droid/short{c}.npz') for c in (0,1)]
T=min(len(z[0]['tr']),len(z[1]['tr'])); SH=int(os.environ.get('SHIFT','-1')); q=np.roll(d['q'],-SH,0)[:T]
P0,P1=z[0]['tr'].shape[1],z[1]['tr'].shape[1]
tracks=np.zeros((2,T,P0+P1,2)); w=np.zeros((2,T,P0+P1))
tracks[0,:,:P0]=z[0]['tr'][:T]; w[0,:,:P0]=z[0]['w'][:T]
tracks[1,:,P0:]=z[1]['tr'][:T]; w[1,:,P0:]=z[1]['w'][:T]
K=np.array([[NOMINAL_F,0,640],[0,NOMINAL_F,360],[0,0,1.]])
Rr=c1['R_cw']@c0['R_cw'].T; tr_=c1['t_cw']-Rr@c0['t_cw']
rig=[dict(K=K,R=np.eye(3),t=np.zeros(3)),dict(K=K,R=Rr,t=tr_)]
wt,pt=screws(q[r],c0['R_cw'],c0['t_cw'])
def truth(xj):
    J=xj.reshape(7,7); w_=J[:,:3]/np.linalg.norm(J[:,:3],axis=1,keepdims=True); p=J[:,3:6]-(J[:,3:6]*w_).sum(1,keepdims=True)*w_
    a=[np.degrees(np.arccos(min(1,abs(w_[j]@wt[j])))) for j in range(7)]
    pp=[np.linalg.norm((pt[j]-p[j])-((pt[j]-p[j])@wt[j])*wt[j])*1000 for j in range(7)]
    return f"axes {np.round(a,1).tolist()} pos mm {np.round(pp,0).tolist()} gains {np.round(np.exp(J[:,6]),2).tolist()}"
sub=np.random.default_rng(5).choice(tracks.shape[2],800,replace=False)
FS=np.arange(1,T,2); FS=np.union1d(FS,[r])
tracks,w,q=tracks[:,FS][:,:,sub],w[:,FS][:,:,sub],q[FS]; r=int(np.searchsorted(FS,r))
print('ref index',r,'points',tracks.shape[2],'frames',len(FS),flush=True)
depth=[np.linalg.norm(c['t_cw'])*0.8 for c in (c0,c1)]
seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
m=identify_free(tracks,w,q,rig,r,np.random.default_rng(seed),depth0=depth,truth=truth,unit_gain=True)
np.save(f'/tmp/droid/model_link_{seed}.npy',m.point_link)
