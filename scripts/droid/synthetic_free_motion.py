import sys, time, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from selfmodel.real.droid import load, NOMINAL_F
from selfmodel.real.franka import joint_frames, screws
from selfmodel.ident.fit_free import identify_free
d=load('/tmp/droid/cache/AUTOLab/success/2023-07-07/Fri_Jul__7_09-43-39_2023')
q=d['q']; r=109; T=len(q); c0,c1=d['cams']
K=np.array([[NOMINAL_F,0,640],[0,NOMINAL_F,360],[0,0,1.]])
Rr=c1['R_cw']@c0['R_cw'].T; tr_=c1['t_cw']-Rr@c0['t_cw']
rig=[dict(K=K,R=np.eye(3),t=np.zeros(3)),dict(K=K,R=Rr,t=tr_)]
rng=np.random.default_rng(1)
fr,_=joint_frames(q[r])
pts=[];link=[];camof=[]
for L in (4,5,6,7):
    for ci in (0,1):
        for _ in range(12):
            pts.append(fr[L-1][:3,3]+rng.normal(scale=0.04,size=3)); link.append(L); camof.append(ci)
pts=np.array(pts); link=np.array(link); camof=np.array(camof); P=len(pts)
Xw=[]
for k in range(T):
    f2,_=joint_frames(q[k]); Xw.append([ (f2[L-1]@np.linalg.inv(fr[L-1]))[:3,:3]@X+(f2[L-1]@np.linalg.inv(fr[L-1]))[:3,3] for X,L in zip(pts,link)])
Xw=np.array(Xw)
obs=np.zeros((2,T,P,2)); wgt=np.zeros((2,T,P))
for ci,cam in enumerate((c0,c1)):
    Xc=Xw@cam['R_cw'].T+cam['t_cw']
    obs[ci]=NOMINAL_F*Xc[...,:2]/Xc[...,2:3]+[640,360]
    vis=(camof==ci)[None]&(Xc[...,2]>0.1)
    # occlusion: each point hidden in a random 50% contiguous block
    for i in range(P):
        a=rng.integers(0,T); vis[(np.arange(T)-a)%T<T//2,i]=False if True else vis[:,i]
        vis[r,i]=camof[i]==ci
    wgt[ci]=vis
obs+=rng.normal(scale=1.0,size=obs.shape)
# outliers: 15 points per camera that wander (cables, people)
no=15
out=np.zeros((2,T,2*no,2)); ow=np.zeros((2,T,2*no))
for ci in (0,1):
    start=rng.uniform([300,200],[900,500],size=(no,2)); walk=np.cumsum(rng.normal(scale=4,size=(T,no,2)),0)
    out[ci,:,ci*no:(ci+1)*no]=start+walk-walk[r]; ow[ci,:,ci*no:(ci+1)*no]=1
obs=np.concatenate([obs,out],2); wgt=np.concatenate([wgt,ow],2)
wt,pt=screws(q[r],c0['R_cw'],c0['t_cw'])
def truth(xj):
    J=xj.reshape(7,7); w=J[:,:3]/np.linalg.norm(J[:,:3],axis=1,keepdims=True); p=J[:,3:6]-(J[:,3:6]*w).sum(1,keepdims=True)*w
    a=[np.degrees(np.arccos(min(1,abs(w[j]@wt[j])))) for j in range(7)]
    pp=[np.linalg.norm((pt[j]-p[j])-((pt[j]-p[j])@wt[j])*wt[j])*1000 for j in range(7)]
    return f"axes {np.round(a,2).tolist()} pos mm {np.round(pp,1).tolist()}"
depth=[np.linalg.norm(c['t_cw'])*0.8 for c in (c0,c1)]
t0=time.time()
m=identify_free(obs,wgt,q,rig,r,np.random.default_rng(0),depth0=depth,truth=truth)
lk=m.point_link
print('true link vs assigned (real points):', (lk[:P]==link).mean().round(2), 'outliers dropped', (lk[P:]==-1).mean().round(2), f'{time.time()-t0:.0f}s')
