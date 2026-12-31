"""Reproducible full-parameter training of a tiny decoder-only Transformer.
NumPy is needed ONLY to regenerate the bundled weights, not to run the app.
"""
import json, math, re
from pathlib import Path
import numpy as np

CORPUS = [
 "the cat sits on the mat .","the cat sleeps on the mat .","the dog sits on the floor .",
 "the dog runs in the park .","the cat runs in the garden .","the bird flies in the sky .",
 "the sky is blue .","the ocean is blue .","the grass is green .","the sun is bright .",
 "the moon is bright .","the apple is red .","the apple is sweet .","the lemon is yellow .",
 "i like to learn ai .","i like to learn math .","i like to read books .",
 "we learn ai together .","we learn math together .","we read books together .",
 "ai uses tokens .","ai uses attention .","attention compares tokens .","tokens become vectors .",
 "the robot reads the book .","the robot learns from data .","the model predicts tokens .",
 "the model uses attention .","the model learns from data .","the computer processes data .",
 "the cat is small .","the dog is big .","the bird is small ."
]
VOCAB=["<pad>","<bos>","<eos>","<unk>"]+sorted(set(" ".join(CORPUS).split()))
D,H,F,T=16,2,32,16
def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)
def norm(x,g,b):
    c=x-x.mean(axis=-1,keepdims=True)
    inv=1/np.sqrt((c*c).mean(axis=-1,keepdims=True)+1e-5)
    z=c*inv
    return z*g+b,(z,inv,g)
def normback(d,cache):
    z,inv,g=cache
    t=d*g
    return inv*(t-t.mean(axis=-1,keepdims=True)-z*(t*z).mean(axis=-1,keepdims=True)),(d*z).sum(axis=(0,1)),d.sum(axis=(0,1))
def init(seed=17):
    rng=np.random.default_rng(seed)
    p={"E":rng.normal(0,.18,(len(VOCAB),D)),"P":rng.normal(0,.12,(T,D))}
    for name,shape in (("Wq",(D,D)),("Wk",(D,D)),("Wv",(D,D)),("Wo",(D,D)),("W1",(D,F)),("W2",(F,D)),("Wout",(D,len(VOCAB)))):
        p[name]=rng.normal(0,.12,shape)
    for name,size in (("b1",F),("b2",D),("bout",len(VOCAB)),("beta1",D),("beta2",D)):
        p[name]=np.zeros(size)
    for name in ("gamma1","gamma2"):p[name]=np.ones(D)
    return p
def lossgrad(p,ids,targets):
    B,N=ids.shape; ds=D//H
    x=p["E"][ids]+p["P"][:N]
    q,k,v=[(x@p[n]).reshape(B,N,H,ds).transpose(0,2,1,3) for n in ("Wq","Wk","Wv")]
    score=q@k.swapaxes(-1,-2)/math.sqrt(ds)
    mask=np.triu(np.ones((N,N),dtype=bool),1)
    a=softmax(np.where(mask,-1e9,score))
    ctx=(a@v).transpose(0,2,1,3).reshape(B,N,D)
    y,n1=norm(x+ctx@p["Wo"],p["gamma1"],p["beta1"])
    pre=y@p["W1"]+p["b1"]; hidden=np.maximum(pre,0)
    z,n2=norm(y+hidden@p["W2"]+p["b2"],p["gamma2"],p["beta2"])
    probs=softmax(z@p["Wout"]+p["bout"])
    valid=targets!=0; count=valid.sum()
    loss=-np.log(probs[np.arange(B)[:,None],np.arange(N),targets][valid]+1e-30).mean()
    dl=probs.copy();dl[np.arange(B)[:,None],np.arange(N),targets]-=1;dl*=valid[:,:,None]/count
    g={}
    def matgrad(a,b):return a.reshape(-1,a.shape[-1]).T@b.reshape(-1,b.shape[-1])
    g["Wout"]=matgrad(z,dl);g["bout"]=dl.sum(axis=(0,1))
    dz=dl@p["Wout"].T
    dres,g["gamma2"],g["beta2"]=normback(dz,n2)
    g["W2"]=matgrad(hidden,dres);g["b2"]=dres.sum(axis=(0,1))
    dpre=(dres@p["W2"].T)*(pre>0)
    g["W1"]=matgrad(y,dpre);g["b1"]=dpre.sum(axis=(0,1))
    dy=dres+dpre@p["W1"].T
    dx,g["gamma1"],g["beta1"]=normback(dy,n1)
    g["Wo"]=matgrad(ctx,dx)
    dc=(dx@p["Wo"].T).reshape(B,N,H,ds).transpose(0,2,1,3)
    da=dc@v.swapaxes(-1,-2);dv=a.swapaxes(-1,-2)@dc
    dscores=a*(da-(a*da).sum(axis=-1,keepdims=True))
    dq=dscores@k/math.sqrt(ds);dk=dscores.swapaxes(-1,-2)@q/math.sqrt(ds)
    for name,grad in zip(("Wq","Wk","Wv"),(dq,dk,dv)):
        grad=grad.transpose(0,2,1,3).reshape(B,N,D)
        g[name]=matgrad(x,grad);dx+=grad@p[name].T
    g["P"]=np.zeros_like(p["P"]);g["P"][:N]=dx.sum(axis=0)
    g["E"]=np.zeros_like(p["E"]);np.add.at(g["E"],ids,dx)
    return float(loss),g
def dataset():
    seq=[[1]+[VOCAB.index(t) for t in s.split()]+[2] for s in CORPUS]
    n=max(map(len,seq))
    padded=np.array([s+[0]*(n-len(s)) for s in seq])
    return padded[:,:-1],padded[:,1:]
def main():
    p=init();X,Y=dataset()
    # Numerical gradient spot checks across all important parameter groups.
    loss,g=lossgrad(p,X[:3],Y[:3])
    for name in p:
        idx=np.unravel_index(np.argmax(np.abs(g[name])),g[name].shape)
        old=p[name][idx];e=1e-5
        p[name][idx]=old+e;a=lossgrad(p,X[:3],Y[:3])[0]
        p[name][idx]=old-e;b=lossgrad(p,X[:3],Y[:3])[0]
        p[name][idx]=old
        assert abs((a-b)/(2*e)-g[name][idx])<2e-5,name
    m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(w) for k,w in p.items()}
    initial=lossgrad(p,X,Y)[0];history=[{"step":0,"loss":initial}]
    for step in range(1,501):
        loss,g=lossgrad(p,X,Y)
        for k in p:
            m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
            p[k]-=.012*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        if step%50==0:
            loss=lossgrad(p,X,Y)[0];history.append({"step":step,"loss":loss});print(step,round(loss,4),flush=True)
    assert history[-1]["loss"]<initial*.6
    out={"format":1,"vocab":VOCAB,"d_model":D,"heads":H,"d_ff":F,"context":T,"corpus":CORPUS,"training":{"seed":17,"steps":500,"optimizer":"Adam","loss":history,"gradient_spot_checks":len(p),"parameters":sum(a.size for a in p.values())},"weights":{k:np.round(w,9).tolist() for k,w in p.items()}}
    target=Path(__file__).resolve().parents[1]/"jun_transformer_lab/data/model.json"
    target.write_text(json.dumps(out,separators=(",",":"),ensure_ascii=False))
if __name__=="__main__":main()
