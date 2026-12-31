"""Pure-Python exact forward pass for the bundled, educational trained model."""
import json, math, random, re
from importlib.resources import files

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def matvec(x,w): return [sum(a*row[j] for a,row in zip(x,w)) for j in range(len(w[0]))]
def matrix(x,w): return [matvec(row,w) for row in x]
def add(a,b): return [x+y for x,y in zip(a,b)]
def softmax(x):
    m=max(x);e=[math.exp(v-m) for v in x];s=sum(e)
    return [v/s for v in e]
def norm(x,g,b):
    mean=sum(x)/len(x);var=sum((v-mean)**2 for v in x)/len(x)
    return [(v-mean)/math.sqrt(var+1e-5)*a+c for v,a,c in zip(x,g,b)]
def tokens(text):
    # Deliberately simple word/punctuation tokenizer; not BPE.
    return re.findall(r"[a-z0-9]+|[^\s]",text.lower())
class Model:
    def __init__(self,data=None):
        self.data=data if data is not None else json.loads(files("jun_transformer_lab").joinpath("data/model.json").read_text())
        self.vocab=self.data["vocab"];self.ids={t:i for i,t in enumerate(self.vocab)}
        self.w=self.data["weights"];self.d=self.data["d_model"];self.h=self.data["heads"];self.context=self.data["context"];self.dh=self.d//self.h
    def tokenize(self,text):
        if type(text) is not str or len(text)>300:raise ValueError("入力は300文字以内")
        raw=["<bos>"]+tokens(text)
        if len(raw)>self.context:raise ValueError("BOSを含め最大16トークンです")
        return raw,[self.ids.get(t,3) for t in raw]
    def forward(self,ids):
        if not isinstance(ids,list) or not 1<=len(ids)<=self.context or any(type(i) is not int or not 0<=i<len(self.vocab) for i in ids):raise ValueError("invalid token ids")
        w=self.w;n=len(ids)
        embedding=[w["E"][i] for i in ids];position=w["P"][:n]
        x=[add(a,b) for a,b in zip(embedding,position)]
        fullq=matrix(x,w["Wq"]);fullk=matrix(x,w["Wk"]);fullv=matrix(x,w["Wv"])
        heads=[]
        for h in range(self.h):
            s=h*self.dh;e=s+self.dh
            q=[r[s:e] for r in fullq];k=[r[s:e] for r in fullk];v=[r[s:e] for r in fullv]
            raw=[[dot(qi,kj)/math.sqrt(self.dh) for kj in k] for qi in q]
            masked=[[val if j<=i else None for j,val in enumerate(row)] for i,row in enumerate(raw)]
            probs=[softmax(row[:i+1])+[0.0]*(n-i-1) for i,row in enumerate(raw)]
            ctx=[[sum(a*vec[j] for a,vec in zip(row,v)) for j in range(self.dh)] for row in probs]
            heads.append({"q":q,"k":k,"v":v,"raw_scores":raw,"masked_scores":masked,"attention":probs,"context":ctx})
        joined=[[val for h in heads for val in h["context"][i]] for i in range(n)]
        projected=matrix(joined,w["Wo"]);residual1=[add(a,b) for a,b in zip(x,projected)]
        y=[norm(row,w["gamma1"],w["beta1"]) for row in residual1]
        pre=[add(matvec(row,w["W1"]),w["b1"]) for row in y]
        hidden=[[max(0,v) for v in row] for row in pre]
        ff=[add(matvec(row,w["W2"]),w["b2"]) for row in hidden]
        residual2=[add(a,b) for a,b in zip(y,ff)]
        z=[norm(row,w["gamma2"],w["beta2"]) for row in residual2]
        logits=[add(matvec(row,w["Wout"]),w["bout"]) for row in z]
        return {"embedding":embedding,"position":position,"x":x,"heads":heads,"joined":joined,"projected":projected,
                "residual1":residual1,"norm1":y,"ff_hidden":hidden,"ff_output":ff,"residual2":residual2,"norm2":z,"logits":logits}
    def analyze(self,text,temperature=1.0):
        if type(temperature) not in (int,float) or not math.isfinite(temperature) or not .1<=temperature<=2:raise ValueError("Temperature 0.1〜2.0")
        raw,ids=self.tokenize(text);trace=self.forward(ids)
        p=softmax([v/temperature for v in trace["logits"][-1]])
        predictions=sorted([{"id":i,"token":t,"probability":p[i],"logit":trace["logits"][-1][i]} for i,t in enumerate(self.vocab)],key=lambda a:-a["probability"])
        return {"tokens":[{"text":t,"model_token":self.vocab[i],"id":i,"position":j} for j,(t,i) in enumerate(zip(raw,ids))],
                "trace":trace,"predictions":predictions,"temperature":temperature,
                "metadata":{k:self.data[k] for k in ("d_model","heads","d_ff","context","training")},"vocab_size":len(self.vocab)}
    def generate(self,text,steps=5,temperature=1.0,mode="greedy",seed=17):
        if type(steps) is not int or not 1<=steps<=8 or mode not in ("greedy","sample") or type(seed) is not int or not 0<=seed<=999999:raise ValueError("生成設定が不正")
        if type(temperature) not in (int,float) or not math.isfinite(temperature) or not .1<=temperature<=2:raise ValueError("Temperature 0.1〜2.0")
        _,ids=self.tokenize(text);rng=random.Random(seed);out=[];reason="step_limit"
        for _ in range(steps):
            if len(ids)>=self.context:reason="context_limit";break
            logits=self.forward(ids)["logits"][-1];p=softmax([v/temperature for v in logits])
            chosen=max(range(len(p)),key=p.__getitem__) if mode=="greedy" else rng.choices(range(len(p)),weights=p,k=1)[0]
            out.append({"token":self.vocab[chosen],"id":chosen,"probability":p[chosen]})
            ids.append(chosen)
            if chosen in (0,1,2,3):reason="eos" if chosen==2 else "special_token";break
        return {"generated":out,"stop_reason":reason,"mode":mode,"temperature":temperature,"seed":seed}
