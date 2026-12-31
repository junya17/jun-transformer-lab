import http.client, json, math, threading, unittest
from jun_transformer_lab.model import Model,dot,matvec,softmax,norm
from jun_transformer_lab.__main__ import create_server

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Model()
        cls.r=cls.m.analyze("the sky is")
        cls.t=cls.r["trace"]
    def test_training(self):
        tr=self.m.data["training"]
        self.assertEqual(len(self.m.data["corpus"]),33)
        self.assertEqual(tr["steps"],500)
        self.assertLess(tr["loss"][-1]["loss"],tr["loss"][0]["loss"])
        self.assertEqual(tr["parameters"],4429)
    def test_tokenize(self):
        raw,ids=self.m.tokenize("The SKY is!")
        self.assertEqual(raw,["<bos>","the","sky","is","!"])
        self.assertEqual(ids[-1],3)
    def test_shape(self):
        self.assertEqual(len(self.t["x"]),4)
        self.assertEqual(len(self.t["x"][0]),16)
        self.assertEqual(len(self.t["heads"]),2)
        self.assertEqual(len(self.t["ff_hidden"][0]),32)
    def test_embedding(self):
        for a,b,c in zip(self.t["embedding"],self.t["position"],self.t["x"]):
            self.assertEqual([x+y for x,y in zip(a,b)],c)
    def test_attention(self):
        for h in self.t["heads"]:
            for i,row in enumerate(h["attention"]):
                self.assertAlmostEqual(sum(row),1)
                self.assertTrue(all(x>=0 for x in row))
                self.assertEqual(row[i+1:],[0.]*(len(row)-i-1))
                self.assertEqual(h["masked_scores"][i][i+1:],[None]*(len(row)-i-1))
                for j,k in enumerate(h["k"]):
                    self.assertAlmostEqual(h["raw_scores"][i][j],dot(h["q"][i],k)/math.sqrt(8))
                self.assertEqual(row[:i+1],softmax(h["raw_scores"][i][:i+1]))
                for j,v in enumerate(h["context"][i]):
                    self.assertAlmostEqual(v,sum(p*value[j] for p,value in zip(row,h["v"])))
    def test_causal_prefix(self):
        a=self.m.analyze("the sky")["trace"]["logits"]
        b=self.t["logits"][:len(a)]
        for x,y in zip(a,b):
            for u,v in zip(x,y):self.assertAlmostEqual(u,v,places=11)
    def test_residual_and_logits(self):
        w=self.m.w
        for i,z in enumerate(self.t["norm2"]):
            self.assertEqual(self.t["norm1"][i],norm(self.t["residual1"][i],w["gamma1"],w["beta1"]))
            self.assertEqual(z,norm(self.t["residual2"][i],w["gamma2"],w["beta2"]))
            self.assertEqual(self.t["logits"][i],[a+b for a,b in zip(matvec(z,w["Wout"]),w["bout"])])
    def test_prediction(self):
        p=self.r["predictions"]
        self.assertEqual(p[0]["token"],"blue")
        self.assertAlmostEqual(sum(x["probability"] for x in p),1)
        self.assertEqual(len(p),len(self.m.vocab))
    def test_temperature(self):
        cold=self.m.analyze("the sky is",.1)["predictions"]
        hot=self.m.analyze("the sky is",2)["predictions"]
        self.assertEqual(cold[0]["token"],hot[0]["token"])
        self.assertGreater(cold[0]["probability"],hot[0]["probability"])
    def test_generate(self):
        g=self.m.generate("the sky is")
        self.assertEqual([t["token"] for t in g["generated"]],["blue",".","<eos>"])
        self.assertEqual(g["stop_reason"],"eos")
    def test_sampling_seed(self):
        args=dict(text="the",mode="sample",temperature=2,seed=42)
        self.assertEqual(self.m.generate(**args),self.m.generate(**args))
    def test_boundary(self):
        with self.assertRaises(ValueError):self.m.analyze("x "*16)
        with self.assertRaises(ValueError):self.m.analyze("a"*301)
        with self.assertRaises(ValueError):self.m.analyze("ok",float("nan"))
        with self.assertRaises(ValueError):self.m.generate("ok",steps=True)
        self.assertEqual(self.m.generate("x "*15)["stop_reason"],"context_limit")
        self.assertEqual(len(self.m.analyze("")["tokens"]),1)

class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server,cls.token=create_server(0,"test-token")
        cls.th=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.th.start()
        cls.host=f"127.0.0.1:{cls.server.server_port}"
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.th.join()
    def req(self,method,path,body=None,headers=None):
        conn=http.client.HTTPConnection(self.host,timeout=3)
        conn.request(method,path,body=body,headers=headers or {})
        result=conn.getresponse();data=result.read();meta=dict(result.getheaders());code=result.status;conn.close()
        return code,data,meta
    def post(self,path,body,**kwargs):
        headers={"Origin":"http://"+self.host,"X-Lab-Token":self.token,"Content-Type":"application/json"}
        headers.update(kwargs)
        return self.req("POST",path,body,headers)
    def test_static(self):
        code,data,meta=self.req("GET","/?utm_source=test")
        self.assertEqual(code,200);self.assertIn(b"jun-transformer-lab",data)
        self.assertIn("frame-ancestors 'none'",meta["Content-Security-Policy"])
        self.assertEqual(meta["Cache-Control"],"no-store")
        for p in ("/app.js","/style.css"):self.assertEqual(self.req("GET",p)[0],200)
        self.assertEqual(self.req("GET","/model.json")[0],404)
    def test_host(self):
        self.assertEqual(self.req("GET","/",headers={"Host":"evil.test"})[0],403)
    def test_token(self):
        self.assertEqual(self.post("/api/analyze",'{}',**{"X-Lab-Token":"wrong"})[0],401)
    def test_origin(self):
        self.assertEqual(self.post("/api/analyze",'{}',Origin="https://evil.test")[0],403)
    def test_valid(self):
        code,data,_=self.post("/api/analyze",json.dumps({"text":"the sky is","temperature":1}))
        self.assertEqual(code,200);self.assertEqual(json.loads(data)["predictions"][0]["token"],"blue")
        self.assertEqual(self.post("/api/corpus","{}")[0],200)
        self.assertEqual(self.post("/api/generate",json.dumps(dict(text="the sky is",steps=5,temperature=1,mode="greedy",seed=1)))[0],200)
    def test_invalid(self):
        for raw in ('{"text":"a","temperature":NaN}','{"text":"a","text":"b","temperature":1}','{"text":"a","temperature":1,"extra":1}','[]','x'*4097):
            self.assertEqual(self.post("/api/analyze",raw)[0],400)
        self.assertEqual(self.post("/api/analyze","{}",**{"Content-Type":"text/plain"})[0],415)
        self.assertEqual(self.post("/unknown","{}")[0],404)
