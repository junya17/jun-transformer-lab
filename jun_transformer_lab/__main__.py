import argparse, hmac, json, secrets
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit
from .model import Model
def strict_json(raw):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError("duplicate")
            out[k]=v
        return out
    def reject(_):raise ValueError("nonfinite")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=reject)
STATIC={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),"/style.css":("style.css","text/css")}
def create_server(port=8769,token=None):
    token=token or secrets.token_urlsafe(32);model=Model()
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(8);super().setup()
        def log_message(self,*_):pass
        def host(self):return self.headers.get_all("Host")==[f"127.0.0.1:{self.server.server_port}"]
        def reply(self,status,data,mime="application/json"):
            self.send_response(status);self.send_header("Content-Type",mime+"; charset=utf-8");self.send_header("Content-Length",str(len(data)))
            for k,v in {"Cache-Control":"no-store","X-Content-Type-Options":"nosniff","X-Frame-Options":"DENY","Referrer-Policy":"no-referrer","Content-Security-Policy":"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"}.items():self.send_header(k,v)
            self.end_headers();self.wfile.write(data)
        def js(self,n,d):self.reply(n,json.dumps(d,ensure_ascii=False,allow_nan=False).encode())
        def do_GET(self):
            if not self.host():return self.js(403,{"error":"Host rejected"})
            try:path=urlsplit(self.path).path if self.path.startswith("/") and not self.path.startswith("//") else ""
            except ValueError:return self.js(400,{"error":"invalid path"})
            if path not in STATIC:return self.js(404,{"error":"not found"})
            name,mime=STATIC[path];self.reply(200,files("jun_transformer_lab").joinpath("static",name).read_bytes(),mime)
        def do_POST(self):
            origin=f"http://127.0.0.1:{self.server.server_port}"
            if not self.host() or self.headers.get_all("Origin")!=[origin]:return self.js(403,{"error":"Host / Origin rejected"})
            supplied=self.headers.get_all("X-Lab-Token") or []
            if len(supplied)!=1 or not hmac.compare_digest(supplied[0].encode(),token.encode()):return self.js(401,{"error":"セッショントークンを確認"})
            if self.path not in ("/api/analyze","/api/generate","/api/corpus"):return self.js(404,{"error":"not found"})
            if self.headers.get_all("Transfer-Encoding") or self.headers.get_all("Content-Type")!=["application/json"]:return self.js(415,{"error":"JSON required"})
            try:
                lengths=self.headers.get_all("Content-Length") or []
                if len(lengths)!=1 or not lengths[0].isdigit() or not 1<=int(lengths[0])<=4096:raise ValueError()
                n=int(lengths[0]);raw=self.rfile.read(n)
                if len(raw)!=n:raise ValueError()
                body=strict_json(raw.decode())
                if type(body) is not dict:raise ValueError()
                if self.path=="/api/analyze" and set(body)=={"text","temperature"}:result=model.analyze(**body)
                elif self.path=="/api/generate" and set(body)=={"text","steps","temperature","mode","seed"}:result=model.generate(**body)
                elif self.path=="/api/corpus" and body=={}:result={"corpus":model.data["corpus"],"vocab":model.vocab}
                else:raise ValueError()
            except (ValueError,TypeError,RecursionError,OSError):
                return self.js(400,{"error":"入力形式・文字数・トークン数・生成設定を確認してください（最大16トークン、BOSを含む）"})
            return self.js(200,result)
    return ThreadingHTTPServer(("127.0.0.1",port),Handler),token
def main():
    parser=argparse.ArgumentParser(description="Tiny Transformer learning lab");parser.add_argument("--port",type=int,default=8769);a=parser.parse_args()
    server,token=create_server(a.port)
    print(f"jun-transformer-lab http://127.0.0.1:{server.server_port}/",flush=True);print("Session token: "+token,flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=="__main__":main()
