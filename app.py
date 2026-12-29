"""Local HTTP interface. Run: python3 app.py; no external data transfer."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from regression import parse_rows, demo, split, evaluate, powers, cross_validate, example_cases

ROOT = Path(__file__).parent
LABELS = {"poly":"多項式","sine":"三角函數","exp":"指數曲面"}

def demo_text(dimensions, with_sigma=True, scenario="default"):
    if scenario == "default":
        x,y,sigma=demo(dimensions)
    else:
        try: x,y,sigma=example_cases(dimensions)[scenario]
        except KeyError: raise ValueError("範例與資料維度不相符。")
    columns=[x,y[:,None]]
    if with_sigma: columns.append(sigma[:,None])
    return "\n".join(",".join(f"{v:.6g}" for v in row) for row in np.column_stack(columns))

def analyze(req):
    dim=int(req.get("dim",1)); degree=int(req.get("degree",3))
    if dim not in (1,2) or not 1<=degree<=10:
        raise ValueError("維度或階數不正確。")
    supplied=bool(req.get("sigma",True))
    weighted=supplied and bool(req.get("weighted",True))
    x,y,s= parse_rows(req["data"],dim,supplied)
    seed=int(req.get("seed",42))
    fraction=float(req.get("fraction",.25))
    if not 0.15<=fraction<=0.4 or not 0<=seed<=2147483647:
        raise ValueError("驗證比例或隨機種子超出範圍。")
    train,valid=split(len(y),seed,fraction)
    chosen=req.get("model","poly")
    if chosen not in LABELS:
        raise ValueError("未知模型。")
    cv = bool(req.get("cv",False))
    fits={}; results=[]
    for model,d in [("poly",i) for i in range(1,11)]+[("sine",1),("exp",1)]:
        name=f"多項式 {d} 階" if model=="poly" else LABELS[model]
        try:
            f,t,v=evaluate(x,y,s,train,valid,model,d,weighted)
            fits[(model,d)]=f
            row={"model":model,"degree":d,"name":name,"train":t,"valid":v,"params":f.parameters,"condition":f.cond}
            if cv:
                try:
                    row["cv_train"],row["cv_valid"]=cross_validate(x,y,s,model,d,weighted,seed)
                except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                    row["cv_error"]=str(exc)
            results.append(row)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
            results.append({"model":model,"degree":d,"name":name,"error":str(exc)})
    key=(chosen,degree if chosen=="poly" else 1)
    available=[row for row in results if "error" not in row]
    metric="wrmse" if weighted else "rmse"
    rank_key="cv_valid" if cv else "valid"
    ranked=[row for row in available if rank_key in row]
    if not ranked:
        raise ValueError("沒有可估計的模型。請增加有效訓練資料。")
    winner=min(ranked,key=lambda r:r[rank_key][metric])
    info={"x":x.tolist(),"y":y.tolist(),"sigma":s.tolist() if supplied else None,
          "train":train.tolist(),"valid":valid.tolist(),"weighted":weighted,
          "metric":metric,"cv":cv,"rank_key":rank_key,"results":results,"winner":winner,"selected":None}
    if key not in fits:
        info["error"]=next(r["error"] for r in results if (r["model"],r["degree"])==key)
        return info
    f=fits[key]; row=next(r for r in results if (r["model"],r["degree"])==key)
    pred=f.predict(x)
    chi=float(np.sum(((pred[train]-y[train])/s[train])**2)/(len(train)-f.parameters)) if supplied else None
    sel=dict(row,pred=pred.tolist(),beta=f.beta.tolist(),center=f.center.tolist(),scale=f.scale.tolist(),rates=f.rates.tolist(),reduced_chi2=chi)
    if chosen=="poly": sel["powers"]=[list(p) for p in powers(dim,degree)]
    if dim==1:
        grid=np.linspace(x[:,0].min(),x[:,0].max(),201)[:,None]
        sel["curve"]={"x":grid[:,0].tolist(),"y":f.predict(grid).tolist()}
        if supplied:
            try:
                alternate,_,_=evaluate(x,y,s,train,valid,chosen,degree,not weighted)
                sel["alternate"]=alternate.predict(grid).tolist()
            except (ValueError,np.linalg.LinAlgError): pass
    else:
        gx=np.linspace(x[:,0].min(),x[:,0].max(),31)
        gy=np.linspace(x[:,1].min(),x[:,1].max(),31)
        X,Y=np.meshgrid(gx,gy)
        surface=f.predict(np.column_stack([X.ravel(),Y.ravel()])).reshape(X.shape)
        sel["surface"]={"x":gx.tolist(),"y":gy.tolist(),"z":surface.tolist()}
    info["selected"]=sel
    return info

class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json; charset=utf-8", code=200):
        body=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code); self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store")
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path=="/":
            self.reply((ROOT/"index.html").read_bytes(),"text/html; charset=utf-8")
        else: self.reply({"error":"Not found"},code=404)
    def do_POST(self):
        try:
            length=int(self.headers.get("Content-Length",0))
            if not 0<length<1_000_000: raise ValueError("資料大小超出範圍。")
            req=json.loads(self.rfile.read(length))
            if self.path=="/api/demo":
                dim=int(req.get("dim",1))
                if dim not in (1,2): raise ValueError("未知維度。")
                self.reply({"data":demo_text(dim, bool(req.get("sigma",True)), req.get("scenario","default"))})
            elif self.path=="/api/fit": self.reply(analyze(req))
            else: self.reply({"error":"Not found"},code=404)
        except (ValueError,KeyError,TypeError,OverflowError,np.linalg.LinAlgError) as exc:
            self.reply({"error":str(exc)},code=400)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Regression Curve Lab")
    parser.add_argument("--port",type=int,default=8765)
    args=parser.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    print(f"回歸曲線實驗室：http://127.0.0.1:{args.port} （Ctrl+C 結束）",flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
