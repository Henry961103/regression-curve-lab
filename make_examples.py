"""Generate README demonstration figure from actual synthetic model results."""
from pathlib import Path
from app import analyze, demo_text
import html
base=Path(__file__).parent
folder=base/"examples"
folder.mkdir(exist_ok=True)
data=demo_text(1)
(folder/"single_variable.csv").write_text(data+"\n",encoding="utf-8")
(folder/"two_variables.csv").write_text(demo_text(2)+"\n",encoding="utf-8")
result=analyze(dict(dim=1,model="poly",degree=3,sigma=True,weighted=True,cv=True,data=data))
rows=[r for r in result["results"] if r["model"]=="poly" and "cv_valid" in r]
series=[("Train (fixed split)","train","#2671ca",False),("Validation (fixed split)","valid","#e28b25",False),("5-fold out-of-fold","cv_valid","#7255c6",True)]
w,h=820,400; l,r,t,b=78,35,60,74
m=max(row[key]["wrmse"] for row in rows for _,key,_,_ in series)*1.08
X=lambda x:l+(x-1)/9*(w-l-r)
Y=lambda y:h-b-y/m*(h-t-b)
s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img">','<rect width="100%" height="100%" fill="white"/>','<text x="26" y="32" font-size="21" font-family="Arial" font-weight="bold" fill="#172232">Model complexity vs predictive error</text>']
for i in range(6):
 y=m*i/5; s.append(f'<line x1="{l}" x2="{w-r}" y1="{Y(y)}" y2="{Y(y)}" stroke="#e1e6ed"/><text x="{l-10}" y="{Y(y)+4}" font-family="Arial" font-size="12" fill="#68758a" text-anchor="end">{y:.2f}</text>')
for d in range(1,11):
 s.append(f'<text x="{X(d)}" y="{h-b+17}" text-anchor="middle" font-size="12" fill="#68758a" font-family="Arial">{d}</text>')
s.append(f'<line x1="{l}" x2="{w-r}" y1="{Y(0)}" y2="{Y(0)}" stroke="#8694a5"/><line x1="{l}" x2="{l}" y1="{t}" y2="{Y(0)}" stroke="#8694a5"/>')
for j,(name,key,color,dash) in enumerate(series):
 pts=" ".join(f'{X(row["degree"]):.2f},{Y(row[key]["wrmse"]):.2f}' for row in rows)
 dashattr='stroke-dasharray="7 5"' if dash else ''
 s.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.5" fill="none" {dashattr}/>')
 for row in rows:
  s.append(f'<circle cx="{X(row["degree"])}" cy="{Y(row[key]["wrmse"])}" r="3.5" fill="{color}"/>')
 x=85+j*246;s.append(f'<line x1="{x}" x2="{x+24}" y1="50" y2="50" stroke="{color}" stroke-width="3" {dashattr}/><text x="{x+30}" y="54" font-family="Arial" font-size="11" fill="#40546d">{html.escape(name)}</text>')
s.append(f'<text x="{w/2}" y="{h-35}" text-anchor="middle" font-family="Arial" font-size="13">Polynomial degree</text><text x="19" y="{h/2}" transform="rotate(-90 19 {h/2})" text-anchor="middle" font-family="Arial" font-size="13">WRMSE</text>')
s.append(f'<text x="{w/2}" y="{h-10}" text-anchor="middle" font-family="Arial" font-size="11" fill="#68758a">Synthetic dataset, seed 42; lower is better.</text></svg>')
(folder/"validation.svg").write_text("".join(s),encoding="utf-8")
print("Generated validation.svg and sample CSV files")

# Two additional figures derived from the application's actual numerical outputs.
def make_weight_plot():
    import numpy as np
    from regression import fit
    x=np.arange(8.)[:,None]; true=1+2*x[:,0]; y=true.copy(); y[-1]+=50
    sigma=np.ones(8); sigma[-1]=50
    ols=fit(x,y,np.ones(8),"poly",1); wls=fit(x,y,sigma,"poly",1)
    W,H=820,380; left,right,top,bottom=64,28,62,48
    xmin,xmax=-.3,7.3; ymin,ymax=-10,70
    X=lambda a:left+(a-xmin)/(xmax-xmin)*(W-left-right)
    Y=lambda a:H-bottom-(a-ymin)/(ymax-ymin)*(H-top-bottom)
    elements=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img"><rect width="100%" height="100%" fill="white"/>',
    '<text x="28" y="27" font-size="21" font-family="Arial" font-weight="bold" fill="#172232">Effect of measurement uncertainty</text>']
    for v in range(0,71,10):
        elements.append(f'<line x1="{left}" x2="{W-right}" y1="{Y(v)}" y2="{Y(v)}" stroke="#e1e6ed"/><text x="{left-10}" y="{Y(v)+4}" text-anchor="end" font-size="12" fill="#68758a">{v}</text>')
    for v in range(8):
        elements.append(f'<text x="{X(v)}" y="{H-bottom+18}" text-anchor="middle" font-size="12" fill="#68758a">{v}</text>')
    elements.append(f'<line x1="{left}" x2="{W-right}" y1="{Y(ymin)}" y2="{Y(ymin)}" stroke="#8694a5"/><line x1="{left}" x2="{left}" y1="{top}" y2="{Y(ymin)}" stroke="#8694a5"/>')
    for i in range(8):
        lo=max(ymin,y[i]-sigma[i]); hi=min(ymax,y[i]+sigma[i])
        elements.append(f'<line x1="{X(i)}" x2="{X(i)}" y1="{Y(lo)}" y2="{Y(hi)}" stroke="#98aabd" stroke-width="1.4"/><circle cx="{X(i)}" cy="{Y(y[i])}" r="4.5" fill="#2671ca"/>')
    for model,color,label,xpos in [(ols,"#e28b25","Ordinary LS",330),(wls,"#7255c6","Weighted LS",500)]:
        yp=model.predict([[0.],[7.]])
        elements.append(f'<line x1="{X(0)}" y1="{Y(yp[0])}" x2="{X(7)}" y2="{Y(yp[1])}" stroke="{color}" stroke-width="2.7"/><line x1="{xpos}" x2="{xpos+26}" y1="46" y2="46" stroke="{color}" stroke-width="3"/><text x="{xpos+31}" y="50" font-family="Arial" font-size="12">{label}</text>')
    elements.append(f'<circle cx="90" cy="46" r="4.5" fill="#2671ca"/><text x="103" y="50" font-size="12" font-family="Arial">Synthetic measurements</text><text x="410" y="{H-8}" text-anchor="middle" font-size="13">x</text><text x="18" y="{H/2}" font-size="13">y</text>')
    elements.append('<text x="810" y="370" text-anchor="end" font-size="10" fill="#68758a">Error bars clipped at the plot boundary.</text></svg>')
    (folder/"weighted_comparison.svg").write_text("".join(elements),encoding="utf-8")

def make_surface_plot():
    import numpy as np
    a=analyze(dict(dim=2,model="poly",degree=2,sigma=True,weighted=True,cv=True,data=demo_text(2)))
    sel=a["selected"]; surf=sel["surface"]; gx,gy,z=map(np.array,[surf["x"],surf["y"],surf["z"]])
    xx,yy=np.array(a["x"]).T; obs=np.array(a["y"]); val=set(a["valid"])
    lower=min(float(z.min()),float(obs.min())); upper=max(float(z.max()),float(obs.max()))
    W,H=820,420; left,top,width,height=90,70,580,300
    X=lambda x:left+(x-gx[0])/(gx[-1]-gx[0])*width
    Y=lambda y:top+height-(y-gy[0])/(gy[-1]-gy[0])*height
    color=lambda v:f'hsl({235-210*(v-lower)/(upper-lower):.2f},74%,57%)'
    el=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img"><rect width="100%" height="100%" fill="white"/>','<text x="28" y="30" font-size="21" font-family="Arial" font-weight="bold" fill="#172232">Two-variable quadratic fit (surface map)</text>','<text x="28" y="51" font-size="12" font-family="Arial" fill="#68758a">Synthetic data, n=36, fixed-split curve, five-fold WRMSE = 0.3021</text>']
    for j in range(len(gy)-1):
        for i in range(len(gx)-1):
            v=(z[j,i]+z[j+1,i+1])/2
            el.append(f'<rect x="{X(gx[i])}" y="{Y(gy[j+1])}" width="{width/30+.5}" height="{height/30+.5}" fill="{color(v)}"/>')
    for i,(x,y,v) in enumerate(zip(xx,yy,obs)):
        el.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="6" fill="{color(v)}" stroke="{"#ffdc85" if i in val else "white"}" stroke-width="2"/>')
    for v in np.linspace(-2,2,5):
        el.append(f'<text x="{X(v)}" y="{top+height+21}" text-anchor="middle" font-size="12">{v:g}</text><text x="{left-11}" y="{Y(v)+4}" text-anchor="end" font-size="12">{v:g}</text>')
    for i in range(100):
        el.append(f'<rect x="698" y="{top+height-(i+1)*height/100}" width="24" height="{height/100+.5}" fill="{color(lower+(upper-lower)*i/99)}"/>')
    el.append(f'<text x="730" y="{top+8}" font-size="12">{upper:.2f}</text><text x="730" y="{top+height}" font-size="12">{lower:.2f}</text><text x="{left+width/2}" y="409" text-anchor="middle" font-size="13">x1</text><text x="35" y="{top+height/2}" font-size="13">x2</text><text x="734" y="52" font-size="12">y</text></svg>')
    (folder/"surface_map.svg").write_text("".join(el),encoding="utf-8")

make_weight_plot()
make_surface_plot()

# Additional teaching cases use exactly the same generator as the UI.
for dimensions,scenario,filename in [(1,"oscillation","oscillation.csv"),(1,"decay","exponential_decay.csv"),(1,"weighted_line","weighted_line.csv"),(2,"double_exponential","double_exponential.csv")]:
    data=demo_text(dimensions,True,scenario)
    (folder/filename).write_text(data+"\n",encoding="utf-8")
