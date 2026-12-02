import csv,io,json,hashlib,urllib.request,argparse
from pathlib import Path
from datetime import date
import numpy as np
ROOT=Path(__file__).resolve().parent
URL='https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2,DGS5,DGS10,DGS30'
COLS=('DGS2','DGS5','DGS10','DGS30')
def write_csv(name,header,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def source(raw):
    rows=[];dated=set()
    for x in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        d=date.fromisoformat(x['observation_date'])
        if not date(2015,1,1)<=d<=date(2025,12,31):continue
        if d in dated: raise ValueError('Duplicate release date')
        dated.add(d)
        if not all(x[c] and x[c]!='.' for c in COLS):continue
        rates=[float(x[c]) for c in COLS]
        if not all(0<=v<20 for v in rates):raise ValueError('Invalid percentage point yield')
        rows.append((d,*rates))
    rows.sort();assert len(rows)>2400 and rows[-1][0].year==2025
    return rows
def model(x,y,tr,obs,l):
    a=x[tr]; mean=a.mean(axis=0); std=np.maximum(a.std(axis=0),1e-8); z=(a-mean)/std
    yl=y[tr].mean(); w=np.linalg.solve(z.T@z/len(z)+l*np.eye(z.shape[1]),z.T@(y[tr]-yl)/len(z))
    return yl+((x[obs]-mean)/std)@w
def evaluate(rows):
    dates=[v[0] for v in rows]; v=np.array([v[1:] for v in rows])*100
    s=v[:,2]-v[:,0]
    i=np.arange(20,len(s)-5); y=s[i+5]-s[i]
    x=np.stack([s[i],v[i,2],v[i,1]-v[i,0],v[i,3]-v[i,2],s[i]-s[i-5],s[i]-s[i-20]],axis=1)
    def replay(begin,end,l):
        out=[]
        for j in range(0,len(i),5):
            t=i[j]
            if not begin<=dates[t] or dates[t+5]>end:continue
            tr=np.flatnonzero((i+5<=t)&(i>=t-5*252))
            assert len(tr)>250 and i[tr[-1]]+5<=t
            out.append((dates[t],dates[t+5],float(y[j]),float(model(x,y,tr,j,l)),float(s[t]-s[t-5]),dates[i[tr[-1]]+5]))
        return out
    ls=[.01,.1,1.,10.]
    def mae(r,k):return float(np.mean([abs(v[2]-v[k]) for v in r]))
    val={l:mae(replay(date(2020,1,1),date(2022,12,31),l),3) for l in ls}
    l=min(val,key=val.get);o=replay(date(2023,1,1),date(2025,12,31),l)
    target=np.array([v[2] for v in o]);hat=np.array([v[3] for v in o])
    reference=np.abs(target);delta=np.abs(target-hat)-reference
    rng=np.random.default_rng(213); n=len(o); blocks=4
    starts=rng.integers(0,n,size=(2000,(n+blocks-1)//blocks)); ix=(starts[:,:,None]+np.arange(blocks))%n
    boot=delta[ix.reshape(2000,-1)[:,:n]].mean(axis=1)
    assert all(last<=orig<end for orig,end,actual,model,mom,last in o)
    assert all(a[1]<=b[0] for a,b in zip(o,o[1:]))
    return o,dict(observations=len(rows),validation_origins='2020–2022',test_origins='2023–2025',held_out_nonoverlapping_forecasts=n,selected_lambda=l,validation_ridge_mae_by_alpha=val,ridge_mae_bp=round(mae(o,3),3),no_change_mae_bp=round(float(reference.mean()),3),momentum_mae_bp=round(mae(o,4),3),ridge_minus_no_change_mae_bp_interval_95=[round(float(q),3) for q in np.quantile(boot,[.025,.975])],interval_method='circular block bootstrap; 4 forecasts per block; conditional on fitted predictions')
def render(m):
    rows=''.join(f'<tr><th scope="row">{k}</th><td>{m[v]:.3f} bp</td></tr>' for k,v in [('No change','no_change_mae_bp'),('Five-day momentum','momentum_mae_bp'),('Rolling ridge','ridge_mae_bp')])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Treasury Curve Forecast Lab</title><style>body{{background:#eef4f0;color:#183129;font:1rem/1.6 system-ui;margin:auto;max-width:850px;padding:2rem}}h1{{font-size:clamp(2rem,5vw,4rem);line-height:1.1}}section{{background:white;border-radius:15px;padding:1.2rem;margin:1rem 0}}th,td{{text-align:left;padding:.55rem;border-bottom:1px solid #dfe9e4}}a{{color:#165540}}</style><main><p>QUANT RESEARCH / 01</p><h1>US Treasury curve forecast lab</h1><p>Can changes in recent curve shape improve a five-observation forecast of the 10-year minus 2-year spread?</p><section><h2>Holdout error</h2><p>Mean absolute error across {m['held_out_nonoverlapping_forecasts']} non-overlapping 2023–2025 forecasts.</p><table><thead><tr><th>Model</th><th>MAE</th></tr></thead><tbody>{rows}</tbody></table><p>95% block-bootstrap interval for ridge minus no change: {m['ridge_minus_no_change_mae_bp_interval_95']} basis points. Lower is better.</p></section><section><h2>Reproduce</h2><p><a href="forecasts.csv">Forecast-level results</a> · <a href="metrics.json">Metrics</a> · <a href="provenance.json">Source and checksum</a></p><p>No trading, live price, transaction cost, or return claims. Historical daily constant-maturity yields; signals assume the current observation is already available. This study uses a single data vintage.</p></section></main></html>'''
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--refresh',action='store_true');ap.add_argument('--init',type=Path);a=ap.parse_args()
    if a.refresh or a.init:
        data=a.init.read_bytes() if a.init else urllib.request.urlopen(URL,timeout=35).read()
        rows=source(data)
        write_csv('rates.csv',['observation_date',*COLS],rows)
        (ROOT/'provenance.json').write_text(json.dumps(dict(url=URL,raw_sha256=hashlib.sha256(data).hexdigest(),archive_start=str(rows[0][0]),archive_end=str(rows[-1][0]),note='Board of Governors H.15, via FRED; only intersecting complete observations retained.'),indent=2)+'\n')
    else: rows=source((ROOT/'rates.csv').read_bytes())
    r,m=evaluate(rows)
    write_csv('forecasts.csv',['origin','target','actual_change_bp','ridge_change_bp','momentum_change_bp','latest_training_label_date'],r)
    (ROOT/'metrics.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
    (ROOT/'index.html').write_text(render(m),encoding='utf-8')
    print(json.dumps(m,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
