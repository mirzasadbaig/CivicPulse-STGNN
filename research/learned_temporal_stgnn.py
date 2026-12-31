#!/usr/bin/env python3
"""Exploratory, persistence-aware graph-temporal benchmark on frozen NYC nodes.

Uses the exact archived NYC 311 2024–25 and optional Jan–Sep 2026 aggregate CSVs.
Prior 2025 test and 2026 sets were already inspected: scores are developmental,
not fresh holdout evidence. No source evidence or archived predictions changed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, brier_score_loss)
from threadpoolctl import threadpool_limits

STATUS = 'EXPLORATORY_REUSED_2025_AND_2026_LEARNED_TEMPORAL'
SEEDS = [7, 17, 27]
LOOKBACK = 28

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):
            h.update(chunk)
    return h.hexdigest()

def read_archives(past, future, new_snapshot=None):
    from src.data import load_data
    ds=load_data(past,lookback=LOOKBACK,max_zips=20,max_nodes=80,quantile=.75,graph='spatial')
    assert ds.source=='NYC_311_PUBLIC_AGGREGATED'
    assert ds.dates.equals(pd.date_range('2024-01-01','2025-12-31'))
    assert len(ds.nodes)==80
    counts=ds.counts; days=ds.dates
    hashes={'past_sha256':sha256_file(past)}
    coverage={}
    if new_snapshot and not future:raise ValueError('Fresh snapshot requires preceding Jan–Sep history')
    if future:
        frame=pd.read_csv(future,dtype={'incident_zip':str})
        assert set(frame.source.dropna().unique())=={ds.source}
        frame['day']=pd.to_datetime(frame.day,errors='coerce').dt.normalize()
        frame['incident_zip']=frame.incident_zip.astype(str).str.strip().str.zfill(5)
        for col in ['n','lat','lon']:
            frame[col]=pd.to_numeric(frame[col],errors='coerce')
        frame=frame.dropna(subset=['day','incident_zip','complaint_type','n','lat','lon'])
        frame=frame[frame.incident_zip.str.fullmatch(r'\d{5}') & (frame.n>=0)& frame.lat.between(40,42)&frame.lon.between(-75,-72)]
        newdays=pd.date_range('2026-01-01','2026-09-30')
        assert frame.day.min()==newdays[0] and frame.day.max()==newdays[-1]
        new=np.zeros((len(newdays),len(ds.nodes)),np.float32)
        tm={d:i for i,d in enumerate(newdays)}
        nm={n:i for i,n in enumerate(ds.nodes)}
        for (d,z,c),v in frame.groupby(['day','incident_zip','complaint_type'],sort=False).n.sum().items():
            n=nm.get((z,c))
            if n is not None:new[tm[d],n]+=v
        counts=np.concatenate([counts,new])
        days=days.append(newdays)
        hashes['future_sha256']=sha256_file(future)
    if new_snapshot:
        f=pd.read_csv(new_snapshot,dtype={'incident_zip':str})
        assert set(f.source.dropna().unique())=={ds.source}
        f['day']=pd.to_datetime(f.day,errors='coerce').dt.normalize()
        f['incident_zip']=f.incident_zip.astype(str).str.strip().str.zfill(5)
        for col in ['n','lat','lon']:f[col]=pd.to_numeric(f[col],errors='coerce')
        f=f.dropna(subset=['day','incident_zip','complaint_type','n','lat','lon'])
        f=f[f.incident_zip.str.fullmatch(r'\d{5}') & (f.n>=0)& f.lat.between(40,42)&f.lon.between(-75,-72)]
        nd=pd.date_range('2026-10-01','2026-11-30')
        assert f.day.min()==nd[0] and f.day.max()==nd[-1] and f.day.nunique()==len(nd)
        # Frozen prior to inspecting the new snapshot. Water System and Sewer
        # are excluded because the exact source labels disappeared in Aug/Sept.
        # Keep the two predeclared stable categories only if each occurs in
        # every consecutive 7-day block (including the final 5-day block).
        stable=['HEAT/HOT WATER','Street Condition']
        cats=sorted({c for _,c in ds.nodes})
        coverage={c:[int(((f.complaint_type==c)&(f.day>=nd[i])&(f.day<=nd[min(i+6,len(nd)-1)])).sum()) for i in range(0,len(nd),7)] for c in cats}
        assert all(all(v>0 for v in coverage[c]) for c in stable), 'Stable-category continuity rule fails; do not score'
        new=np.zeros((len(nd),len(ds.nodes)),np.float32)
        tm={d:i for i,d in enumerate(nd)}; nm={n:i for i,n in enumerate(ds.nodes)}
        for (d,z,c),v in f.groupby(['day','incident_zip','complaint_type'],sort=False).n.sum().items():
            n=nm.get((z,c))
            if n is not None:new[tm[d],n]+=v
        counts=np.concatenate([counts,new]); days=days.append(nd)
        hashes['new_snapshot_sha256']=sha256_file(new_snapshot)
        hashes['new_snapshot_coverage_by_7day_block_citywide_rows']=coverage
        hashes['new_snapshot_estimands']={'primary_stable_categories':stable,'all_category':'diagnostic_only_due_to_source_break'}
    hashes['matches_original_archives']=hashes['past_sha256']=='5f98e176da8168a4b5dbc409c958b5c58322d835d43ad8f96cd289110d012fec' and (not future or hashes['future_sha256']=='e442a3de8c0dd7652418816a28b0c118220b8921be910521cba163e8c25f8afe')
    return (days,counts,ds.nodes,ds.raw_adj,ds.threshold_counts),hashes

def build(counts, days, nodes, raw):
    t,n = counts.shape
    historic=731; cut_train=int(.70*historic); cut_val=int(.85*historic)
    future=np.zeros_like(counts)
    future[:-2]=counts[1:-1]+counts[2:]
    tr=np.arange(LOOKBACK-1,cut_train-2)
    va=np.arange(cut_train,cut_val-2)
    te=np.r_[np.arange(cut_val,historic-2),np.arange(historic,t-2)].astype(int)
    assert tr[-1]+2<va[0] and va[-1]+2<te[0]
    threshold=np.quantile(future[tr],.75,axis=0).astype(np.float32)
    y=(future>threshold[None,:]).astype(np.int8)
    logq=np.log1p(threshold)
    cat=np.array([c for _,c in nodes])
    category_matrix=np.stack([cat==c for c in sorted(set(cat))],axis=1).astype(np.float32)
    # Distinct graph channels: same-category geographic neighbors and same-ZIP
    # cross-category neighbors. Use row normalization without self loops.
    masks=[(cat[:,None]==cat[None,:]), (cat[:,None]!=cat[None,:])]
    groups=[]
    for m in masks:
        a=raw*m
        rows=a.sum(1,keepdims=True)
        w=np.divide(a,rows,out=np.zeros_like(a),where=rows>0)
        # Identity fallback for any isolated node; matched identity control below.
        w+=np.diag((rows[:,0]==0).astype(np.float32))
        groups.append(w)
    # Forecast time t: all observations are at or before t.
    features=np.zeros((t,n,22+category_matrix.shape[1]), dtype=np.float32)
    base=np.zeros((t,n),dtype=np.float32)
    seasonal=np.zeros_like(base)
    for i in range(LOOKBACK-1,t):
        z=counts[:i+1]
        d=days[i]
        # Both scores are margins relative to a training-derived node threshold.
        base[i]=np.log1p(z[-2:].sum(0))-logq
        seasonal[i]=np.log1p(z[-7:-5].sum(0))-logq
        r2=np.log1p(z[-2:].sum(0))
        r4=np.log1p(2*z[-4:].mean(0))
        r7=np.log1p(2*z[-7:].mean(0))
        r14=np.log1p(2*z[-14:].mean(0))
        r28=np.log1p(2*z[-28:].mean(0))
        prev7=np.log1p(2*z[-14:-7].mean(0))
        last2=r2-logq
        f=[last2,seasonal[i],r4-logq,r7-logq,r14-logq,r28-logq,
           np.log1p(2*z[-1])-logq,np.log1p(2*z[-2])-logq,
           r2-r7,r7-prev7,r7-r28,np.log1p(z[-7:].std(0)),
           (z[-7:]==0).mean(0),np.log1p(z[-7:].max(0)), logq,
           np.full(n,np.sin(2*np.pi*(d.dayofweek+1)/7)),
           np.full(n,np.cos(2*np.pi*(d.dayofweek+1)/7)),
           np.full(n,np.sin(2*np.pi*d.dayofyear/365.25)),
           np.full(n,np.cos(2*np.pi*d.dayofyear/365.25)),
           np.log1p(z[-6]),np.log1p(z[-7]), np.log1p(z[-14])]
        features[i]=np.concatenate([np.stack(f,axis=1), category_matrix],axis=1)
    # Neighbor messages are meaningful relative-demand/trend features only.
    ids=[0,1,3,5,8,9,11]
    msg=features[:,:,ids]
    def combine(topologies):
        msgs=[np.einsum('ij,tjf->tif',w,msg,optimize=True) for w in topologies]
        return np.concatenate([features]+msgs,axis=-1)
    identity=np.eye(n,dtype=np.float32)
    # Category-preserving shuffle: relabel each category independently within
    # that category. This preserves node-category alignment, testing geography.
    rng=np.random.default_rng(89123)
    p=np.arange(n)
    for c in sorted(set(cat)):
        ix=np.flatnonzero(cat==c); p[ix]=rng.permutation(ix)
    shuffled=[w[np.ix_(p,p)] for w in groups]
    X={'identity':combine([identity,identity]),'geographic':combine(groups),
       'category_shuffle':combine(shuffled)}
    return X,base,seasonal,y,tr,va,te,threshold,features,{'identity':[identity,identity],'geographic':groups,'category_shuffle':shuffled}

def optimize_threshold(y,p):
    # Maximize pooled F1 on validation, deterministic and includes ties.
    vals=np.unique(np.r_[np.quantile(p,np.linspace(0,1,401)),p.max()+1e-7])
    yt=y.ravel(); p=p.ravel()
    return float(max(vals,key=lambda v:f1_score(yt,p>=v,zero_division=0)))

def metric(y,p,t):
    flat=y.ravel(); score=p.ravel(); h=(score>=t).astype(int)
    return {'n':len(flat),'prevalence':float(flat.mean()),
            'ap':float(average_precision_score(flat,score)),
            'f1':float(f1_score(flat,h,zero_division=0)),
            'precision':float(precision_score(flat,h,zero_division=0)),
            'recall':float(recall_score(flat,h,zero_division=0)),
            'brier':float(brier_score_loss(flat,score)),
            'threshold':float(t)}

def standardize(x,tr):
    m=x[tr].reshape(-1,x.shape[-1]).mean(0)
    s=x[tr].reshape(-1,x.shape[-1]).std(0)
    return np.clip((x-m)/np.maximum(s,1e-5),-8,8).astype(np.float32)

def fit_learned(seq, features, y, tr, va, te, base_logit, graph_ops, seed, epochs=18, residual=True):
    import torch
    from torch import nn
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    torch.set_num_threads(2)
    features=standardize(features,tr)
    seq=standardize(seq,tr)
    F=torch.as_tensor(features,dtype=torch.float32)
    Z=torch.as_tensor(seq,dtype=torch.float32)
    Y=torch.as_tensor(y,dtype=torch.float32)
    B=torch.as_tensor(base_logit if residual else np.zeros_like(base_logit),dtype=torch.float32)
    A,C=[torch.as_tensor(w,dtype=torch.float32) for w in graph_ops]
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal=nn.Sequential(nn.Linear(LOOKBACK,16),nn.GELU(),nn.Linear(16,16),nn.GELU())
            self.summary=nn.Sequential(nn.Linear(F.shape[-1],16),nn.GELU())
            self.correct=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Dropout(.10),nn.Linear(32,1))
            with torch.no_grad():
                self.correct[-1].weight.mul_(.10)
                self.correct[-1].bias.zero_()
        def forward(self,z,f,b):
            # Time encoder first, message passing over node embeddings second.
            h=torch.cat([self.temporal(z),self.summary(f)],dim=-1)
            g=torch.matmul(A,h); q=torch.matmul(C,h)
            return self.correct(torch.cat([h,g,q],dim=-1)).squeeze(-1)+b
    model=Model()
    params=list(model.parameters())
    first=[torch.zeros_like(p) for p in params]; second=[torch.zeros_like(p) for p in params]
    step=0
    best=(-np.inf,None,0)
    def predict(ids):
        model.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(model(Z[k],F[k],B[k])).cpu().numpy()
              for k in np.array_split(ids,max(1,int(np.ceil(len(ids)/32))))],axis=0)
    for epoch in range(1,epochs+1):
        model.train(); order=rng.permutation(tr)
        for ids in np.array_split(order,max(1,int(np.ceil(len(order)/32)))):
            model.zero_grad(set_to_none=True)
            logits=model(Z[ids],F[ids],B[ids])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,Y[ids])
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.0)
            # Standard decoupled-weight-decay Adam update (no compiled optimizer).
            step+=1
            with torch.no_grad():
                for p,m,v in zip(params,first,second):
                    if p.grad is None:continue
                    g=p.grad; m.mul_(.9).add_(g,alpha=.1); v.mul_(.999).addcmul_(g,g,value=.001)
                    p.mul_(1-.002*.001);p.addcdiv_(m/(1-.9**step),(v/(1-.999**step)).sqrt().add_(1e-8),value=-.002)
        pv=predict(va);ap=average_precision_score(y[va].ravel(),pv.ravel())
        if ap>best[0]+1e-6:best=(float(ap),{k:v.detach().clone() for k,v in model.state_dict().items()},epoch)
        if epoch-best[2]>=5:break
    model.load_state_dict(best[1]);return predict(va),predict(te),best[2]

def run(data, seeds=SEEDS, epochs=18):
    days,c,nodes,raw,benchmark=data
    X,base,seasonal,y,tr,va,te,threshold,features,graph_ops=build(c,days,nodes,raw)
    if not np.allclose(threshold,benchmark):
        raise ValueError('Reconstructed thresholds do not match original model')
    rows=[]; scores={}
    seq=np.zeros((len(days),len(nodes),LOOKBACK),np.float32)
    for t in range(LOOKBACK-1,len(days)):
        seq[t]=(np.log1p(2*c[t-LOOKBACK+1:t+1])-np.log1p(threshold)[None,:]).T
    periods={'development_2025':np.flatnonzero(days[te].year==2025)}
    if len(days)>731:
        periods['exploratory_jan_jul_2026']=np.flatnonzero((days[te].year==2026)&(days[te]<=pd.Timestamp('2026-07-29')))
        periods['exploratory_jan_sep_2026']=np.flatnonzero((days[te].year==2026)&(days[te]<=pd.Timestamp('2026-09-28')))
        assert [len(periods[k]) for k in periods]==[108,210,271]
    node_masks={part:np.ones(len(nodes),bool) for part in periods}
    if days[-1]>=pd.Timestamp('2026-11-30'):
        new_idx=np.flatnonzero(days[te]>=pd.Timestamp('2026-10-01'))
        assert len(new_idx)==59
        periods['new_oct_nov_stable_categories']=new_idx
        periods['new_oct_nov_all_category_source_break_diagnostic']=new_idx
        node_masks['new_oct_nov_stable_categories']=np.array([c in {'HEAT/HOT WATER','Street Condition'} for _,c in nodes])
        node_masks['new_oct_nov_all_category_source_break_diagnostic']=np.ones(len(nodes),bool)
        assert node_masks['new_oct_nov_stable_categories'].sum()==40
    def add(name,seed,pv,pt,epoch=None):
        t=optimize_threshold(y[va],pv)
        rows.append({'model':name,'seed':seed,'epoch':epoch,
                     'validation':metric(y[va],pv,t),**{part:metric(y[te][ix][:,node_masks[part]],pt[ix][:,node_masks[part]],t) for part,ix in periods.items()}})
        scores[(name,seed)]=pt
    # Fit a probability map on training only; ranking remains identical to
    # raw persistence if fitted slope is positive.
    for name,margin in [('Persistence',base),('Weekly seasonal',seasonal)]:
        model=LogisticRegression(max_iter=500,random_state=0).fit(
            margin[tr].reshape(-1,1),y[tr].ravel())
        assert model.coef_.item()>0
        prob=model.predict_proba(margin.reshape(-1,1))[:,1].reshape(margin.shape)
        add(name,0,prob[va],prob[te])
        if name=='Persistence':
            base_logit=model.decision_function(margin.reshape(-1,1)).reshape(margin.shape).astype(np.float32)
    with threadpool_limits(limits=2):
        # One fixed non-graph and spatial boosted-tree recipe; same features,
        # same model parameters, only graph operator changes.
        for topology in ['identity','geographic']:
            xx=X[topology]; gb=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,
                learning_rate=.05,l2_regularization=1.,early_stopping=False,random_state=42)
            gb.fit(xx[tr].reshape(-1,xx.shape[-1]),y[tr].ravel())
            pv=gb.predict_proba(xx[va].reshape(-1,xx.shape[-1]))[:,1].reshape(y[va].shape)
            pt=gb.predict_proba(xx[te].reshape(-1,xx.shape[-1]))[:,1].reshape(y[te].shape)
            add('HistGB '+topology,0,pv,pt)
        # One seed per matched topology first; all seeds predeclared.
        for seed in seeds:
            for topology in ['identity','geographic','category_shuffle']:
                pv,pt,epoch=fit_learned(seq,features,y,tr,va,te,base_logit,graph_ops[topology],seed,epochs)
                add('Learned temporal residual STGNN '+topology,seed,pv,pt,epoch)
            pv,pt,epoch=fit_learned(seq,features,y,tr,va,te,base_logit,graph_ops['geographic'],seed,epochs,residual=False)
            add('Learned temporal STGNN geographic, no residual',seed,pv,pt,epoch)
    summary=[]
    for name in dict.fromkeys(r['model'] for r in rows):
        r=[z for z in rows if z['model']==name]
        s={'model':name,'n_runs':len(r)}
        for part in ['validation',*periods]:
            s[part]={k:float(np.mean([z[part][k] for z in r]))
                for k in ['ap','f1','precision','recall','brier']}
            s[part]['ap_sd']=float(np.std([z[part]['ap'] for z in r],ddof=1)) if len(r)>1 else None
        summary.append(s)
    # Paired contiguous-date bootstrap: conditional on fixed trained seeds and
    # frozen nodes. Selection is via validation only; no bootstrap reselection.
    rng=np.random.default_rng(410)
    ii_period=periods.get('exploratory_jan_jul_2026',periods['development_2025'])
    block=14; date_count=len(ii_period); boot=[]
    gg=np.mean([scores[('Learned temporal residual STGNN geographic',s)] for s in seeds],axis=0)
    ii=np.mean([scores[('Learned temporal residual STGNN identity',s)] for s in seeds],axis=0)
    gg=gg[ii_period]; ii=ii[ii_period]; yb=y[te][ii_period]
    for _ in range(200):
        starts=rng.integers(0,date_count-block+1,size=int(np.ceil(date_count/block)))
        ind=np.concatenate([np.arange(i,i+block) for i in starts])[:date_count]
        if len(np.unique(yb[ind]))==2:
            boot.append(average_precision_score(yb[ind].ravel(),gg[ind].ravel())-
                        average_precision_score(yb[ind].ravel(),ii[ind].ravel()))
    ci={'statistic':'AP of seed-averaged predictions: spatial minus identity',
        'delta':float(average_precision_score(yb.ravel(),gg.ravel())-average_precision_score(yb.ravel(),ii.ravel())),
        'block_days':block,'replicates':len(boot),
        'percentile_95_ci':np.quantile(boot,[.025,.975]).tolist()}
    new_ci={}
    if 'new_oct_nov_stable_categories' in periods:
        part='new_oct_nov_stable_categories'; ix=periods[part]; mask=node_masks[part]
        yy=y[te][ix][:,mask]
        geo_name=next(k[0] for k in scores if 'geographic' in k[0] and ('Residual graph-temporal' in k[0] or 'Learned temporal residual STGNN' in k[0]))
        id_name=geo_name.replace('geographic','identity')
        g=np.mean([scores[(geo_name,s)][ix][:,mask] for s in seeds],axis=0)
        comparators={id_name:np.mean([scores[(id_name,s)][ix][:,mask] for s in seeds],axis=0),'Persistence':scores[('Persistence',0)][ix][:,mask]}
        for name,comp in comparators.items():
            samples=[]; rng2=np.random.default_rng(410); n=len(ix); block=14
            for _ in range(200):
                starts=rng2.integers(0,n-block+1,size=int(np.ceil(n/block)))
                jj=np.concatenate([np.arange(q,q+block) for q in starts])[:n]
                if len(np.unique(yy[jj]))==2:samples.append(average_precision_score(yy[jj].ravel(),g[jj].ravel())-average_precision_score(yy[jj].ravel(),comp[jj].ravel()))
            new_ci[name]={'delta_AP':float(average_precision_score(yy.ravel(),g.ravel())-average_precision_score(yy.ravel(),comp.ravel())), 'percentile_95_ci':np.quantile(samples,[.025,.975]).tolist(),'replicates':len(samples),'block_days':block,'interpretation':'conditional on frozen nodes/seeds; only 59 days'}
    return {'status':STATUS,'source':'NYC 311 aggregate CSV; check recorded SHA-256 against project manifest',
        'graph_weights':'frozen historic raw geographic weights from src.data.load_data',
        'nodes':len(nodes),'days':len(days),'seed_list':list(seeds),'max_epochs':epochs,
        'split':{k:{'n_anchors':len(ix),'start':str(days[ix[0]].date()),'end':str(days[ix[-1]].date()),
                    'prevalence':float(y[ix].mean())} for k,ix in [('train',tr),('validation',va),('development_2025',te[periods['development_2025']])]},
        'environment':{'python':platform.python_version(),'numpy':np.__version__,
                       'sklearn':__import__('sklearn').__version__,'pandas':pd.__version__,'torch':__import__('torch').__version__},
        'summary':summary,'per_seed':rows,'conditional_paired_bootstrap':ci,'new_stable_category_bootstrap':new_ci}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--past',required=True)
    p.add_argument('--future',help='Optional already-inspected Jan–Sep 2026 aggregate CSV')
    p.add_argument('--new-snapshot',help='Previously uninspected official Oct–Nov 2026 CSV; specify only after freezing methods')
    p.add_argument('--output',default=None,help='Optional output JSON path')
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--epochs',type=int,default=18)
    a=p.parse_args()
    data,hashes=read_archives(a.past,a.future,a.new_snapshot)
    result=run(data,a.seeds,a.epochs);result.update(hashes)
    payload=json.dumps(result,indent=2)
    if a.output:
        path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(payload+'\n')
    print(payload)

if __name__=='__main__':
    main()
