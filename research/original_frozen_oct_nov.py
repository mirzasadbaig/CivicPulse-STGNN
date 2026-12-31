"""One-shot evaluation of original seed-42 archived checkpoint, no training or tuning.
Current snapshot of NYC 311 October-November: held-out after model family predeclared.
Stable labels predeclared by August/September data quality issue; exact names required in each 7-day block.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from src.data import load_data,windows
from src.model import GCNGRU
from src.experiment import predict,score
from frozen_2026_eval import no_graph_feature,read_future_counts,build_external_features
from sklearn.metrics import average_precision_score,f1_score
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--past',required=True,type=Path)
parser.add_argument('--future',required=True,type=Path)
parser.add_argument('--new-snapshot',required=True,type=Path)
parser.add_argument('--checkpoint',required=True,type=Path)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
past,future,new,ck=args.past,args.future,args.new_snapshot,args.checkpoint
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(past)=='5f98e176da8168a4b5dbc409c958b5c58322d835d43ad8f96cd289110d012fec'
assert sha(future)=='e442a3de8c0dd7652418816a28b0c118220b8921be910521cba163e8c25f8afe'
assert sha(new)=='e27b8382f016df2f082933baea9cad480fa7181e5ee638775d3fa6a57aea2466'
ds=no_graph_feature(load_data(str(past)))
with torch.serialization.safe_globals([np.ndarray,np._core.multiarray._reconstruct,np.dtype,np.dtypes.Float32DType]):
    d=torch.load(ck,map_location='cpu',weights_only=True)
assert d['seed']==42 and ds.feature_names==d['feature_names'] and ds.nodes==d['frozen_nodes']
assert np.allclose(ds.adj,d['frozen_graph_adj'],rtol=1e-6,atol=1e-7) and np.array_equal(ds.threshold_counts,d['frozen_threshold_counts'])
# Use exact saved adjacency, not recalculated float-rounded version.
ds.adj=d['frozen_graph_adj']
m=GCNGRU(len(ds.feature_names),hidden=32);m.load_state_dict(d['model_state_dict']);m.eval()
threshold=float(d['validation_probability_threshold'])
d26,c26,_,_,_=read_future_counts(str(future),ds)
df=pd.read_csv(new,dtype={'incident_zip':str})
df.day=pd.to_datetime(df.day,errors='coerce').dt.normalize()
df.incident_zip=df.incident_zip.str.strip().str.zfill(5)
for col in ['n','lat','lon']:df[col]=pd.to_numeric(df[col],errors='coerce')
df=df.dropna(subset=['day','incident_zip','complaint_type','n','lat','lon'])
df=df[df.incident_zip.str.fullmatch(r'\d{5}') & (df.n>=0)&df.lat.between(40,42)&df.lon.between(-75,-72)].copy()
new_dates=pd.date_range('2026-10-01','2026-11-30')
assert set(df.source)=={ds.source} and df.day.min()==new_dates[0] and df.day.max()==new_dates[-1]
assert pd.DatetimeIndex(df.day.unique()).sort_values().equals(new_dates)
stable=['HEAT/HOT WATER','Street Condition']
coverage={cat:[int(df[(df.complaint_type==cat)&(df.day>=new_dates[k])&(df.day<=new_dates[min(k+6,len(new_dates)-1)])].n.sum()) for k in range(0,len(new_dates),7)] for cat in stable}
assert all(all(n>0 for n in x) for x in coverage.values()),'Stable coverage rule failed'
nodemap={tuple(x):i for i,x in enumerate(ds.nodes)}; tmap={d:i for i,d in enumerate(new_dates)}
cnew=np.zeros((len(new_dates),len(nodemap)),dtype=np.float32)
for (date,z,c),n in df.groupby(['day','incident_zip','complaint_type']).n.sum().items():
    j=nodemap.get((z,c))
    if j is not None:cnew[tmap[date],j]=n
dates,counts,all_x,err=build_external_features(ds,d26.append(new_dates),np.concatenate([c26,cnew]))
assert err<1e-4
adj=torch.tensor(ds.adj)
modes=[('Jan-Sep archived diagnostic','2026-01-01','2026-09-28',np.ones(len(ds.nodes),dtype=bool)),('Jan-Jul archived diagnostic','2026-01-01','2026-07-29',np.ones(len(ds.nodes),dtype=bool)),('Oct-Nov stable categories','2026-10-01','2026-11-28',np.array([c in stable for _,c in ds.nodes])),('Oct-Nov all categories source-break diagnostic','2026-10-01','2026-11-28',np.ones(len(ds.nodes),dtype=bool))]
rows=[]
for name,first,last,mask in modes:
    anchors=np.flatnonzero((dates>=pd.Timestamp(first))&(dates<=pd.Timestamp(last)))
    y=(counts[anchors+1]+counts[anchors+2]>ds.threshold_counts[None,:]).astype(np.float32)
    p=predict(m,windows(all_x,anchors,28),adj,torch.device('cpu'),16)
    row={'period':name,'seed':42,'threshold':threshold,'anchors':int(len(anchors)),'nodes':int(mask.sum()),'cases':int(y[:,mask].size),'AP':float(average_precision_score(y[:,mask].ravel(),p[:,mask].ravel().astype(np.float64))),'F1':float(f1_score(y[:,mask].ravel(),(p[:,mask].ravel()>=threshold).astype(int),zero_division=0))}
    rows.append(row)
    print(row,flush=True)
out={'model':'original archived GCN-GRU, seed 42 only','checkpoint_sha256':sha(ck),'new_snapshot_sha256':sha(new),'archive_validation_threshold':threshold,'coverage_rule':'Both predeclared exact labels occur across city in each chronological 7-day block (last partial included).','coverage_counts':coverage,'rows':rows,'warning':'Jan-Jul / Jan-Sep already examined; Oct-Nov new snapshot has short horizon; no tuning or retraining.'}
if args.output:
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
