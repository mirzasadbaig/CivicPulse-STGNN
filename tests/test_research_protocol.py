"""Software-only tests for frozen research preprocessing (not empirical results)."""
import numpy as np
import pandas as pd
from research.persistence_graph_summary import build, LOOKBACK

def synthetic():
    rng=np.random.default_rng(29)
    days=pd.date_range('2024-01-01','2026-02-28')
    nodes=[(str(z),c) for z in range(20) for c in ['A','B','C','D']]
    counts=rng.poisson(3,(len(days),len(nodes))).astype(np.float32)
    raw=np.zeros((80,80),np.float32)
    for z in range(20):
        for c in range(4):
            i=z*4+c
            for j in range(z*4,z*4+4):
                if i!=j: raw[i,j]=.25
            q=((z+1)%20)*4+c
            raw[i,q]=raw[q,i]=.4
    return days,counts,nodes,raw

def test_heldout_perturbation_cannot_change_training_or_validation():
    days,counts,nodes,raw=synthetic()
    result=build(counts,days,nodes,raw)
    X,p,s,y,tr,va,te,threshold=result
    # Perturb every 2026 observation, including future target days.
    changed=counts.copy(); changed[731:]+=99
    X2,p2,s2,y2,tr2,va2,te2,threshold2=build(changed,days,nodes,raw)
    for a,b in [(tr,tr2),(va,va2),(te,te2),(threshold,threshold2),(y[tr],y2[tr]),(y[va],y2[va]),(p[tr],p2[tr]),(p[va],p2[va])]:
        np.testing.assert_array_equal(a,b)
    for k in X:
        assert X[k].shape==X['identity'].shape
        np.testing.assert_array_equal(X[k][tr],X2[k][tr])
        np.testing.assert_array_equal(X[k][va],X2[k][va])
    assert np.any(y[te]!=y2[te])
    assert tr[-1]+2<va[0]
    assert va[-1]+2<te[0]

def test_targets_match_strict_48_hour_training_quantiles():
    days,counts,nodes,raw=synthetic()
    X,p,s,y,tr,va,te,threshold=build(counts,days,nodes,raw)
    expect=np.quantile(counts[tr+1]+counts[tr+2],.75,axis=0)
    np.testing.assert_array_equal(threshold,expect)
    for ix in [tr,va,te]:
        np.testing.assert_array_equal(y[ix],(counts[ix+1]+counts[ix+2]>threshold[None,:]).astype(np.int8))
