"""Reproducible fixed-capacity churn prioritization; no customer records exported."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL="https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
SHA="696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66"
SEED=20261227
FEATURES=["Call Failure","Complains","Subscription Length","Charge Amount","Seconds of Use",
          "Frequency of use","Frequency of SMS","Distinct Called Numbers","Tariff Plan"]
LOG_COLS=["Call Failure","Subscription Length","Seconds of Use","Frequency of use","Frequency of SMS","Distinct Called Numbers"]


def read_data(raw):
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("Unexpected UCI archive digest. Review source changes before proceeding.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        frame=pd.read_csv(z.open("Customer Churn.csv"))
    frame.columns=[" ".join(c.split()) for c in frame.columns]
    if frame.shape!=(3150,14) or frame.isna().any().any() or not set(frame.Status.unique())<={1,2} or not set(frame.Churn.unique())<={0,1}:
        raise ValueError("Unexpected data schema")
    active=frame[frame.Status==1].reset_index(drop=True)
    x=active[FEATURES].copy()
    y=active.Churn.to_numpy()
    if not np.isfinite(x).all().all() or (x<0).any().any():
        raise ValueError("Invalid feature value")
    group=pd.factorize(pd.MultiIndex.from_frame(x))[0]
    return x,y,group


def partition(x,y,groups):
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,groups))
    test=folds[0][1]
    tune=folds[1][1]
    train=np.concatenate([folds[i][1] for i in (2,3,4)])
    assert len(set(np.concatenate([train,tune,test])))==len(y)
    assert not set(groups[train]) & set(groups[tune])
    assert not set(groups[train]) & set(groups[test])
    assert not set(groups[tune]) & set(groups[test])
    return train,tune,test


def slots(scores,tie):
    n=len(scores)//5
    return np.lexsort((tie,-np.asarray(scores)))[:n]


def complaint_score(x):
    # integer lexicographic ordering; fixed scale larger than observed secondary range.
    return (1e10*x["Complains"]-1e5*x["Frequency of use"]+x["Call Failure"]).to_numpy()


def transform(x,logged):
    result=x.copy().astype(float)
    if logged: result.loc[:,LOG_COLS]=np.log1p(result[LOG_COLS])
    return result


def validation(scores,y,tie):
    return int(y[slots(scores,tie)].sum()),float(average_precision_score(y,scores))


def fit_choose(x,y,train,tune,tie):
    records={}
    best={}
    for family in ("logistic","boost"):
        options=[]
        if family=="logistic":
            options=[(logged,c) for logged in (False,True) for c in (.01,.1,1.,10.)]
        else:
            options=[(leaf,l2) for leaf in (3,7,15) for l2 in (.1,2.)]
        candidates=[]
        for setting in options:
            if family=="logistic":
                logged,c=setting
                model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=SEED))
            else:
                logged=False
                leaf,l2=setting
                model=HistGradientBoostingClassifier(max_leaf_nodes=leaf,l2_regularization=l2,max_iter=100,
                    min_samples_leaf=20,learning_rate=.05,random_state=SEED,early_stopping=False)
            model.fit(transform(x.iloc[train],logged),y[train])
            scores=model.predict_proba(transform(x.iloc[tune],logged))[:,1]
            metric=validation(scores,y[tune],tie[tune])
            candidates.append((metric,setting,model,logged,scores))
        metric,setting,model,logged,scores=max(candidates,key=lambda z:z[0])
        logits=logit(scores)
        cal=LogisticRegression(C=1e3,max_iter=2000).fit(logits[:,None],y[tune])
        monotone=bool(cal.coef_[0,0]>0)
        best[family]=(model,logged,cal if monotone else None)
        records[family]={"setting":list(setting),"validation_captures":metric[0],"validation_ap":metric[1],
                         "sigmoid_calibrated":monotone,
                         "candidates":[{"setting":list(z[1]),"captures":z[0][0],"ap":z[0][1]} for z in candidates]}
    return best,records


def logit(p):
    p=np.clip(p,1e-8,1-1e-8)
    return np.log(p/(1-p))


def summarize(y,scores,prob,tie):
    selected=slots(scores,tie)
    hit=int(y[selected].sum())
    n=len(selected)
    return {"slots":n,"churn_captured":hit,"precision":hit/n,"recall":hit/int(y.sum()),
            "average_precision":float(average_precision_score(y,scores)),
            "brier":float(brier_score_loss(y,prob)) if prob is not None else None}


def paired(y,groups,sel_a,sel_b):
    a=np.zeros(len(y),dtype=bool);a[sel_a]=True
    b=np.zeros(len(y),dtype=bool);b[sel_b]=True
    delta=y*(a.astype(int)-b.astype(int))
    unique,inv=np.unique(groups,return_inverse=True)
    per_group=np.bincount(inv,weights=delta)
    rng=np.random.default_rng(SEED+1)
    draws=np.array([per_group[rng.integers(0,len(unique),len(unique))].sum() for _ in range(5000)])
    return {"difference":int(delta.sum()),"only_challenger_churn":int(y[a&~b].sum()),
            "only_baseline_churn":int(y[b&~a].sum()),"both_churn":int(y[a&b].sum()),
            "queue_overlap":int((a&b).sum()),"paired_group_bootstrap_95":[float(v) for v in np.quantile(draws,[.025,.975])]}


def run(raw):
    x,y,groups=read_data(raw)
    train,tune,test=partition(x,y,groups)
    tie=np.random.default_rng(SEED).permutation(len(y))
    best,records=fit_choose(x,y,train,tune,tie)
    complaint_tune=validation(complaint_score(x.iloc[tune]),y[tune],tie[tune])
    baseline=max(("complaint","logistic"),key=lambda family:complaint_tune if family=="complaint" else
                 (records["logistic"]["validation_captures"],records["logistic"]["validation_ap"]))
    test_scores={"complaint":complaint_score(x.iloc[test])}
    metrics={"complaint":summarize(y[test],test_scores["complaint"],None,tie[test])}
    for family,(model,logged,cal) in best.items():
        p=model.predict_proba(transform(x.iloc[test],logged))[:,1]
        calibrated=cal.predict_proba(logit(p)[:,None])[:,1] if cal else p
        test_scores[family]=p
        metrics[family]=summarize(y[test],p,calibrated,tie[test])
    comp=paired(y[test],groups[test],slots(test_scores["boost"],tie[test]),slots(test_scores[baseline],tie[test]))
    denom=metrics[baseline]["churn_captured"]
    lift=comp["difference"]/denom if denom else None
    return {"source_sha256":SHA,"active_rows":len(y),"active_churn":int(y.sum()),"unique_feature_groups":int(len(np.unique(groups))),
            "conflicting_label_groups":int(pd.DataFrame({"g":groups,"y":y}).groupby("g").y.nunique().gt(1).sum()),
            "split":{k:{"rows":len(v),"churn":int(y[v].sum()),"groups":int(len(np.unique(groups[v])))} for k,v in
                     (("train",train),("tune",tune),("test",test))},
            "validation_complaint":{"captures":complaint_tune[0],"ap":complaint_tune[1]},
            "validation_models":records,"selected_baseline":baseline,"test":metrics,"paired":comp,
            "relative_lift":lift,"release_gate":bool(lift is not None and lift>=.1 and comp["paired_group_bootstrap_95"][0]>0)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    a=parser.parse_args()
    if a.archive:raw=a.archive.read_bytes()
    else:
        with urlopen(URL,timeout=45) as response:raw=response.read()
    print(json.dumps(run(raw),indent=2,sort_keys=True))

if __name__=="__main__":main()
