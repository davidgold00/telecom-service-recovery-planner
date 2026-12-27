"""Rank a user-supplied local active cohort for a research-only review queue."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
from benchmark import FEATURES, SEED, URL, fit_choose, logit, partition, read_data, slots, transform
from review import review, model as model_review


def queue(raw,rows,assumptions,mode="rules",model_name="qwen2.5:3b"):
    x,y,groups=read_data(raw)
    train,tune,_=partition(x,y,groups)
    tie=np.random.default_rng(SEED).permutation(len(y))
    models,_=fit_choose(x,y,train,tune,tie)
    # The benchmark gate was met on this single holdout; not a production model.
    model,logged,cal=models["boost"]
    if not isinstance(rows,list) or not rows or any(type(row) is not dict or set(row)!=set(FEATURES) for row in rows):
        raise ValueError("Supply an array of complete eligible feature objects, without IDs or labels")
    q=pd.DataFrame(rows,columns=FEATURES)
    if any(type(v) not in (int,float) for row in rows for v in row.values()) or not np.isfinite(q.to_numpy()).all() or (q<0).any().any():
        raise ValueError("Invalid feature data")
    if not q["Complains"].isin([0,1]).all() or not q["Tariff Plan"].isin([1,2]).all() or not q["Charge Amount"].isin(range(10)).all() or not np.equal(q.to_numpy(),np.floor(q.to_numpy())).all():
        raise ValueError("Invalid codes or noninteger feature counts")
    if set(assumptions)!={"contact_cost","retained_margin","conditional_save_rate"}:raise ValueError("Expected explicit assumed economics")
    p=model.predict_proba(transform(q,logged))[:,1]
    risk=cal.predict_proba(logit(p)[:,None])[:,1] if cal else p
    chosen=slots(p,np.random.default_rng(SEED).permutation(len(q)))
    # Return only selected local review cards, with local positions (not source data).
    return {"scope":"research only; eligibility asserted by local user; no external transmission",
            "rows":len(q),"slots":len(chosen),"calibrated":cal is not None,
            "reviews":[{"local_position":int(i),"review":review({"complaint":int(q.iloc[i]["Complains"]),
             "call_failures":int(q.iloc[i]["Call Failure"]),"risk":float(risk[i]),"selected":True,
             **assumptions},mode,lambda c:model_review(c,model_name))} for i in chosen]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--mode",choices=["manual","rules","model"],default="rules")
    p.add_argument("--model",default="qwen2.5:3b")
    a=p.parse_args()
    payload=json.loads(a.input.read_text())
    if payload.get("confirmed_active_at_decision_time") is not True:
        p.error("Active cohort confirmation required; do not submit personal IDs")
    if a.archive:raw=a.archive.read_bytes()
    else:
        with urlopen(URL,timeout=45) as response:raw=response.read()
    print(json.dumps(queue(raw,payload["rows"],payload["assumptions"],a.mode,a.model),indent=2))

if __name__=="__main__":main()
