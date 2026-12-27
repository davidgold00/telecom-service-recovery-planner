"""Local review cards with constrained optional model suggestions and explicit assumptions."""
import argparse
import json
import math
from pathlib import Path
from urllib.request import Request,urlopen

FIELDS={"complaint","call_failures","risk","selected","contact_cost","retained_margin","conditional_save_rate"}
DEMO={"complaint":1,"call_failures":4,"risk":.35,"selected":True,"contact_cost":8,"retained_margin":100,"conditional_save_rate":.25}
ACTIONS={"service_investigation","retention_contact_review","monitor"}


def card(case):
    if type(case) is not dict or set(case)!=FIELDS:raise ValueError("Unexpected inputs")
    if type(case["selected"]) is not bool or type(case["complaint"]) is not int or case["complaint"] not in (0,1):
        raise ValueError("Invalid status or complaint flag")
    for k in FIELDS-{"selected","complaint"}:
        v=case[k]
        if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError(f"Invalid {k}")
    if case["risk"]>1 or case["conditional_save_rate"]>1 or not float(case["call_failures"]).is_integer():
        raise ValueError("Invalid probability or failure count")
    p=case["risk"]; margin=case["retained_margin"]; cost=case["contact_cost"]; save=case["conditional_save_rate"]
    benefit=p*margin*save
    threshold=cost/(p*margin) if p*margin else None
    evidence={
       "E01":{"label":"complaint recorded in feature window","value":case["complaint"]},
       "E02":{"label":"aggregate call failure count","value":case["call_failures"]},
       "E03":{"label":"supplied estimated churn risk (not treatment effect)","value":p},
       "E04":{"label":"within fixed review queue","value":case["selected"]},
       "E05":{"label":"assumed cost per contact","value":cost},
       "E06":{"label":"assumed incremental retained margin conditional on saving","value":margin},
       "E07":{"label":"assumed conditional save probability among would-be churners","value":save},
       "E08":{"label":"hypothetical net value per attempted contact","value":benefit-cost},
    }
    allowed={"monitor":["E04"]}
    if case["selected"]:
        if case["complaint"] or case["call_failures"]>0:
            allowed["service_investigation"]=["E01","E02","E04"]
        if benefit>cost:
            allowed["retention_contact_review"]=["E03","E04","E05","E06","E07","E08"]
    return {"evidence":evidence,"allowed_actions":allowed,
            "break_even_conditional_save_rate":threshold,
            "break_even_feasible":threshold is not None and threshold<=1,
            "hypothetical_net_value":benefit-cost,"human_review_required":True,
            "limitations":["Aggregate signals do not prove a root cause.","Risk is not probability of saving.",
                           "Costs, margin and save rate are assumptions; charge code is not money.",
                           "No contact, service change or discount is automatically initiated."]}


def deterministic(c):
    allowed=c["allowed_actions"]
    action=next(a for a in ("service_investigation","retention_contact_review","monitor") if a in allowed)
    return {"action":action,"citations":allowed[action]}


def verify(c,proposal):
    if type(proposal) is not dict or set(proposal)!={"action","citations"}:
        raise ValueError("Expected action and evidence IDs only")
    if type(proposal["action"]) is not str or proposal["action"] not in c["allowed_actions"]:
        raise ValueError("Action outside evidence gate")
    expected=c["allowed_actions"][proposal["action"]]
    if type(proposal["citations"]) is not list or any(type(v) is not str for v in proposal["citations"]) or sorted(proposal["citations"])!=sorted(expected):
        raise ValueError("Evidence mismatch")
    return proposal


def model(c,name):
    payload=json.dumps({"model":name,"messages":[
      {"role":"system","content":"Propose one allowed review action from supplied evidence. Return JSON exactly {action,citations}. Use the full required citation list for that action. No free prose. Never infer a cause or intervention effect."},
      {"role":"user","content":json.dumps(c)}],"format":"json","stream":False,"options":{"temperature":0}}).encode()
    with urlopen(Request("http://127.0.0.1:11434/api/chat",payload,{"Content-Type":"application/json"}),timeout=90) as response:
        return json.loads(json.loads(response.read())["message"]["content"])


def review(case,mode,call=None):
    c=card(case)
    if mode=="manual":return {"status":"manual_review",**c}
    if mode=="model":
        try:proposal=verify(c,call(c))
        except (OSError,ValueError,TypeError,KeyError):return {"status":"agent_unavailable_or_rejected",**c}
    else:proposal=verify(c,deterministic(c))
    return {"status":"needs_human_review","proposal":proposal,**c}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--case",type=Path)
    parser.add_argument("--mode",choices=["manual","rules","model"],default="rules")
    parser.add_argument("--model",default="qwen2.5:3b")
    a=parser.parse_args()
    out=review(json.loads(a.case.read_text()) if a.case else DEMO,a.mode,lambda c:model(c,a.model))
    out["input_scope"]="user-supplied case and assumptions" if a.case else "fictional example; risk is assumed, not model-scored"
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
