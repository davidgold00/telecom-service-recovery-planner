import unittest
import numpy as np
import pandas as pd
from benchmark import FEATURES, partition, paired, slots, transform
from review import DEMO,card,review,verify

class Workflow(unittest.TestCase):
    def test_group_split(self):
        groups=np.repeat(np.arange(50),2)
        y=np.tile([0,1],50)
        x=pd.DataFrame(np.zeros((100,len(FEATURES))),columns=FEATURES)
        t,v,h=partition(x,y,groups)
        self.assertEqual(len(set(t)|set(v)|set(h)),100)
        self.assertFalse(set(groups[t])&set(groups[h]))
    def test_capacity_and_stable_ties(self):
        self.assertEqual(list(slots([.5]*10,np.arange(9,-1,-1))),[9,8])
        self.assertEqual(len(slots([1]*4,np.arange(4))),0)
    def test_log_transform_excludes_codes(self):
        x=pd.DataFrame([[2]*len(FEATURES)],columns=FEATURES)
        self.assertEqual(transform(x,True)["Tariff Plan"].iloc[0],2)
        self.assertAlmostEqual(transform(x,True)["Call Failure"].iloc[0],np.log(3))
    def test_paired_counts(self):
        out=paired(np.array([1,1,0,1]),np.arange(4),[0,1],[0,2])
        self.assertEqual(out["difference"],1);self.assertEqual(out["both_churn"],1)
    def test_economic_math(self):
        c=card(DEMO)
        self.assertAlmostEqual(c["hypothetical_net_value"],.75)
        self.assertAlmostEqual(c["break_even_conditional_save_rate"],8/35)
    def test_no_risk_or_margin_rejects_contact(self):
        c=card(dict(DEMO,risk=0))
        self.assertFalse(c["break_even_feasible"])
        self.assertNotIn("retention_contact_review",c["allowed_actions"])
    def test_not_selected(self):
        self.assertEqual(review(dict(DEMO,selected=False),"rules")["proposal"]["action"],"monitor")
    def test_evidence_gate(self):
        with self.assertRaises(ValueError):verify(card(DEMO),{"action":"service_investigation","citations":["E99"]})
    def test_timeout_returns_manual_card(self):
        def fail(c):raise TimeoutError()
        out=review(DEMO,"model",fail)
        self.assertNotIn("proposal",out);self.assertEqual(len(out["evidence"]),8)
    def test_bad_model_proposal_returns_manual(self):
        out=review(DEMO,"model",lambda c:{"action":"contact","citations":[]})
        self.assertNotIn("proposal",out)
    def test_manual_no_proposal(self):
        self.assertNotIn("proposal",review(DEMO,"manual"))
    def test_nonfinite_and_invalid_probabilities(self):
        for case in [dict(DEMO,risk=float("nan")),dict(DEMO,risk=2),dict(DEMO,conditional_save_rate=2)]:
            with self.assertRaises(ValueError):card(case)

if __name__=="__main__":unittest.main()
