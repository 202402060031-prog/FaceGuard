import sys, unittest, json, io
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core import FaceModel, GateLogic, read_logs, demo_logs

class TestCore(unittest.TestCase):
    def test_grant_after_5_and_cooldown(self):
        g=GateLogic()
        for i in range(4): self.assertIsNone(g.step("Match","Demo",i*.1))
        self.assertEqual(g.step("Match","Demo",.4),"Granted")
        for i in range(5): self.assertIsNone(g.step("Match","Demo",.5+i*.1))
        self.assertEqual(g.step("Match","Demo",6.5),"Granted")
    def test_denial_after_10(self):
        g=GateLogic()
        for i in range(9): self.assertIsNone(g.step("Unknown","Unknown",i*.1))
        self.assertEqual(g.step("Unknown","Unknown",.9),"Denied")
    def test_resets(self):
        g=GateLogic()
        for _ in range(4): g.step("Match","A",0)
        self.assertIsNone(g.step("Match","B",1))
        self.assertIsNone(g.step("No face",None,2))
        self.assertEqual(g.good,0)
        self.assertEqual(g.bad,0)
    def test_log(self):
        d=read_logs(io.BytesIO(b"Demo,2026-01-15 09:00:00,Granted\nUnknown,2026-01-15 09:00:01,Denied\n"))
        self.assertEqual(list(d.Status),["Granted","Denied"])
        self.assertEqual(len(demo_logs()),8)
    @unittest.skipUnless((ROOT/"private_data"/"trainer.yml").exists(),"Private model not packaged")
    def test_real_model(self):
        p=ROOT/"private_data"
        m=FaceModel(p/"trainer.yml",json.loads((p/"labels.json").read_text()))
        self.assertEqual(m.details["samples"],80)
        self.assertEqual(m.details["people"],1)
        result,_=m.assess(np.zeros((480,640,3),np.uint8))
        self.assertEqual(result["state"],"No face")
        d=read_logs(p/"access_log.csv")
        self.assertEqual(len(d),12)
        self.assertEqual(sum(d.Status=="Granted"),10)

if __name__=="__main__": unittest.main()
