import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from economics.protocol import save_json
from .analysis import Analysis
from .budget import end_of_queue
from .collect import verify
from .stream import Group,Visit


class MeasurementTests(unittest.TestCase):
    def test_confirmation_retries_a_worker_that_never_started(self):
        with patch.dict(os.environ,{"TRACE_DEADLINE":"1796306400"}):
            from . import campaign
        with TemporaryDirectory() as tmp:
            root=Path(tmp);save_json(root/"frozen.json",dict(reference={"rate":1e-5},selected={"replay":0}))
            profile={"per_seed_seconds":{"101":60}}
            budget=dict(profiles={"replay-0":profile,"replay-1":profile},analysis_reserve_seconds=3000)
            refused={"label":"confirm-replay-101","status":"active-external-load","seconds":0}
            done={"label":"confirm-replay-101","status":"complete","seconds":60}
            with (
                patch.object(campaign,"RESULTS",root),
                patch.object(campaign,"CONFIRM",(101,)),
                patch.object(campaign,"SOURCES",()),
                patch.object(campaign,"END",1e12),
                patch.object(campaign,"dispatch",side_effect=[[refused],[done]]) as dispatch,
            ):
                records=campaign.confirm(budget)
            self.assertEqual(records,[refused,done])
            self.assertEqual(dispatch.call_args_list[0].args[0],dispatch.call_args_list[1].args[0])

    def test_transient_loss_survives_full_recovery(self):
        name="FOMC"
        groups=tuple(Group(str(i),f"q{i}",("A",)) for i in range(4))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"trajectories/confirmation/replay-0/101"
            path.mkdir(parents=True)
            plan=Analysis.__new__(Analysis)
            plan.root,plan.seed,plan.draws=root,101,0
            plan.groups={name:{g.id:g for g in groups}}
            plan.ids=plan.small={name:tuple(g.id for g in groups)}
            plan.index={name:{g.id:i for i,g in enumerate(groups)}}
            plan.weights={name:np.ones((1,4))}
            plan.schedule=tuple(Visit(t,name,t,(t,)) for t in (1,2,3))
            plan.stream=SimpleNamespace(deployed=lambda schedule,t,seed:[(name,g) for g in groups]*8,
                                        audits=lambda schedule,t:{name:groups})
            plan.reference=lambda rate:{name:{k:{g.id:float(k!=0)*100 for g in groups} for k in (0,1,3)}}
            event=dict(ledger="deployed",component="reader_inference",occupied_seconds=1.,inclusive_fpe=2.,arithmetic_fpe=3.)
            save_json(path/"start.json",{"events":[event]})
            save_json(path/"committed.json",{"stage":3})
            for v in plan.schedule:
                rows=[dict(source=name,id=g.id,text="B" if v.stage==2 and i<2 else "A") for i,g in enumerate(groups)]
                data=dict(stage=v.stage,source=name,visit=v.visit,rows=v.rows,events=[event],trace={"incoming_tokens":20},
                          service=rows*8,audits=rows)
                with gzip.open(path/f"stage-{v.stage:02d}.json.gz","wt") as f:
                    json.dump(data,f)
            r=plan.trajectory("confirmation","replay",0,3,dict(rate=3e-5,required=["FOMC/1","FOMC/3"]))
            self.assertEqual(r["first_violation"],dict(arrival=2,source=name,reason="retention"))
            self.assertEqual(r["details"][-1]["scores"][name]["full"],100.)
            self.assertEqual(r["details"][-1]["worst_retention"],50.)
            self.assertEqual(r["first_bound_miss"]["source"],name)
            self.assertEqual(r["first_bound_miss"]["drop"],50.)
            self.assertIsNone(r["first_measurement_gap"])
            self.assertFalse(r["feasible"])
            self.assertEqual(r["seconds"],4.)
            self.assertEqual(r["inclusive_fpe"],8.)
            refs=plan.reference(3e-5)
            refs[name][3]={g.id:0. for g in groups}
            plan.reference=lambda rate:refs
            with_gap=plan.trajectory("confirmation","replay",0,3,dict(rate=3e-5,required=["FOMC/1","FOMC/3"]))
            self.assertEqual(with_gap["first_bound_miss"],r["first_bound_miss"])
            self.assertEqual(with_gap["first_measurement_gap"],dict(arrival=3,source=name,visit=3,reason="unresolved reference"))

    def test_delivery_checksums_and_parallel_makespan(self):
        self.assertEqual(end_of_queue([12,8,4,3],2),15)
        with TemporaryDirectory() as tmp:
            p=Path(tmp);(p/"report.pdf").write_bytes(b"pdf");(p/"summary.json").write_text("{}")
            (p/"SHA256SUMS").write_text(sha256(b"pdf").hexdigest()+"  report.pdf\n")
            verify(p)
            (p/"report.pdf").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                verify(p)


if __name__=="__main__":
    unittest.main()
