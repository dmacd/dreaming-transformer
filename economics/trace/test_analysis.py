import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from economics.protocol import save_json
from .analysis import Analysis
from .budget import end_of_queue
from .collect import verify
from .stream import Group,Visit


class MeasurementTests(unittest.TestCase):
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
            self.assertFalse(r["feasible"])
            self.assertEqual(r["seconds"],4.)
            self.assertEqual(r["inclusive_fpe"],8.)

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
