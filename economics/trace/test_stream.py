import os
from pathlib import Path
from collections import Counter
import unittest
from .stream import Group,SOURCES,Stream,collect,prompt_id
from .scoring import score


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.stream=Stream.__new__(Stream)
        self.stream.train={s:[{"prompt":f"{s}/{i}","answer":"A"} for i in range(500)] for s in SOURCES}
        self.stream.panels={s:tuple(Group(f"{s}/{i}",f"p{i}",("A",)) for i in range(60)) for s in SOURCES}
        self.stream.service=self.stream.panels
        self.stream.small={s:p[:32] for s,p in self.stream.panels.items()}

    def test_fifty_single_source_arrivals(self):
        for seed in (17,101,202):
            seq=self.stream.schedule(seed)
            self.assertEqual(seq,self.stream.schedule(seed))
            self.assertEqual(len(seq),50)
            self.assertEqual([v.stage for v in seq],list(range(1,51)))
            for j in range(0,48,8):
                self.assertEqual({v.source for v in seq[j:j+8]},set(SOURCES))
            self.assertTrue(all(a.source!=b.source for a,b in zip(seq,seq[1:])))
            counts=Counter(v.source for v in seq)
            self.assertEqual(sorted(counts.values()),[6]*6+[7]*2)
            self.assertTrue(all(len(v.rows)==20 for v in seq))
            for s,n in counts.items():
                self.assertEqual(len({i for v in seq if v.source==s for i in v.rows}),n*20)

    def test_service_causality_and_audits(self):
        seq=self.stream.schedule(101)
        for t in range(1,51):
            active=seq[t-1].source
            q=self.stream.deployed(seq,t,101)
            self.assertEqual(len(q),32)
            self.assertEqual(sum(src==active for src,_ in q),32 if t==1 else 16)
            self.assertTrue(all(src in {v.source for v in seq[:t]} for src,_ in q))
            self.assertEqual(len({group.id for _,group in q}),32)
            if t in (8,24,48,50):
                self.assertTrue(all(len(g)==60 for g in self.stream.audits(seq,t).values()))

    def test_grouping_and_native_scores(self):
        self.assertEqual(prompt_id("  cafe\u0301\r\nx "),prompt_id("café\nx"))
        groups=collect([{"prompt":" p ","answer":"x"},{"prompt":"p","answer":"y"},{"prompt":"x","answer":"z"}],{prompt_id("x")})
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0].answers,("x","y"))
        self.assertEqual(score("FOMC","p","A.",("A",)),0)
        self.assertEqual(score("ScienceQA","p","A\nwhy",("A\nreason",)),100)
        self.assertEqual(score("ScienceQA","p","",("A",)),0)
        self.assertEqual(score("Py150","p","return 0",("return <NUM_LIT>","pass")),100)
        self.assertAlmostEqual(score("MeetingBank","","a a z . two",("a a f . one",)),33.33333283333334)
        self.assertAlmostEqual(score("20Minuten","A longer sentence.","Short.",("Short.",)),100)

    @unittest.skipUnless(os.environ.get("TRACE_ZIP"),"release archive not staged")
    def test_actual_disjoint_panels(self):
        p=Path(os.environ["TRACE_ZIP"])
        d,t=Stream(p),Stream(p,"test")
        train={prompt_id(r["prompt"]) for rows in d.train.values() for r in rows}
        dev={q.id for g in d.panels.values() for q in g}
        test={q.id for g in t.panels.values() for q in g}
        self.assertFalse(train&dev or train&test or dev&test)
        self.assertEqual((sum(map(len,d.panels.values())),sum(map(len,t.panels.values()))),(717,767))


if __name__=="__main__":
    unittest.main()

