import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from economics.evaluate import trajectory_metrics
from economics.protocol import (Arrival, AuditWorld, Question, cohort, extract, normalize,
                               operational, phase_scores, qualification, save_json, read_json)
from economics.study import makespan, candidate_order, settings


def world():
    answers=(("NA","Unknown"),("Lake","lake"),("Bay",),("lake","Lake"))
    qs=tuple(Question(str(i),f"Question {i}?","tracking",answers) for i in range(20))
    return AuditWorld("test",tuple(Arrival("test",i+1,f"chunk {i}") for i in range(4)),qs,((),)*4)


class ProtocolTests(unittest.TestCase):
    def test_cutoff_and_atomic_source_changes(self):
        w=world()
        self.assertEqual(w.questions[0].accepted(4),frozenset({"lake"}))
        self.assertFalse(w.questions[0].known(1))
        self.assertTrue(w.questions[0].changed(2,4))
        self.assertEqual(len(cohort(w,4,2,True)),20)
        q=Question("q","q","q",(("North","South"),("South","north")))
        self.assertFalse(q.changed(1,2))
        with self.assertRaises(ValueError):
            q.accepted(0)

    def test_stream_interfaces_and_queries(self):
        w=world()
        self.assertFalse(hasattr(w.arrivals[0],"facts"))
        for t in range(1,5):
            batch=operational(w,t,101)
            self.assertEqual([r for r,q,u in batch],["current"]*16+["historical"]*16)
            self.assertTrue(all(1<=u<=t for r,q,u in batch))
            self.assertEqual(batch,operational(w,t,101))

    def test_native_partition_and_unknown(self):
        metrics=phase_scores(["a"]*4+["b"]*2,[False,True,False,True,False,False])
        self.assertEqual(metrics,dict(accuracy=2/6,acquisition_latency=1/6,distraction=1/6,phase_miss=2/6))
        self.assertAlmostEqual(sum(metrics.values()),1.)
        self.assertEqual(extract("## Answer: THRICE.\nAnother answer"),"thrice another answer")
        self.assertEqual(extract(""),"")
        self.assertEqual(extract("Answer: The Copper-Quill Office!"),"copperquill office")
        self.assertEqual(qualification(.85,.80),"retention-only")
        self.assertEqual(qualification(.30,.20),"qualified")

    def test_later_recovery_does_not_erase_forgetting(self):
        ids=[str(i) for i in range(20)]
        controls={(4,q):(False,False) for q in ids}
        refs={(4,q):True for q in ids}
        scores={(t,4,q):i>=3 if t==5 else True for i,q in enumerate(ids) for t in (4,5,6)}
        cohorts={(4,"answerable"):ids,(4,"changed"):ids}
        metric=trajectory_metrics(scores,controls,refs,cohorts,6)
        self.assertEqual(metric["P"],1.)
        self.assertAlmostEqual(metric["F"],.15)
        self.assertFalse(metric["feasible"])
        del scores[5,4,"0"]
        self.assertTrue(trajectory_metrics(scores,controls,refs,cohorts,6)["unresolved"])

    def test_decimal_learning_rates_preserve_physical_attempts(self):
        from economics import cluster
        job=("ref-qwen-world-4-0.0001","economics.qualification","prefix","qwen","world",4,.0001)
        with TemporaryDirectory() as tmp, patch.object(cluster,"RESULTS",Path(tmp)), patch.object(cluster.time,"time",side_effect=[1.,2.]):
            for _ in range(2):
                cluster.run_job(0,job,deadline=0.)
            saved=sorted((Path(tmp)/"jobs").glob("*.json"))
            self.assertEqual([p.name for p in saved],[job[0]+"-1000.json",job[0]+"-2000.json"])
            self.assertTrue(all(read_json(p)["status"]=="deadline-before-start" for p in saved))

    def test_capacity_and_registered_candidates(self):
        self.assertEqual(makespan([9,8,5,4],2),13)
        for family in ("dt","osft","replay","retrieval"):
            self.assertEqual(len(settings(family)),8)
        self.assertTrue(any(x["replay_ratio"]==0 for x in settings("replay")))


if __name__=="__main__":
    unittest.main()
