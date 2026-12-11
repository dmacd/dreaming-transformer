"""The learner consumes only the current labeled examples and public prompt strings."""
from collections import Counter, defaultdict
import math
import random

import numpy as np
import torch

from dreaming_transformer.randomness import generator
from economics.methods import Passage, Policy
from economics.protocol import stable_id
from economics.runtime import model_for
from .model import Format, base_model, ends, generate, supervised_step


class Demonstrations:
    def __init__(self,cfg):
        self.cfg = cfg
        self.world = "TRACE"
        self.passages = []
        self.postings = {}

    def add(self,stage,rows,fmt):
        for i,r in enumerate(rows):
            ids, ans = fmt.encode(r["prompt"]), fmt.encode(r["answer"])
            width = self.cfg.passage
            # Each demonstration retains both instruction and response in a shared token envelope.
            y = ends(ans,min(len(ans),width//2))
            x = ends(ids,width-len(y))
            demo = (*fmt.encode("Example:\n"), *x, *fmt.encode("\nAnswer:\n"), *y, *fmt.encode("\n\n"))
            self.passages.append(Passage(stage,i,demo,Counter(str(t) for t in ids)))
        self.rebuild()

    def rebuild(self):
        self.postings = {}
        if self.cfg.recent_only or not self.passages:
            return
        lengths = np.array([sum(p.words.values()) for p in self.passages])
        norm = 1.2*(.25+.75*lengths/max(1.,lengths.mean()))
        inverted = defaultdict(list)
        for i,p in enumerate(self.passages):
            for t,n in p.words.items():
                inverted[t].append((i,n))
        for t,pairs in inverted.items():
            ids,tf = np.array(pairs).T
            idf = math.log1p((len(lengths)-len(ids)+.5)/(len(ids)+.5))
            self.postings[t] = (ids,idf*tf*2.2/(tf+norm[ids]))

    def context(self,text,fmt):
        n = len(self.passages)
        if not n:
            return []
        if self.cfg.recent_only:
            order = reversed(range(n))
        else:
            scores = np.zeros(n)
            for term in set(fmt.encode(text)):
                match = self.postings.get(str(term))
                if match is not None:
                    idx, weight = match
                    scores[idx] += weight
            # Equal scores favor more recent demonstrations.
            order = n-1-np.argsort(-scores[::-1],kind="stable")
        demos = []
        for idx in order:
            p = self.passages[idx]
            if sum(len(t) for t in demos)+len(p.tokens) <= self.cfg.evidence:
                demos.append(p.tokens)
            if sum(map(len,demos)) >= self.cfg.evidence-12:
                break
        return [t for group in reversed(demos) for t in group]


class TracePolicy(Policy):
    def __init__(self,setting,seed,ledger,precision="bf16"):
        super().__init__(setting,"qwen",seed,None,ledger,precision)
        with ledger.component("trace_initialization"):
            self.fmt = Format(self.tok)
            self.audit_fmt = Format(self.tok)
            self.index = Demonstrations(setting) if setting.family=="retrieval" else None
            self.reader = model_for("qwen") if setting.family=="osft" else self.model
            self.adapters = [(self.reader.get_submodule(name),mod) for name,mod in base_model(self.model).named_modules()
                             if hasattr(mod,"get_delta_weight") and hasattr(mod,"osf_svd_params")] if setting.family=="osft" else []

    def publish_reader(self):
        if self.adapters:
            with self.ledger.component("osft_inference_materialization") as event, torch.no_grad():
                for dense, adapter in self.adapters:
                    dense.weight.copy_(adapter.base_layer.weight + adapter.get_delta_weight("default"))
                event["coverage"]="time includes dense weight reconstruction; arithmetic partial"

    def ingest_examples(self,stage,rows):
        self.ledger.stage=stage
        cfg=self.cfg
        with self.ledger.envelope("update_overhead"):
            with self.ledger.component("input_encoding"):
                lengths=[self.fmt.lengths(r) for r in rows]
                samples=[self.fmt.training(r) for r in rows] if self.index is None else []
            incoming=sum(x[1]+x[3] for x in lengths)
            trace=dict(arrival=stage,incoming_tokens=incoming,lengths=lengths,replay=[],current_batches=[],
                       dreams_written=0,dream_presentations=0)
            if self.index is not None:
                with self.ledger.component("archive_indexing"):
                    self.index.add(stage,rows,self.fmt)
                return trace
            rng=random.Random(stable_id(f"{self.seed}/{stage}/current"))
            old_rng=random.Random(stable_id(f"{self.seed}/{stage}/replay"))
            dream_rng=generator(self.seed,stage,"practice")
            written=practice=tail=0
            pool=None
            if cfg.family=="dt":
                written=self._due("write",cfg.written_ratio*incoming,128)
                pool=self._dreams(stage,written)
                if pool:
                    practice=self._due("practice",cfg.practice_ratio*incoming,128)
                else:
                    self.credit["practice"]+=cfg.practice_ratio*incoming
                tail=self._due("consolidation",practice*cfg.final_fraction,1)
            steps=[]
            order=list(range(len(rows)))
            for epoch in range(cfg.passes):
                if epoch:
                    rng.shuffle(order)
                steps.extend(order[i:i+4] for i in range(0,len(rows),4))
            replay = self._due("replay",cfg.replay_ratio*len(rows),1) if cfg.family=="replay" and self.archive else 0
            recent = [p for p in self.archive if p[0]>=stage-4] if cfg.recency else []
            for step,batch in enumerate(steps,1):
                supervised_step(self,[samples[i] for i in batch],"current_training")
                due=replay*step//len(steps)-replay*(step-1)//len(steps)
                old=[]
                for _ in range(due):
                    selection=recent if recent and old_rng.random()<.5 else self.archive
                    prev,i,e=old_rng.choice(selection)
                    self.exposures[prev,i]+=1
                    trace["replay"].append([prev,i,stage-prev])
                    old.append(e)
                for i in range(0,len(old),4):
                    supervised_step(self,old[i:i+4],"historical_replay")
                due=(practice-tail)*step//len(steps)-(practice-tail)*(step-1)//len(steps)
                self._practice(pool,due,dream_rng,"interleaved_dream_training")
            self._practice(pool,tail,dream_rng,"final_consolidation")
            if cfg.family=="replay" and cfg.replay_ratio:
                self.archive.extend((stage,i,row) for i,row in enumerate(samples))
            self.publish_reader()
            trace.update(current_batches=steps,dreams_written=written,dream_presentations=practice)
            return trace

    def answers(self,texts,role):
        fmt=self.fmt if role=="deployed" else self.audit_fmt
        with self.ledger.envelope("query_overhead",role):
            with self.ledger.component("archive_lookup" if self.index is not None else "prompt_encoding",role) as event:
                demos=[self.index.context(t,fmt) if self.index is not None else () for t in texts]
                encoded=[fmt.prompt(t,d) for t,d in zip(texts,demos)]
                event.update(demo_tokens=sum(map(len,demos)),input_tokens=sum(map(len,encoded)),
                             displaced_input_tokens=sum(len(fmt.prompt(t))+len(d)-len(p) for t,d,p in zip(texts,demos,encoded)))
            with self.ledger.component("reader_inference",role) as event:
                pred,lengths,shape=generate(self.reader,fmt,encoded)
                event.update(shape=shape,arithmetic=self.math.generation(shape),output_tokens=sum(lengths))
        return list(zip(pred,lengths))

