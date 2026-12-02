"""Four single-reader online policies. Their only data inputs are one arrival or public queries."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import floor, log
from pathlib import Path
import random
import re

import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from dreaming_transformer.dreams import cache_distance, fp16_writer_for, live_targets, write_dreams
from dreaming_transformer.models import CausalModel, ModelFamily, writer_for
from dreaming_transformer.objectives import dream_cross_entropy
from dreaming_transformer.parallel import Parallel
from dreaming_transformer.randomness import generator
from .accounting import Ledger, ModelArithmetic
from .protocol import ANSWER_CAP, CONTEXT, MODELS, Arrival, Query, stable_id
from .runtime import amp, generate, model_for, model_location, raw_windows, tokenizer_for, update


@dataclass(frozen=True)
class Setting:
    family: str
    passes: int = 1
    lr: float = 3e-5
    written_ratio: float = 1.0
    practice_ratio: float = 1.0
    final_fraction: float = .5
    replay_ratio: float = .5
    recency: bool = False
    rank: float = .5
    passage: int = 128
    evidence: int = 512
    recent_only: bool = False


@contextmanager
def sampling_writer(source, precision):
    """Keep the sampler precision isolated from BF16 learner and teacher scoring."""
    if precision == "fp32-math":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        old = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with sdpa_kernel(SDPBackend.MATH), writer_for(source,dtype=torch.float32) as writer:
                yield writer
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
    else:
        factory = fp16_writer_for if precision == "fp16" else writer_for
        with factory(source) as writer:
            yield writer


def convert_gpt2_projections(model) -> int:
    """Transpose GPT-2's fused Conv1D weights into mathematically equivalent linear modules."""
    nodes = [(name, layer) for name,layer in model.named_modules() if isinstance(layer, Conv1D)]
    for name, layer in nodes:
        owner, _, field = name.rpartition(".")
        in_size, out_size = layer.weight.shape
        replacement = nn.Linear(in_size,out_size,device=layer.weight.device,dtype=layer.weight.dtype)
        with torch.no_grad():
            replacement.weight.copy_(layer.weight.T)
            replacement.bias.copy_(layer.bias)
        setattr(model.get_submodule(owner),field,replacement)
    return len(nodes)


def constrained_model(model, name, preserved_rank):
    from peft import OSFConfig, get_peft_model
    from transformers import __version__ as transformers_version
    if name == "gpt2":
        convert_gpt2_projections(model)
        targets = ["c_attn", "c_proj", "c_fc"]
    else:
        targets = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    return get_peft_model(model, OSFConfig(target_modules=targets, effective_rank=preserved_rank))


@dataclass(frozen=True)
class Passage:
    cutoff: int
    offset: int
    tokens: tuple[int, ...]
    words: Counter


def words(text):
    return re.findall(r"\w+", text.casefold())


class Retrieval:
    def __init__(self, setting):
        self.setting = setting
        self.passages = []
        self.world = None

    def ingest(self, arrival, tokenizer):
        if self.world is not None and self.world != arrival.world:
            raise ValueError("One world per trajectory")
        self.world = arrival.world
        ids = tokenizer.encode(arrival.text, add_special_tokens=False, verbose=False)
        for i in range(0, len(ids), self.setting.passage):
            part = tuple(ids[i:i+self.setting.passage])
            counts = Counter() if self.setting.recent_only else Counter(words(tokenizer.decode(part)))
            self.passages.append(Passage(arrival.cutoff,i,part,counts))

    def context(self, query, tokenizer):
        """Filter before computing BM25 corpus statistics; restore source order for presentation."""
        if query.world != self.world:
            raise ValueError("Query asks about another world")
        eligible = [p for p in self.passages if p.cutoff <= query.cutoff]
        terms = set() if self.setting.recent_only else set(words(query.text))
        mean_len = sum(sum(p.words.values()) for p in eligible)/max(1,len(eligible)) if terms else 0.
        idf = {w:log(1 + (len(eligible)-df+.5)/(df+.5)) for w in terms
               for df in [sum(w in p.words for p in eligible)]}
        def score(p):
            length = sum(p.words.values())
            bm25 = sum(idf[w]*p.words[w]*2.2/(p.words[w]+1.2*(.25+.75*length/max(1,mean_len))) for w in terms)
            return (p.cutoff if self.setting.recent_only else bm25 + (.05*p.cutoff/query.cutoff if self.setting.recency else 0),
                    p.cutoff,p.offset)
        remaining = min(self.setting.evidence, CONTEXT-ANSWER_CAP-len(tokenizer.encode(query.prompt()))-6)
        chosen = []
        for p in sorted(eligible,key=score,reverse=True):
            header = f"World {query.world}, source chunk {p.cutoff}\n"
            header_n = len(tokenizer.encode(header)) + 2
            if remaining <= header_n:
                break
            n = min(len(p.tokens),remaining-header_n)
            chosen.append((p.cutoff,p.offset,header+tokenizer.decode(p.tokens[:n])))
            remaining -= header_n + n
        return "\n".join(text for _,_,text in sorted(chosen))


class Policy:
    """On each arrival, update only the state legally retained by this family."""

    def __init__(self, setting: Setting, name: str, seed: int, checkpoint, ledger: Ledger, writer_precision="bf16"):
        self.cfg, self.name, self.seed, self.ledger = setting, name, seed, ledger
        self.writer_precision = writer_precision
        self.credit = dict(write=0., practice=0., consolidation=0., replay=0.)
        self.archive = []
        self.index = Retrieval(setting) if setting.family == "retrieval" else None
        self.exposures = Counter()
        self.traces = []
        with ledger.component("method_initialization") as event:
            self.tok = tokenizer_for(name)
            self.model = model_for(name,checkpoint)
            self.math = ModelArithmetic.from_model(self.model)
            self.causal = None
            if setting.family == "dt":
                family = ModelFamily.create(str(model_location(name)), MODELS[name][1])
                self.causal = CausalModel(self.model,family,Parallel(torch.device("cuda")),True)
            if setting.family == "osft":
                self.model = constrained_model(self.model,name,setting.rank)
                event["coverage"] = "SVD/reparameterization time charged; decomposition arithmetic uncounted"
            params = [p for p in self.model.parameters() if p.requires_grad]
            if setting.family == "retrieval":
                self.opt = None
            elif setting.family == "osft":
                self.opt = torch.optim.SGD(params,lr=setting.lr)
            else:
                self.opt = torch.optim.Adam(params,lr=setting.lr)

    def _due(self, key, amount, unit):
        self.credit[key] += amount
        count = int(self.credit[key] // unit)
        self.credit[key] -= count * unit
        return count

    def _text(self, examples, component):
        with self.ledger.component(component) as event:
            loss, shape, n = update(self.model,self.opt,examples,self.tok.pad_token_id)
            event.update(arithmetic=self.math.train(shape, self.cfg.family != "osft"), target_tokens=n, loss=loss, shape=shape)
            if self.cfg.family == "osft":
                event["coverage"] = "base forward and activation gradients; OSFT low-rank and projection operations partial"

    def _dreams(self, stage, count):
        if count == 0:
            return None
        with self.ledger.component("dream_writing") as event:
            with sampling_writer(self.causal,self.writer_precision) as sampler:
                tokens = write_dreams(sampler,count,128,16,generator(self.seed,stage,"write",device="cuda"),32)
            event.update(arithmetic=count*sum(self.math.forward(1,1,i,1) for i in range(1,145)), written=count,
                         draws_per_dream=144)
        with self.ledger.component("fresh_teacher_scoring") as event, torch.inference_mode():
            targets = [live_targets(self.causal,part,32) for part in tokens.split(8)]
            from dreaming_transformer.objectives import Targets
            cached = Targets(torch.cat([t.values for t in targets]),torch.cat([t.indices for t in targets]))
            event.update(arithmetic=self.math.forward(count,128,128,128), predictions=count*128)
        return tokens,cached

    def _practice(self, pool, n, rng, component):
        if not pool or n == 0:
            return
        tokens, targets = pool
        while n:
            batch = min(n,8,len(tokens))
            ids = torch.randperm(len(tokens),generator=rng)[:batch].to(tokens.device)
            with self.ledger.component(component) as event:
                self.opt.zero_grad(set_to_none=True)
                with amp():
                    loss = dream_cross_entropy(self.causal.logits(tokens[ids]),targets.select(ids))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
                self.opt.step()
                event.update(arithmetic=self.math.train((batch,128)), target_tokens=batch*128, loss=loss.item())
            n -= batch

    def _replay(self, n, rng, stage):
        """Spend fractional replay credit in real next-token predictions, admitting one window at a time."""
        recent = [item for item in self.archive if item[0]>=max(1,stage-4)] if self.cfg.recency else []
        while n>0 and self.archive:
            batch=[]
            for _ in range(8):
                candidates=recent if recent and rng.random()<.5 else self.archive
                source,idx,example=rng.choice(candidates)
                available=sum(t!=-100 for t in example.labels)
                if n<available:
                    break
                batch.append(example)
                self.exposures[source,idx]+=1
                n-=available
            if not batch:
                break
            self._text(batch,"historical_replay")
        return n

    def ingest(self, arrival: Arrival):
        """Complete the arrival and its consolidation before releasing the new deployed state."""
        cfg, stage = self.cfg, arrival.cutoff
        self.ledger.stage = stage
        with self.ledger.envelope("update_overhead"):
            if self.index is not None:
                with self.ledger.component("archive_indexing") as event:
                    self.index.ingest(arrival,self.tok)
                    event["coverage"] = "lexical tokenization, hashing and storage included in time"
                return
            rows = raw_windows(arrival,self.tok)
            raw_tokens = sum(sum(v != -100 for v in row.labels) for row in rows)
            rng = random.Random(stable_id(f"{self.seed}/{stage}/current"))
            replay_rng = random.Random(stable_id(f"{self.seed}/{stage}/replay"))
            dream_rng = generator(self.seed,stage,"practice")
            pool = None
            dream_count = practice = tail = 0
            if cfg.family == "dt":
                dream_count = self._due("write",cfg.written_ratio*raw_tokens,128)
                pool = self._dreams(stage,dream_count)
                if pool:
                    practice = self._due("practice",cfg.practice_ratio*raw_tokens,128)
                else:
                    self.credit["practice"] += cfg.practice_ratio*raw_tokens
                tail = self._due("consolidation",practice*cfg.final_fraction,1)
            order = list(range(len(rows)))
            updates = []
            for epoch in range(cfg.passes):
                if epoch:
                    rng.shuffle(order)
                updates.extend(tuple(order[i:i+8]) for i in range(0,len(order),8))
            seen = 0
            for step, ids in enumerate(updates,1):
                self._text([rows[i] for i in ids],"current_training")
                if cfg.family == "replay" and self.archive:
                    self.credit["replay"] += cfg.replay_ratio*sum(sum(x != -100 for x in rows[i].labels) for i in ids)
                    self.credit["replay"] = self._replay(self.credit["replay"],replay_rng,stage)
                due = (practice-tail)*step//len(updates)
                self._practice(pool,due-seen,dream_rng,"interleaved_dream_training")
                seen = due
            self._practice(pool,tail,dream_rng,"final_consolidation")
            if cfg.family == "replay":
                self.archive.extend((stage,i,row) for i,row in enumerate(rows))
            self.traces.append(dict(arrival=stage,current_window_order=updates,raw_tokens=raw_tokens,
                                    dreams_written=dream_count,dream_presentations=practice,
                                    replay_exposures={f"{s}/{i}":n for (s,i),n in self.exposures.items()}))

    def predict(self, queries: list[Query], role: str = "deployed"):
        """All initial policies are read-only at prediction time and have no persistent answer cache."""
        with self.ledger.envelope("query_overhead",role):
            with self.ledger.component("archive_lookup" if self.index else "prompt_encoding",role) as event:
                prompts = [q.prompt(self.index.context(q,self.tok) if self.index else "") for q in queries]
                encoded = [self.tok.encode(p,add_special_tokens=False) for p in prompts]
                event["coverage"] = "lexical matching, sorting, tokenization and transfers included in time"
            with self.ledger.component("reader_inference",role) as event:
                answers, shape = generate(self.model,self.tok,encoded)
                event.update(arithmetic=self.math.generation(shape),shape=shape)
        return answers
