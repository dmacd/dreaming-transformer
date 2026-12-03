"""Numerical checks on the actual reader/teacher and a supervised arrival pair."""
from pathlib import Path
import sys
import torch

from dreaming_transformer.dreams import cache_distance, live_targets
from dreaming_transformer.objectives import dream_cross_entropy, teacher_top
from economics.accounting import Ledger
from economics.methods import Setting, sampling_writer
from economics.protocol import save_json
from economics.smoke import check_osft
from .policy import TracePolicy
from .stream import Stream

ROOT=Path("/results")


def numerical():
    family=sys.argv[1]
    ledger=Ledger(ROOT,f"preflight-{family}")
    policy=TracePolicy(Setting(family,written_ratio=1.,practice_ratio=1.,replay_ratio=.5),29,ledger)
    stream=Stream()
    rows=stream.train["FOMC"][:12]
    ids=torch.tensor([policy.fmt.prompt(r["prompt"])[:64] for r in rows[:8]],device="cuda")
    report={}
    if family=="dt":
        for precision in ["bf16","fp16","fp32-math"]:
            with sampling_writer(policy.causal,precision) as writer:
                tv=cache_distance(writer,ids)
            report[precision]=tv
            if tv["max_tv"] < .01:
                policy.writer_precision=precision
                break
        else:
            raise ValueError("Writer failed full-forward probability check")
        report["writer_precision"]=policy.writer_precision
        cached=live_targets(policy.causal,ids,32)
        with torch.no_grad():
            direct=teacher_top(policy.causal.logits(ids),32)
        torch.testing.assert_close(cached.values,direct.values,atol=0,rtol=0)
        assert torch.equal(cached.indices,direct.indices)
        logits=torch.randn(2,4,48,device="cuda",requires_grad=True)
        target=teacher_top(torch.randn_like(logits),32)
        grad=torch.autograd.grad(dream_cross_entropy(logits,target),logits)[0]
        prob=logits.detach().softmax(-1)
        tail=prob.scatter(-1,target.indices.long(),0.)
        dense=(tail*(1-target.values.sum(-1,keepdim=True))/tail.sum(-1,keepdim=True)).scatter(-1,target.indices.long(),target.values)
        torch.testing.assert_close(grad,(prob-dense)/8,atol=1e-6,rtol=1e-5)
        report["cached_probability_count"]=cached.values.numel()
        report["max_gradient_error"]=(grad-(prob-dense)/8).abs().max().item()
    if family=="osft":
        report.update(check_osft(policy,ids[:1,:8],"qwen"))
        policy.publish_reader()
        with torch.inference_mode():
            ref=policy.model(ids[:1,:8]).logits
            merged=policy.reader(ids[:1,:8]).logits
        report["materialized_reader_error"]=(ref-merged).abs().max().item()
        if report["materialized_reader_error"]>.003:
            raise ValueError(report)
    traces=[policy.ingest_examples(i+1,rows[i*6:i*6+6]) for i in range(2)]
    prompts=[r["prompt"] for r in rows[:4]]
    rng=torch.cuda.get_rng_state()
    first=policy.answers(prompts,"deployed")
    archive_len=len(policy.index.passages) if policy.index is not None else len(policy.archive)
    policy.answers(prompts,"audit")
    second=policy.answers(prompts,"deployed")
    assert first==second and torch.equal(rng,torch.cuda.get_rng_state())
    assert archive_len == (len(policy.index.passages) if policy.index is not None else len(policy.archive))
    if family=="dt":
        assert sum(t["dreams_written"] for t in traces)>0 and not policy.archive
    if family=="replay":
        assert traces[1]["replay"] and all(x[0]==1 for x in traces[1]["replay"])
    save_json(ROOT/"preflight"/f"{family}.json",dict(**report,traces=traces,events=ledger.rows,
              outputs=first,status="passed",peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    numerical()

