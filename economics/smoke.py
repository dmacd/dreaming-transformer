"""Production-model preflight checks on preparation worlds, isolated from confirmation."""

from dataclasses import asdict
from pathlib import Path
import sys
import time

import torch
from dreaming_transformer.dreams import cache_distance, fp16_writer_for, live_targets
from dreaming_transformer.objectives import dream_cross_entropy, teacher_top
from .accounting import Ledger
from .methods import Policy, Setting, convert_gpt2_projections, sampling_writer
from .protocol import Query, load_worlds, save_json
from .runtime import model_for, tokenizer_for

ROOT = Path("/results")


def check_osft(policy, ids, name):
    """Check the conversion, preserved rank, projected gradients and an actual parameter update."""
    original = model_for(name)
    with torch.no_grad():
        baseline = original(ids).logits
        count = convert_gpt2_projections(original) if name == "gpt2" else 0
        converted = original(ids).logits
        adapted = policy.model(ids).logits
    forward_error = max((baseline-converted).abs().max().item(),(baseline-adapted).abs().max().item())
    if forward_error > .001:
        raise AssertionError(f"OSFT initial forward changed by {forward_error}")
    del original
    layer = next(mod for mod in policy.model.modules() if hasattr(mod,"osf_svd_params"))
    factor = layer.osf_svd_params["default"]
    u = factor["U_low"]
    preserved = min(layer.base_layer.weight.shape)-u.shape[1]
    if preserved != int(min(layer.base_layer.weight.shape)*policy.cfg.rank):
        raise AssertionError("Incorrect OSFT preserved rank")
    with torch.no_grad():
        if "default" in layer._osf_U_high:
            high = layer._osf_U_high["default"][:, :8]
        else:
            high = torch.linalg.svd(layer.base_layer.weight.float(),full_matrices=False).U[:, :8]
    before = u.detach().clone()
    policy.opt.zero_grad(set_to_none=True)
    out = policy.model(ids,labels=ids,use_cache=False)
    out.loss.backward()
    residual = (high.T @ u.grad).norm().item() / max(1e-12,u.grad.norm().item())
    policy.opt.step()
    change = (u.detach()-before).norm().item()
    if residual > .002 or change <= 0:
        raise AssertionError(f"OSFT gradient residual {residual}, update norm {change}")
    return dict(converted_layers=count,max_logit_error=forward_error,preserved_rank=preserved,
                relative_protected_gradient=residual,update_norm=change)


def main() -> None:
    name, family = sys.argv[1:]
    start = time.monotonic()
    worlds, manifest = load_worlds(Path("/inputs/oaks-babi.json"))
    world = worlds[manifest["splits"]["preparation"][0]]
    dest = ROOT / "preflight" / name
    dest.mkdir(parents=True,exist_ok=True)
    ledger = Ledger(ROOT,f"smoke-{name}-{family}")
    policy = Policy(Setting(family, written_ratio=.5,practice_ratio=.5),name,29,None,ledger)
    ids = torch.tensor([policy.tok.encode(a.text,add_special_tokens=False,verbose=False)[:64]
                        for a in world.arrivals[:8]],device="cuda")
    info = dict(family=family,model=name,status="passed")
    if family == "dt":
        bf16 = cache_distance(policy.causal,ids)
        info["bf16_cache"] = bf16
        if bf16["max_tv"] >= .01:
            with fp16_writer_for(policy.causal) as writer:
                fp16 = cache_distance(writer,ids)
            info["fp16_cache"] = fp16
            if fp16["max_tv"] >= .01:
                with sampling_writer(policy.causal,"fp32-math") as writer:
                    fp32 = cache_distance(writer,ids)
                info["fp32_cache"] = fp32
                if fp32["max_tv"] >= .01:
                    raise AssertionError(f"No validated cached sampler: {bf16}, {fp16}, {fp32}")
                policy.writer_precision = "fp32-math"
            else:
                policy.writer_precision = "fp16"
        info["writer_precision"] = policy.writer_precision
        targets = live_targets(policy.causal,ids,32)
        with torch.no_grad():
            direct = teacher_top(policy.causal.logits(ids),32)
        if not torch.equal(targets.indices,direct.indices) or not torch.equal(targets.values,direct.values):
            raise AssertionError("Fresh teacher and cached targets disagree")
        logits = torch.randn(2,4,48,device="cuda",requires_grad=True)
        source = teacher_top(torch.randn_like(logits),32)
        actual = torch.autograd.grad(dream_cross_entropy(logits,source),logits)[0]
        q = logits.detach().softmax(-1)
        tail = q.scatter(-1,source.indices.long(),0.)
        dense = (tail * (1-source.values.sum(-1,keepdim=True)) / tail.sum(-1,keepdim=True)).scatter(
            -1,source.indices.long(),source.values)
        torch.testing.assert_close(actual,(q-dense)/8,atol=1e-6,rtol=1e-5)
        info.update(cached_target_ids=targets.indices.numel(),target_gradient_max=(actual-(q-dense)/8).abs().max().item())
    elif family == "osft":
        info.update(check_osft(policy,ids[:1,:8],name))
    for arrival in world.arrivals[:2]:
        policy.ingest(arrival)
    queries = [Query(world.key,1,q.text) for q in world.questions[:8]]
    cpu_rng=torch.random.get_rng_state().clone()
    cuda_rng=torch.cuda.get_rng_state().clone()
    answers = policy.predict(queries)
    if not torch.equal(cpu_rng,torch.random.get_rng_state()) or not torch.equal(cuda_rng,torch.cuda.get_rng_state()):
        raise AssertionError("Greedy operational decoding changed a random stream")
    second = policy.predict(queries)
    if answers!=second:
        raise AssertionError("Greedy operational decoding changed repeated predictions")
    info["greedy_rng_unchanged"]=True
    if policy.index:
        assert all("source chunk 2\n" not in policy.index.context(q,policy.tok) for q in queries)
    if family == "dt":
        assert not policy.archive and not policy.index
    if family == "replay" and not policy.exposures:
        raise AssertionError("Replay smoke did not consume any old windows")
    info.update(seconds=time.monotonic()-start, answers=answers,traces=policy.traces,events=ledger.rows,
                peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save_json(dest / f"{family}.json",info)
    print(name, family, "preflight passed", round(info["seconds"],2),"seconds",flush=True)


if __name__ == "__main__":
    main()
