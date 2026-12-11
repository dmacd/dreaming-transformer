"""Profile concrete representative operations after timing and record coverage of the arithmetic estimator."""

from dataclasses import asdict
from pathlib import Path
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode
from dreaming_transformer.dreams import cache_distance
from .accounting import Ledger
from .methods import Policy,Setting,sampling_writer
from .protocol import load_worlds,read_json,save_json
from .runtime import amp


def main():
    name=sys.argv[1]
    root=Path("/results")
    start=time.monotonic()
    policy=Policy(Setting("dt"),name,13,root/name/"warm",Ledger(root,"arithmetic-profile"))
    native_attention=policy.model.config._attn_implementation
    # The PyTorch 2.9 fused counter expects equal Q and KV head counts.
    # Eager attention explicitly expands grouped KV and exposes both matrix products.
    profile_backend="eager" if name=="qwen" else native_attention
    policy.model.set_attn_implementation(profile_backend)
    ids=torch.arange(2*64,device="cuda").view(2,64)
    with torch.no_grad(),amp():
        with FlopCounterMode(display=False) as prefill:
            cached=policy.model(ids,use_cache=True)
        with FlopCounterMode(display=False) as decode:
            policy.model(ids[:,-1:],past_key_values=cached.past_key_values,use_cache=True)
    policy.model.set_attn_implementation(native_attention)
    precision=read_json(root/"preflight"/name/"dt.json")["writer_precision"]
    worlds,manifest=load_worlds(Path("/inputs/oaks-babi.json"))
    examples=worlds[manifest["splits"]["preparation"][0]].arrivals[:8]
    prefixes=torch.tensor([policy.tok.encode(a.text,verbose=False)[:64] for a in examples],device="cuda")
    with sampling_writer(policy.causal,precision) as writer:
        parity=cache_distance(writer,prefixes)
    policy.model.set_attn_implementation(profile_backend)
    with amp(),FlopCounterMode(display=False) as train:
        policy.model(ids,labels=ids,use_cache=False).loss.backward()
    form=policy.math
    trainable=asdict(form)
    pred=dict(prefill=form.forward(2,64,64,64),decode=form.forward(2,1,65,1),
              training_without_optimizer=form.train((2,64))-12*form.parameters)
    measured=dict(prefill=int(prefill.get_total_flops()),decode=int(decode.get_total_flops()),training_without_optimizer=int(train.get_total_flops()))
    info=dict(model=name,form=trainable,profiled=measured,shape_estimates=pred,
              relative_difference={k:(pred[k]-v)/v for k,v in measured.items()},warm_writer_precision=precision,
              profiled_attention=profile_backend,deployed_attention=native_attention,
              warm_cache=parity,seconds=time.monotonic()-start)
    del policy
    sub=Policy(Setting("osft",lr=.001),name,13,root/name/"warm",Ledger(root,"osft-profile"))
    sub.model.set_attn_implementation(profile_backend)
    factors=[]
    for layer in sub.model.modules():
        if hasattr(layer,"osf_svd_params"):
            a=layer.osf_svd_params["default"]
            out,r=a["U_low"].shape
            _,inp=a["V_low"].shape
            k=min(out,inp)-r
            factors.append(dict(out=out,inputs=inp,trained_rank=r,preserved_rank=k,
                                u_projection=k if "default" in layer._osf_U_high else r,
                                v_projection=k if "default" in layer._osf_V_high else r))
    with torch.no_grad(),amp(),FlopCounterMode(display=False) as projection:
        sub.model(ids,use_cache=False)
    info.update(osft_factors=factors,osft_prefill_flops=int(projection.get_total_flops()),
                osft_expanded_prefill_estimate=pred["prefill"]+sum(4*2*64*f["trained_rank"]*(f["out"]+f["inputs"]) for f in factors))
    info["seconds"]=time.monotonic()-start
    save_json(root/"acceptance"/f"arithmetic-{name}.json",info)
    if parity["max_tv"]>=.01:
        raise RuntimeError("Warmed sampler misses cache tolerance")
    if abs(info["relative_difference"]["prefill"])>.03:
        raise ValueError("Prefill arithmetic differs materially from registered operators")


if __name__=="__main__":
    main()
