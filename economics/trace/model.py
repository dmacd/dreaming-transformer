"""Common TRACE prompt formatting, supervised updates, and greedy response generation."""
from functools import lru_cache
import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from economics.runtime import Example, amp

INPUT = 2048
OUTPUT = 512


def ends(ids, limit):
    if len(ids) <= limit:
        return list(ids)
    left = (limit + 1) // 2
    return list(ids[:left]) + (list(ids[-(limit-left):]) if limit > left else [])


class Format:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.encode = lru_cache(maxsize=8192)(lambda text: tuple(self.tok.encode(
            text, add_special_tokens=False, verbose=False)))
        marker = "TRACEPLACEHOLDER"
        template = self.tok.apply_chat_template([{"role":"user", "content":marker}], tokenize=False,
                                                add_generation_prompt=True)
        prefix, suffix = template.split(marker)
        self.prefix, self.suffix = self.encode(prefix), self.encode(suffix)
        self.stop = self.tok.convert_tokens_to_ids("<|im_end|>")

    def prompt(self, text, demonstrations=()):
        raw = self.encode(text)
        room = INPUT - len(self.prefix) - len(self.suffix)
        demo = tuple(demonstrations[:room-1])
        return [*self.prefix, *demo, *ends(raw, room-len(demo)), *self.suffix]

    def training(self, row):
        prompt = self.prompt(row["prompt"])
        raw = self.encode(row["answer"])
        answer = [*raw[:OUTPUT-1], self.stop]
        return Example(tuple(prompt+answer), tuple([-100]*len(prompt)+answer))

    def lengths(self, row):
        raw = self.encode(row["prompt"])
        target = self.encode(row["answer"])
        return len(raw), len(self.prompt(row["prompt"]))-len(self.prefix)-len(self.suffix), len(target), min(len(target),OUTPUT-1)


def base_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def supervised_step(policy, examples, component):
    """Project only response-predicting positions onto the vocabulary. Right padding is future-only."""
    model = base_model(policy.model)
    pad = policy.tok.pad_token_id
    width = max(len(e.tokens) for e in examples)
    with policy.ledger.component(component) as event:
        ids = torch.tensor([e.tokens+(pad,)*(width-len(e.tokens)) for e in examples], device="cuda")
        labels = torch.tensor([e.labels+(-100,)*(width-len(e.labels)) for e in examples], device="cuda")
        batch, pos = torch.where(labels[:,1:] != -100)
        policy.opt.zero_grad(set_to_none=True)
        with amp():
            states = model.model(input_ids=ids, use_cache=False).last_hidden_state
            logits = model.lm_head(states[batch,pos])
            loss = F.cross_entropy(logits.float(), labels[batch,pos+1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1., error_if_nonfinite=True)
        policy.opt.step()
        n = len(pos)
        shape = (len(examples),width)
        arithmetic = policy.math.train(shape, policy.cfg.family != "osft")
        avoided = (len(examples)*width-n)*policy.math.head_weights*(4 if policy.cfg.family=="osft" else 6)
        event.update(loss=loss.item(), shape=shape, target_tokens=n, arithmetic=max(0,arithmetic-avoided))
        if policy.cfg.family == "osft":
            event["coverage"] = "dense base and activation gradients counted; SVD and adapter operations partial"


@torch.inference_mode()
def generate(model, fmt, encoded):
    pad = fmt.tok.pad_token_id
    width = max(map(len,encoded))
    ids = torch.tensor([[pad]*(width-len(x))+x for x in encoded],device="cuda")
    mask = torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in encoded],device="cuda")
    stops = [fmt.stop,fmt.tok.eos_token_id,fmt.tok.convert_tokens_to_ids("<|endoftext|>")]
    config = GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=OUTPUT,use_cache=True,
                              eos_token_id=list(set(stops)),pad_token_id=pad)
    with amp():
        out = model.generate(input_ids=ids,attention_mask=mask,generation_config=config,
                             use_model_defaults=False,do_sample=False,num_beams=1,repetition_penalty=1.0)
    outputs = out[:,width:].tolist()
    sequences = []
    for tokens in outputs:
        stop = next((i for i,t in enumerate(tokens) if t in stops),len(tokens))
        sequences.append(tokens[:stop])
    return fmt.tok.batch_decode(sequences,skip_special_tokens=True,clean_up_tokenization_spaces=False), \
        [len(x) for x in sequences], (len(encoded),width,out.shape[1]-width)

