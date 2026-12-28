#!/usr/bin/env python3
"""Training loop, checkpoint handling and in-process chat for the v2 trainer.

The trainable weights are always fp32. Autocast uses bf16 for the compute
only, so small updates are not lost by rounding.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_v2_lib import load_cases, run_case, summarize
from scratchy_tools import SYSTEM_PROMPT
from sft_v2_data import clean_messages, make_batches, ollama_tool

CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
XML_CALL_RE = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
XML_ARG_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def load_tokenizer(cfg):
    """Return the tokenizer of the base, with the optional other template."""
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if cfg.get("chat_template"):
        tok.chat_template = pathlib.Path(cfg["chat_template"]).read_text(
            encoding="utf-8")
    return tok


def limit_vram(reserve_gb):
    """Limit PyTorch to the free GPU memory less a reserve.

    The desktop uses the same card. If the card is full, the desktop session
    can stop. With this limit the trainer gets an out-of-memory error first.
    """
    free, total = torch.cuda.mem_get_info()
    limit = free + torch.cuda.memory_reserved() - reserve_gb * 1e9
    if limit <= 0:
        raise SystemExit(f"only {free / 1e9:.1f} GB of GPU memory is free")
    torch.cuda.set_per_process_memory_fraction(limit / total)


def load_model(cfg, device):
    """Load the base for full training or with new LoRA adapters.

    [1] Full mode holds all weights in fp32.
    [2] LoRA mode holds the frozen base in bf16 and the adapters in fp32.
    """
    if torch.device(device).type == "cuda":
        limit_vram(cfg.get("vram_reserve_gb", 2.0))
    lora = cfg.get("mode", "lora") == "lora"
    # See notes [1] and [2] in the docstring
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16 if lora else torch.float32,
        attn_implementation="sdpa").to(device)
    if lora:
        rank = cfg.get("lora_rank", 64)
        model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=cfg.get("lora_alpha", rank),
            lora_dropout=cfg.get("lora_dropout", 0.0),
            target_modules=cfg.get("lora_targets", "all-linear"),
            task_type="CAUSAL_LM"))
        model.enable_input_require_grads()
    if cfg.get("grad_checkpoint", True):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    wrong = [n for n, p in model.named_parameters()
             if p.requires_grad and p.dtype != torch.float32]
    if wrong:
        raise RuntimeError(f"trainable weights are not fp32: {wrong[:3]}")
    return model


def collate(sequences, indexes, pad_id, device):
    """Return right-padded `(input_ids, labels)` tensors.

    The padding comes after the text, and the models are causal. Thus the
    padding cannot change the text positions and no mask is necessary.
    """
    width = max(len(sequences[i][0]) for i in indexes)
    ids = torch.full((len(indexes), width), pad_id)
    labels = torch.full((len(indexes), width), -100)
    for row, i in enumerate(indexes):
        size = len(sequences[i][0])
        ids[row, :size] = torch.tensor(sequences[i][0])
        labels[row, :size] = torch.tensor(sequences[i][1])
    return ids.to(device), labels.to(device)


def loss_sum(model, ids, labels, chunk=512):
    """Return the summed loss and the number of trained tokens.

    [1] Only the positions with a label go through the output layer.
    [2] One logit row has more than 100,000 values. Thus the loss is computed
        in chunks, and each chunk is computed again in the backward pass.
        The memory for the logits does not increase with the reply length.
    [3] Granite divides the logits by a constant from its config.
    """
    causal = model.get_base_model() if isinstance(model, PeftModel) else model
    # See note [3] in the docstring
    scale = getattr(causal.config, "logits_scaling", None) or 1.0

    def part_loss(hidden, target):
        """Return the summed loss of one chunk."""
        logits = causal.get_output_embeddings()(hidden).float() / scale
        return F.cross_entropy(logits, target, reduction="sum")

    target = labels[:, 1:]
    mask = target != -100
    target = target[mask]
    with torch.autocast(ids.device.type, dtype=torch.bfloat16):
        hidden = causal.get_decoder()(
            input_ids=ids, use_cache=False).last_hidden_state
        # See note [1] in the docstring
        hidden = hidden[:, :-1][mask]
        # See note [2] in the docstring
        loss = sum(
            checkpoint(part_loss, hidden[i:i + chunk], target[i:i + chunk],
                       use_reentrant=False)
            for i in range(0, len(target), chunk))
    return loss, len(target)


@torch.no_grad()
def val_loss(model, sequences, cfg, pad_id, device):
    """Return the mean loss for each trained token of *sequences*."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    batches = make_batches([len(s[0]) for s in sequences],
                           cfg["batch_tokens"], random.Random(0))
    for batch in batches:
        loss, tokens = loss_sum(
            model, *collate(sequences, batch, pad_id, device))
        total += loss.item()
        count += tokens
    model.train(was_training)
    return total / max(1, count)


def parse_calls(text, tools):
    """Return `(content, calls, invalid)` for one model reply.

    [1] JSON calls: `{"name": ..., "arguments": {...}}` (Qwen3, Granite).
    [2] XML calls: `<function=name><parameter=key>` (Qwen3.5). The values are
        text, so the tool schema gives the type.
    """
    schemas = {t["function"]["name"]:
               t["function"]["parameters"].get("properties") or {}
               for t in tools or []}
    calls, invalid = [], None
    for body in CALL_RE.findall(text):
        # See note [2] in the docstring
        found = XML_CALL_RE.fullmatch(body)
        if found:
            name, args = found[1].strip(), {}
            for key, value in XML_ARG_RE.findall(found[2]):
                kind = schemas.get(name, {}).get(key, {}).get("type")
                if kind != "string":
                    try:
                        value = json.loads(value)
                    except ValueError:
                        pass
                args[key] = value
            calls.append((name, args))
            continue
        # See note [1] in the docstring
        try:
            call = json.loads(body)
            name, args = call["name"], call.get("arguments") or {}
            if not isinstance(args, dict):
                raise ValueError("arguments is not an object")
            calls.append((name, args))
        except (ValueError, KeyError, TypeError):
            invalid = text
    content = CALL_RE.sub("", text).strip()
    if re.search(r"</?tool_call>|<function=", content):
        invalid = text
    return content, calls, invalid


class LocalChat:
    """Chat backend for `run_case` that uses the model in memory."""

    def __init__(self, model, tok, template_kwargs=None, max_new_tokens=512):
        """Keep the model, the tokenizer and the generation limit."""
        self.model, self.tok = model, tok
        self.kwargs = {"enable_thinking": False, **(template_kwargs or {})}
        self.max_new_tokens = max_new_tokens
        self.hit_limit = 0

    @torch.no_grad()
    def __call__(self, messages, tools):
        """Generate one greedy reply and parse its tool calls."""
        tools = [ollama_tool(tool) for tool in tools or []]
        prompt = self.tok.apply_chat_template(
            clean_messages(messages), tools=tools or None, tokenize=False,
            add_generation_prompt=True, **self.kwargs)
        ids = self.tok(prompt, add_special_tokens=False,
                       return_tensors="pt").to(self.model.device)
        with torch.autocast(self.model.device.type, dtype=torch.bfloat16):
            out = self.model.generate(
                **ids, do_sample=False, max_new_tokens=self.max_new_tokens,
                eos_token_id=self.tok.eos_token_id, use_cache=True,
                pad_token_id=self.tok.pad_token_id,
                temperature=None, top_p=None, top_k=None)
        reply = out[0, ids["input_ids"].shape[1]:]
        if self.tok.eos_token_id not in reply:
            self.hit_limit += 1
        content, calls, invalid = parse_calls(
            self.tok.decode(reply, skip_special_tokens=True), tools)
        return {"content": content, "tool_calls": calls, "invalid": invalid}


def dev_score(model, tok, cases, cfg):
    """Run the dev cases and return the summary with the limit counter."""
    was_training = model.training
    model.eval()
    chat = LocalChat(model, tok, cfg.get("template_kwargs"),
                     cfg.get("dev_max_new_tokens", 512))
    summary = summarize([run_case(c, chat, SYSTEM_PROMPT) for c in cases])
    summary["hit_limit"] = chat.hit_limit
    model.train(was_training)
    return summary


def save_model(model, tok, out_dir):
    """Save the adapters, or the full model as bf16, with the tokenizer.

    Tied tensors stay shared, so that they are written one time only.
    """
    out_dir = pathlib.Path(out_dir)
    if isinstance(model, PeftModel):
        model.save_pretrained(out_dir)
    else:
        copies = {}
        state = {
            name: copies.setdefault(
                tensor.data_ptr(), tensor.detach().to("cpu", torch.bfloat16))
            for name, tensor in model.state_dict().items()}
        model.save_pretrained(out_dir, state_dict=state)
        path = out_dir / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["dtype"] = "bfloat16"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    tok.save_pretrained(out_dir)


def merge_adapter(base, adapter_dir, out_dir):
    """Merge LoRA adapters into the base in fp32 and save a bf16 model."""
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    save_model(model, AutoTokenizer.from_pretrained(adapter_dir), out_dir)


def lr_factor(step, warmup, total, floor=0.1):
    """Return the learning rate factor: linear warm-up, then cosine."""
    if step < warmup:
        return (step + 1) / warmup
    part = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * part))


def train(model, tok, sequences, cfg, val=None, cases=None, out_dir=None,
          log=print):
    """Train *model* and return a summary.

    [1] Each epoch uses each sequence one time.
    [2] The gradient is the mean for all trained tokens of the step, so a
        short batch does not get too much weight.
    [3] The best checkpoint has the most correct dev cases. An equal score is
        decided by the validation loss.
    [4] The fused AdamW needs no temporary copy of the weights. The default
        version needs one, and then a full 0.6B model does not fit in 16 GB.
    """
    device = next(model.parameters()).device
    rng = random.Random(cfg.get("seed", 1337))
    torch.manual_seed(cfg.get("seed", 1337))
    lengths = [len(s[0]) for s in sequences]
    accum = cfg.get("grad_accum", 1)
    batches = make_batches(lengths, cfg["batch_tokens"], rng)
    total = cfg.get("max_steps") or math.ceil(
        cfg.get("epochs", 1) * len(batches) / accum)
    params = [p for p in model.parameters() if p.requires_grad]
    decay = cfg.get("weight_decay", 0.01)
    # See note [4] in the docstring
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() > 1],
          "weight_decay": decay},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95),
        fused=device.type == "cuda")
    log(f"sequences={len(sequences)} batches/epoch={len(batches)} "
        f"steps={total} trainable={sum(p.numel() for p in params):,}")
    best, history, seen, last = None, [], 0, 0.0
    start, eval_time = time.time(), 0.0

    def evaluate(step):
        """Score the model and save it when it is the best one."""
        nonlocal best, eval_time
        begin = time.time()
        item = {"step": step}
        if val:
            item["val_loss"] = val_loss(model, val, cfg, tok.pad_token_id,
                                        device)
        if cases:
            item["dev"] = dev_score(model, tok, cases, cfg)
        history.append(item)
        eval_time += time.time() - begin
        log(f"eval {json.dumps(item)} {time.time() - begin:.0f}s")
        # See note [3] in the docstring
        key = (item["dev"]["total"][0] if cases else 0,
               -item.get("val_loss", 0.0))
        if step and (best is None or key > best[0]):
            best = (key, step)
            if out_dir:
                save_model(model, tok, pathlib.Path(out_dir) / "best")
                log(f"saved best checkpoint of step {step}")

    if (val or cases) and cfg.get("eval_first", True):
        evaluate(0)
    model.train()
    queue = list(batches)
    warmup = cfg.get("warmup_steps", max(1, total // 20))
    for step in range(total):
        for group in opt.param_groups:
            group["lr"] = cfg["lr"] * lr_factor(step, warmup, total)
        # See note [1] in the docstring
        while len(queue) < accum:
            queue += make_batches(lengths, cfg["batch_tokens"], rng)
        loss_total, count = 0.0, 0
        for _ in range(accum):
            ids, labels = collate(sequences, queue.pop(0), tok.pad_token_id,
                                  device)
            loss, tokens = loss_sum(model, ids, labels)
            loss.backward()
            loss_total += loss.item()
            count += tokens
            seen += ids.numel()
        # See note [2] in the docstring
        for param in params:
            if param.grad is not None:
                param.grad /= count
        norm = torch.nn.utils.clip_grad_norm_(params,
                                              cfg.get("grad_clip", 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        last = loss_total / count
        done = step + 1
        if done % cfg.get("log_every", 10) == 0 or done == total:
            speed = seen / (time.time() - start - eval_time)
            line = (f"step {done}/{total} loss={last:.4f} "
                    f"norm={float(norm):.2f} tok/s={speed:.0f}")
            if device.type == "cuda":
                line += f" vram={torch.cuda.max_memory_allocated() / 1e9:.1f}"
            log(line)
        if (val or cases) and (done % cfg.get("eval_every", 100) == 0
                               or done == total):
            evaluate(done)
    if cases and best and history[0]["step"] == 0:
        before = history[0]["dev"]["total"][0]
        if best[0][0] <= before:
            log(f"WARNING: the best checkpoint has {best[0][0]} correct dev "
                f"cases, the base before training has {before}")
    return {"steps": total, "tokens": seen, "final_loss": last,
            "seconds": time.time() - start, "eval_seconds": eval_time,
            "best_step": best[1] if best else None, "history": history}


def load_dev_cases(cfg):
    """Return the dev cases of the config, or ``None``. Never the test split."""
    path = cfg.get("dev_cases")
    if not path:
        return None
    cases = load_cases(path)
    if any(case["split"] != "dev" for case in cases):
        raise SystemExit("checkpoint selection can use only the dev split")
    return cases
