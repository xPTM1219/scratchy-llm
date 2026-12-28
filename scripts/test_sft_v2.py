#!/usr/bin/env python3
"""Automatic gates for the v2 trainer. Run: python scripts/test_sft_v2.py

The data tests use the tokenizers of all candidate bases. The training tests
use Qwen3-0.6B and need a GPU. No checkpoint is written.
"""
from __future__ import annotations

import gc
import itertools
import json
import pathlib
import sys
import unittest

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from sft_v2_data import Encoder, clean_messages, ollama_tool  # noqa: E402
from sft_v2_train import (  # noqa: E402
    LocalChat,
    load_model,
    load_tokenizer,
    loss_sum,
    parse_calls,
    train,
)

BASES = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "ibm-granite/granite-4.0-1b",
         "Qwen/Qwen3.5-2B"]
ROWS = ROOT / "data/scratchy/train.jsonl"
SEQ_LEN = 4096


def load_rows():
    """Return the unique rows of the old training file."""
    lines = dict.fromkeys(ROWS.read_text(encoding="utf-8").splitlines())
    seen, rows = set(), []
    for line in lines:
        row = json.loads(line)
        key = json.dumps(row["messages"])
        if key not in seen:
            seen.add(key)
            rows.append(row)
    return rows


def spans(ids, labels):
    """Yield `(start, end)` for each block of trained tokens."""
    start = 0
    for trained, group in itertools.groupby(labels, lambda x: x != -100):
        end = start + len(list(group))
        if trained:
            yield start, end
        start = end


class DataTest(unittest.TestCase):
    """Check the sequences of all candidate bases."""

    @classmethod
    def setUpClass(cls):
        """Select short rows and the rows with the most messages."""
        rows = sorted(load_rows(), key=lambda r: len(r["messages"]))
        cls.rows = rows[::25] + rows[-12:]

    def test_each_sequence(self):
        """Each sequence has system, user, a limit and a clean end."""
        for base in BASES:
            tok = AutoTokenizer.from_pretrained(base)
            encoder = Encoder(tok, SEQ_LEN, max_sequences=None)
            turns = 0
            with self.subTest(base=base):
                for row in self.rows:
                    system = clean_messages(row["messages"])[0]["content"]
                    for ids, labels in encoder.encode_row(row):
                        self.assertEqual(len(ids), len(labels))
                        self.assertLessEqual(len(ids), SEQ_LEN)
                        blocks = list(spans(ids, labels))
                        self.assertTrue(blocks)
                        head = tok.decode(ids[:blocks[0][0]])
                        self.assertIn(system.strip(), head)
                        user = ("<|start_of_role|>user" if "granite" in base
                                else "<|im_start|>user")
                        self.assertIn(user, head)
                        for tool in row.get("tools") or []:
                            self.assertIn(tool["function"]["name"], head)
                        for start, end in blocks:
                            self.assertEqual(ids[start:end],
                                             labels[start:end])
                            self.assertEqual(ids[end - 1], tok.eos_token_id)
                            self.assertEqual(
                                ids[start:end].count(tok.eos_token_id), 1)
                            turns += 1
                self.assertEqual(turns, encoder.stats["turns"])
                expected = sum(m["role"] == "assistant"
                               for r in self.rows for m in r["messages"])
                self.assertEqual(
                    turns + encoder.stats["turns_skipped"], expected)
                print(base, dict(encoder.stats))

    def test_prompt_is_the_inference_prompt(self):
        """The text before a reply is the real prompt for that turn."""
        messages = clean_messages([
            {"role": "user", "content": "read a.txt"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "read_file",
                              "arguments": {"path": "a.txt"}}}]},
            {"role": "tool", "name": "read_file", "content": "hi"},
            {"role": "assistant", "content": "It says hi."},
            {"role": "user", "content": "thanks"},
            {"role": "assistant", "content": "Welcome."}], "SYS")
        tools = [ollama_tool({"function": {
            "name": "read_file", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}}, "required": ["path"]}}})]
        for base in BASES:
            tok = AutoTokenizer.from_pretrained(base)
            encoder = Encoder(tok, SEQ_LEN)
            with self.subTest(base=base):
                want = [tok(encoder.render(messages[:i], tools, prompt=True),
                            add_special_tokens=False)["input_ids"]
                        for i in (2, 4, 6)]
                found = [ids[:start]
                         for ids, labels in encoder.encode_row(
                             {"messages": messages, "tools": tools})
                         for start, _ in spans(ids, labels)]
                self.assertEqual(found, want)

    def test_parse_calls(self):
        """JSON and XML calls give the same result; a cut call is invalid."""
        tools = [{"function": {"name": "f", "parameters": {"properties": {
            "n": {"type": "integer"}, "s": {"type": "string"}}}}}]
        want = [("f", {"n": 3, "s": "4"})]
        text = ('<tool_call>\n{"name": "f", "arguments": '
                '{"n": 3, "s": "4"}}\n</tool_call>')
        self.assertEqual(parse_calls(text, tools), ("", want, None))
        xml = ("<tool_call>\n<function=f>\n<parameter=n>\n3\n</parameter>\n"
               "<parameter=s>\n4\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual(parse_calls("Ok.\n" + xml, tools),
                         ("Ok.", want, None))
        self.assertIsNotNone(parse_calls(text[:30], tools)[2])


class LossTest(unittest.TestCase):
    """Check the chunked loss against the logits of the model."""

    def test_same_loss_and_gradient(self):
        """The loss is equal for a small random model of each base family."""
        for base in BASES[1:]:
            with self.subTest(base=base):
                config = AutoConfig.from_pretrained(base)
                config = config.get_text_config()
                small = {"num_hidden_layers": 2, "vocab_size": 300,
                         "pad_token_id": None}
                if getattr(config, "layer_types", None):
                    small["layer_types"] = config.layer_types[-2:]
                config.update(small)
                torch.manual_seed(0)
                model = AutoModelForCausalLM.from_config(
                    config, dtype=torch.float32)
                ids = torch.randint(0, 300, (2, 40))
                labels = ids.clone()
                labels[0, :25] = labels[1, 30:] = -100
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = model(input_ids=ids, use_cache=False).logits
                want = torch.nn.functional.cross_entropy(
                    logits[:, :-1].float().flatten(0, 1),
                    labels[:, 1:].flatten(), reduction="sum")
                weight = model.get_input_embeddings().weight
                grad, = torch.autograd.grad(want, weight)
                loss, count = loss_sum(model, ids, labels, chunk=7)
                self.assertEqual(count, int((labels[:, 1:] != -100).sum()))
                torch.testing.assert_close(loss, want, rtol=1e-3, atol=0)
                found, = torch.autograd.grad(loss, weight)
                self.assertLess(float((found - grad).norm() / grad.norm()),
                                0.02)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TrainTest(unittest.TestCase):
    """Check that the weights learn, in full mode and in LoRA mode."""

    def setUp(self):
        """Select the first turn of 10 rows with tools and 10 without."""
        rows = [{**r, "messages": r["messages"][:3]} for r in load_rows()]
        rows = [r for r in rows if len(json.dumps(r["messages"])) < 3000]
        first = {}
        for row in rows:
            first.setdefault(row["messages"][1]["content"], row)
        rows = list(first.values())
        self.rows = ([r for r in rows if r.get("tools")][:10]
                     + [r for r in rows if not r.get("tools")][:10])
        self.assertEqual(len(self.rows), 20)

    def run_mode(self, **extra):
        """Do 20 steps, measure the change, then overfit the 20 rows."""
        cfg = {"model": BASES[0], "seq_len": SEQ_LEN, "batch_tokens": 8192,
               "log_every": 20, "warmup_steps": 2, **extra}
        tok = load_tokenizer(cfg)
        encoder = Encoder(tok, SEQ_LEN)
        data = [s for row in self.rows for s in encoder.encode_row(row)]
        model = load_model(cfg, "cuda")
        before = {n: p.detach().to("cpu", copy=True)
                  for n, p in model.named_parameters() if p.requires_grad}
        train(model, tok, data, {**cfg, "max_steps": 20})
        changed = sum(
            int((p.detach().cpu() != before[n]).sum())
            for n, p in model.named_parameters() if n in before)
        share = changed / sum(p.numel() for p in before.values())
        del before
        result = train(model, tok, data, {**cfg, "max_steps": 200})
        model.eval()
        chat, same = LocalChat(model, tok), 0
        for row in self.rows:
            want = clean_messages(row["messages"])[2]
            got = chat(row["messages"][:2], row.get("tools"))
            calls = [(c["function"]["name"], c["function"]["arguments"])
                     for c in want.get("tool_calls", [])]
            same += (got["content"] == want["content"].strip()
                     and got["tool_calls"] == calls)
        print(f"{extra['mode']}: changed={share:.4%} "
              f"loss={result['final_loss']:.4f} exact replies={same}/20 "
              f"vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.assertGreater(share, 0.95)
        self.assertLess(result["final_loss"], 0.05)
        self.assertGreaterEqual(same, 19)

    def test_full(self):
        """Full fp32 training learns."""
        self.run_mode(mode="full", lr=5e-5)

    def test_lora(self):
        """LoRA training learns."""
        self.run_mode(mode="lora", lr=5e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
