# Small LLM

The goal of this folder is to hold a very simple small LLM trained on AMD
hardware with data gathered from previous Termide and Kilo sessions.

Full plan: `.termide/plans/small-llm-training-12-20-2026.md`.

## DBs

* Kilo: `~/.local/share/kilo/kilo.db`
* Termide: `~/.config/termide/ai/sessions/<working-directory path>/<timestamp>_<session-id>.jsonl`

## Setup (once)

```bash
cd sm-llm
uv venv --python 3.12 .venv        # or python3.12 -m venv .venv (needs python3.12-venv)
source .venv/bin/activate
python -m pip install -U pip wheel
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
  "torch[device-gfx1201]==2.11.0+rocm7.13.0"
python -m pip install -r requirements.txt
```

GPU access requires membership in `render` and `video`:

```bash
sudo usermod -aG render,video "$USER"   # then log out/in
```

For the SFT track, download the base model once:

```bash
export HF_HOME=/media/xptm/Gaming/hf
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
```

For every GPU run export:

```bash
# ROCm ordinal 0 is the RX 9070 XT (gfx1201); 1 is the gfx1036 iGPU, which has
# no kernels in the gfx1201 torch wheel ("device kernel image is invalid").
export HIP_VISIBLE_DEVICES=0
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export TORCH_BLAS_PREFER_HIPBLASLT=0
export HF_HOME=/media/xptm/Gaming/hf
```

## Pipeline

```bash
python scripts/00_check_env.py
python scripts/01_extract_kilo.py       # -> data/manifest/kilo.jsonl
python scripts/02_extract_termide.py    # -> data/manifest/termide.jsonl
python scripts/03_finalize_manifest.py  # -> data/manifest/all.jsonl, reports/stats.md

SK=~/.config/kilo/skills/finetune-data-prep/scripts
python $SK/build_dataset.py data/manifest/all.jsonl -o data/chat/ --split --validate

python scripts/04_train_tokenizer.py    # -> data/tokenizer.json
python scripts/05_pack_dataset.py       # -> data/stream/{train,val}.bin, meta.json
```

## Training

```bash
# scratch GPT from scratch
python scripts/scratch_train.py --config configs/scratch_tiny.yaml --max-steps 200
python scripts/scratch_train.py --config configs/scratch_50m.yaml
python scripts/scratch_train.py --config configs/scratch_500m.yaml
python scripts/scratch_sample.py --ckpt checkpoints/scratch_500m/final.pt

# SFT of Qwen/Qwen3-0.6B (assistant loss only)
python scripts/sft_train.py --config configs/sft_qwen3_0.6b.yaml --max-steps 50
python scripts/sft_train.py --config configs/sft_qwen3_0.6b.yaml
python scripts/sft_chat.py --ckpt checkpoints/sft_qwen3_0.6b

# SFT text-only variant: no [tool_call]/[tool_result] turns, plain text replies
python scripts/06_make_text_only.py
SK=~/.config/kilo/skills/finetune-data-prep/scripts
python $SK/build_dataset.py data/manifest_text/all.jsonl -o data/chat_text/ --split --validate
python scripts/sft_train.py --config configs/sft_qwen3_0.6b_text.yaml
python scripts/sft_chat.py --ckpt checkpoints/sft_qwen3_0.6b_text
```

Use `--device cpu` to force the CPU fallback (slow, use with `scratch_tiny`).

## Scratchy (Scratchy-0.6B-MoE)

Plan: `.termide/plans/scratchy-moe-12-22-2026.md`.

Scratchy is a small text-only MoE assistant upcycled from `Qwen/Qwen3-0.6B`.
It uses its own identity and system prompt, has no thinking mode and no
vision input, and uses the Qwen3 XML tool-call format
(`<tool_call>` / `<tool_response>`). The old dense checkpoint
`checkpoints/sft_qwen3_0.6b` stays as the comparison fallback.

The plan default MoE shape was 8 experts, top-2, `moe_intermediate_size 768`.
Its init val-loss delta was +12.07 nats on the scratchy val set, above the
0.5-nat gate, so the plan fallback is active in `configs/scratchy_moe.yaml`:
4 experts, top-2, `moe_intermediate_size 1536`, paired-router parity init
(init delta +0.0001 nats). Parameters: ~860.4M total, ~596.2M active.
Because the fallback has 596M active parameters it has no sparse speed
gain; the measured speed is 0.78x the dense SFT model (see
`reports/eval_scratchy.md`). Behavior and same-val quality checks pass:
18/19 checks, with only the 1.15x speed target failing.

`08_make_webui_manifest.py` also drops image-description/vision-claim pairs
so the data has no vision behavior. After the main SFT run, a short
vision-refusal continuation on the cleaned data fixed the "Describe this
image." check (`reports/train_sft_scratchy_vision_full.log`).

Data and model pipeline:

```bash
python scripts/08_make_webui_manifest.py   # -> data/manifest/webui.jsonl
python scripts/10_make_curated_behavior.py # -> data/curated/scratchy_{train,eval}.jsonl
python scripts/09_build_scratchy_dataset.py --mix webui=2,kilo=0.6,termide=1,curated=4
python scripts/validate_scratchy_dataset.py data/scratchy/  # exit 0

python scripts/11_make_scratchy_moe.py --out checkpoints/scratchy_moe_init
# -> reports/scratchy_upcycle.md (dense vs MoE-init parity)

python scripts/12_sft_scratchy.py --config configs/sft_scratchy.yaml --max-steps 50 \
  --out checkpoints/scratchy_smoke --report-name sft_scratchy_smoke
python scripts/12_sft_scratchy.py --config configs/sft_scratchy.yaml
# -> checkpoints/scratchy/, reports/train_sft_scratchy.{log,json}

python scripts/13_eval_scratchy.py --ckpt checkpoints/scratchy
# -> reports/eval_scratchy.md
python scripts/scratchy_chat.py --ckpt checkpoints/scratchy --prompt "Hi, how are you?"
```

Dense repair (`scratchy:0.6b-fix`): the router often selected two copies of
the same FFN half. This merges the copies back into a dense Qwen3 model:

```bash
python scripts/15_collapse_moe.py   # -> checkpoints/scratchy_0.6b_fix/
# then convert_hf_to_gguf.py, llama-quantize Q4_K_M, and in
# checkpoints/scratchy_0.6b_fix-gguf/: ollama create scratchy:0.6b-fix -f Modelfile
python scripts/14_eval_tools.py --models scratchy:0.6b-fix  # -> reports/eval_v2/test.md
```

### Scratchy v2 trainer

Plan: `.termide/plans/scratchy-v2-improvement-12-27-2026.md`. Dense bases only.

```bash
python scripts/test_sft_v2.py   # gates: data, loss, weights change, overfit
python scripts/16_sft_v2.py --config configs/sft_v2_lora.yaml   # 1B-2B bases
python scripts/16_sft_v2.py --config configs/sft_v2_full.yaml   # 0.6B, full fp32
# --set KEY=VALUE ... replaces config values, --name sets the output folder
# -> checkpoints/<name>/{best,last,merged}/, reports/train_<name>.{log,json}
```

- `best/` has the most correct cases of `data/eval_v2/dev.jsonl`.
- `vram_reserve_gb` keeps GPU memory free for the desktop.
- `scripts/sft_v2_data.py` uses the chat template of the base and the tool
  schema order of Ollama, so the training text is equal to the served prompt.

Support scripts: `scripts/scratchy_tools.py` (system prompt, tool catalog,
observed-to-canonical tool map), `scripts/scratchy_format.py` (Scratchy chat
template segments, tool XML rendering, token/label masks) and
`configs/scratchy_chat_template.jinja` (no thinking block, tool block kept).
Trainer flags: `--router-warmup N`, `--freeze-embeddings`, `--kd-coef 0.5`.
`reports/scratchy_stats.md` has dataset rows/tokens by source, category and
split plus dropped reasoning, identity, redaction and tool mapping counters.

## Layout

```
scripts/     pipeline, models, trainers, samplers
configs/     YAML configs for tiny/50m/500m scratch models and Qwen3 SFT
data/        generated manifests, chat JSONL, tokenizer, token streams (git-ignored)
checkpoints/ saved models (git-ignored)
reports/     stats and training logs (git-ignored)
```
