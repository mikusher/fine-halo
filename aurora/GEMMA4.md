# Gemma 4 E2B port

Baseline: upstream Aurora-R1 work branch. This is a configuration-level port, not a reproduced training result.

The original Stage-1.6 SFT and GRPO rounds 2–4 retain their datasets, ranks, learning rates, reward definitions and evaluation splits. The model, padding token, attention implementation, attention LoRA targets and assistant delimiter are adapted. Evaluation defaults to thinking disabled, matching Aurora-R1.

## Run order

1. Download the original dataset files from `austin-starks/nexustrade-aurora-executor-v1` into the paths specified in each YAML (or override dataset paths).
2. Run `python aurora/scripts/evalAurora3RoleOffline.py --model google/gemma-4-E2B-it --preds-dir /tmp/gemma4_baseline --batch-size 1 --exec-batch-size 1 --planner-batch-size 1`.
3. Run `torchrun --nproc_per_node=1 scripts/training/sft.py aurora/scripts/aurora_stage16_3role_sft.yaml`.
4. Merge the selected Gemma adapter into its own base, then run `torchrun --nproc_per_node=1 scripts/training/grpo/offline.py aurora/scripts/aurora_round2_offline_grpo.yaml --model_name_or_path <merged_gemma_checkpoint>`; repeat for rounds 3 and 4 with their respective YAMLs and preceding merged Gemma checkpoints.

The published GRPO datasets contain Inkling-generated rollouts. Reusing them is offline transfer, not a faithful on-policy Gemma replication. For the latter, regenerate each round's rollouts with the preceding Gemma checkpoint and score with the original reward pipeline before training. Original provider-specific launchers are not ported yet; do not use them unchanged. Never merge an Inkling adapter into Gemma.

GPU validation is pending: confirm tokenizer rendering and assistant masks, matched LoRA modules, one SFT step, one GRPO step, checkpoint merge and evaluation. No benchmark or training result is claimed for Gemma. Original README metrics refer only to Aurora-R1.

## Local Linux / WSL2 workflow

Use Python 3.12 and a compatible NVIDIA CUDA environment. From repository root, install the original dependencies with `uv sync --locked` and activate `.venv`. The original CUDA stack may require the upstream Docker image; do not silently replace dependency pins.

```bash
hf auth login
hf download austin-starks/nexustrade-aurora-executor-v1 --repo-type dataset --local-dir "$PWD/data/aurora"
mkdir -p "$PWD/runs"
```

For Gemma 3 use `google/gemma-3-270m-it` and the YAML files ending in `_gemma3_270m.yaml`. Keep output directories separate. The native templates do not consume the Inkling reasoning_effort field, so it is omitted from both variants. This is an explicit conditioning difference. Gemma 3 system/multi-turn rendering must be checked against the actual dataset before training.

Example SFT smoke test (Gemma 4):

```bash
torchrun --nproc_per_node=1 scripts/training/sft.py aurora/scripts/aurora_stage16_3role_sft.yaml --dataset "$PWD/data/aurora/stage16/stage16_3role_sft_train.jsonl" --output_dir "$PWD/runs/smoke" --max_steps 1 --eval_on_start false --save_strategy steps --save_steps 1
```

For full SFT remove smoke overrides and use a separate output directory. Select a checkpoint using held-out development evaluation, not the blind test. Merge using the original utility:

```bash
python scripts/after_training/merge_peft_adapters.py --adapter_dir /path/to/selected/checkpoint --output_dir "$PWD/runs/sft-merged"
```

Repeat training and merge for rounds 2, 3 and 4, passing the preceding merged checkpoint as model_name_or_path and the corresponding local dataset file as dataset. Inspect the downloaded dataset tree for the round-2 filename. Use separate output directories and select each checkpoint on development data. The last merged checkpoint is the standalone final model. Evaluate with the original evaluator using --model pointing to that directory. For Gemma 4 local checkpoint paths, include gemma-4 in the directory name so the evaluator selects the appropriate template controls.

These commands have been reviewed against the source entrypoints but not executed on GPU. Packing with SDPA, tokenizer masks, Gemma 3 template compatibility, and actual memory consumption remain runtime gates. Do not start a paid full run before the smoke test succeeds.
