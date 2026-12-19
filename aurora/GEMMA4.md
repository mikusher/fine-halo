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
