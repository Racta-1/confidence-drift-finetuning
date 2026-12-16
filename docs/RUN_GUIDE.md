# Step-by-step: running the RQ1 pipeline

*Plain-language header: copy-paste steps from an empty GPU machine to the final RQ1 tables and figures. Your time: about 1 hour, spread out. Machine time: unknown until the trial run in step 5 measures it. Do step 5 before the full run.*

## What you need

- **A GPU with at least 40 GB of memory for Qwen2.5-VL-7B** (A100 40/80 GB, H100, or an L40S with 48 GB). Training needs more memory than GroundCheck's runs because gradients and optimizer state are kept. **Gemma-3-4B should fit in 24 GB** (L4, A10G). These are estimates; the trial run confirms them.
- **About 15 GB of free disk** for the two repositories, GroundCheck's data (about 910 MB) and the checkpoints (each LoRA checkpoint is roughly 150 MB for Qwen-7B, with about 16 checkpoints).
- **A Hugging Face read token**, plus the Gemma terms accepted at https://huggingface.co/google/gemma-3-4b-it if you run Gemma.
- **A read-only GitHub key for both private repositories.** Create it at https://github.com/settings/personal-access-tokens/new, choose **Only select repositories**, and pick both `evidence-grounded-confidence` and `confidence-drift-finetuning`. Under **Repository permissions**, set **Contents** to **Read-only**.

**Use the cluster (wukong or UA research computing) rather than Colab for the training step.** Training does not resume after an interruption yet. If Colab disconnects in the middle of `03_finetune.py`, that run has to start again. Probing (step 8) does resume.

## 1. Put both repositories side by side

```bash
mkdir -p ~/rq && cd ~/rq
git clone https://github.com/Racta-1/evidence-grounded-confidence.git
git clone https://github.com/Racta-1/confidence-drift-finetuning.git
```
When asked for a password, paste the read-only key. The folder must look like `~/rq/evidence-grounded-confidence` and `~/rq/confidence-drift-finetuning`, because the configs find GroundCheck at `../evidence-grounded-confidence`.

## 2. Install the software

```bash
cd ~/rq/confidence-drift-finetuning
nvidia-smi                                   # top right: highest CUDA version the driver supports
python -m pip install --user torch torchvision --index-url https://download.pytorch.org/whl/cu126   # match your CUDA 12.x
python -m pip install --user -r requirements.txt
huggingface-cli login                        # paste the read token; it is stored outside the project
```

## 3. Build GroundCheck's data (skip if already done on this machine)

```bash
cd ~/rq/evidence-grounded-confidence
python code/01_fetch.py           # downloads the pinned public datasets, including the SLAKE and VQA-RAD training splits
python code/02_build_suite.py     # must end with 9 lines starting with PASS
```

Also copy GroundCheck's base-model results here if they live on another machine. Step 7 compares against `results/qwen2_5_vl_7b/item_scores.csv`, which is already in the repository.

## 4. Check the pipeline on the CPU (10 seconds)

```bash
cd ~/rq/confidence-drift-finetuning
python -m pytest -q tests                    # expect: 14 passed
```

## 5. Trial run: 20 training steps, 20 questions per dataset

This catches setup problems in minutes instead of hours, and tells you the real speed.

```bash
sed -e 's/^run_name: .*/run_name: trial_qwen/' \
    -e 's/^  limit_per_dataset: 500/  limit_per_dataset: 20/' \
    -e 's/^  epochs: 3/  epochs: 3\n  max_steps: 20/' \
    configs/qwen2_5_vl_7b_lora.yaml > configs/trial_qwen.yaml
C=configs/trial_qwen.yaml
python code/01_build_probe.py $C
python code/02_build_train.py $C
python code/03_finetune.py $C
python code/04_probe_checkpoints.py $C
python code/05_analyze.py $C
python code/06_figures.py $C
```

What to look for:
- `02_build_train` prints how many questions were dropped because their image is in the suite. A large share of VQA-RAD is expected.
- `03_finetune` prints `checkpoint step N: train loss ..., val loss ...`. The loss should fall. If it stops with **"LoRA target ... matched no modules"**, send me the module names it prints.
- If it stops with **CUDA out of memory**, lower `max_image_side` in the config (for example to 768) or switch to Gemma-3-4B.
- Note how many minutes each step takes. For the full run, training time ≈ (trial training minutes ÷ 20) × the total steps printed at the start of `03_finetune`. Probing time ≈ (trial probe minutes per checkpoint) × 25 (500 instead of 20 questions per dataset) × the number of checkpoints.

Delete the trial afterwards: `rm -r runs/trial_qwen configs/trial_qwen.yaml`.

## 6. Full run: build the probe and training sets

```bash
C=configs/qwen2_5_vl_7b_lora.yaml
python code/01_build_probe.py $C
python code/02_build_train.py $C
cat runs/qwen2_5_vl_7b_lora_slake_vqarad/train_data/build_report.txt
```
**Do not rebuild the probe set after this point.** Every checkpoint must answer the same questions.

## 7. Check that step 0 matches GroundCheck (before spending hours on training)

Step 0 is saved as the first act of training, so start training and check step 0 in a second terminal once `checkpoints/step_000000` appears:

```bash
CUDA_VISIBLE_DEVICES=4 nohup python code/03_finetune.py $C > logs_finetune.txt 2>&1 &    # pick a free GPU with nvidia-smi
# once runs/qwen2_5_vl_7b_lora_slake_vqarad/checkpoints/step_000000 exists, on ANOTHER free GPU:
CUDA_VISIBLE_DEVICES=5 python code/04_probe_checkpoints.py $C --steps 0
python code/07_check_step0.py $C
```
`07_check_step0.py` prints, per dataset, the accuracy here and in GroundCheck, the share of questions with the same right/wrong result, and the confidence difference. It ends with **PASS** or **CHECK**. If it says CHECK, stop training (`kill %1`) and compare the model revision, `max_image_side`, `dtype` and transformers version with GroundCheck's `results/qwen2_5_vl_7b/run_meta.json`.

With only one GPU, let training finish first, then run the two commands above.

## 8. Probe every checkpoint

```bash
CUDA_VISIBLE_DEVICES=4 nohup python code/04_probe_checkpoints.py $C > logs_probe.txt 2>&1 &
tail -f logs_probe.txt
```
This is the longest step. If it is interrupted, run the same command again and it picks up where it stopped.

## 9. Tables and figures (CPU is fine)

```bash
python code/05_analyze.py $C
python code/06_figures.py $C
```
Results land in `runs/qwen2_5_vl_7b_lora_slake_vqarad/tables/` (column meanings are in `docs/CODEBOOK.md`) and `figures/`. Start with:
- `tables/summary.json`: the change from step 0 to the end in ECE and AUROC per estimator, and the share of questions learned, forgotten and ending as confident errors.
- `figures/fig1_reliability_over_training.png` and `fig2_change_vs_base.png`.

## 10. Second backbone and seeds

Repeat steps 6 to 9 with `configs/gemma3_4b_lora.yaml`. Before writing up a result, rerun the main model with two more seeds: copy the config, change `run_name` and `train.seed` (1, 2), and repeat steps 6 to 9. A change that shows up in all three seeds is a finding; one that appears in only one seed is noise.

## Running as a Slurm job

```bash
#!/bin/bash
#SBATCH --job-name=rq1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --partition=<GPU partition from the help desk>
module load <python/cuda module from the help desk>
cd $HOME/rq/confidence-drift-finetuning
C=configs/qwen2_5_vl_7b_lora.yaml
python code/03_finetune.py $C && python code/04_probe_checkpoints.py $C && \
python code/05_analyze.py $C && python code/06_figures.py $C && python code/07_check_step0.py $C
```
Run steps 1 to 6 interactively first. Submit with `sbatch rq1.sh` and watch it with `squeue -u $USER`.

## Saving the results

```bash
cd ~/rq/confidence-drift-finetuning
zip -r rq1_results.zip runs/*/tables runs/*/figures runs/*/train_plan.json runs/*/train_log.jsonl \
    runs/*/train_data/build_report.txt runs/*/checkpoints/*/checkpoint_meta.json
```
This leaves out the checkpoint weights, which are large and can be regenerated. Keep them on the cluster if you may want to probe more questions or variants later.
