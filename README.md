# Confidence drift under fine-tuning (RQ1)

**Status:** DRAFT v0.1.0. The pipeline is tested end to end on a CPU with a toy model; no real model has been fine-tuned with it yet. | **License:** MIT

**Research question (RQ1, Measure):** how does fine-tuning change the reliability of existing confidence estimators, tracked on the same cases over training?

**In plain terms:** a medical vision-language model reports how sure it is. Fine-tuning makes it more accurate, but it can also make it overconfident, or make its confidence worse at telling right answers from wrong ones. This project fine-tunes a model, saves snapshots (checkpoints) along the way, and has every snapshot answer the *same* fixed set of questions. It then measures, snapshot by snapshot, how trustworthy each standard confidence score is, and follows every single question through training: when it was learned, whether it was later forgotten, and whether it ended as a confident mistake.

It is the companion to [GroundCheck / evidence-grounded-confidence](https://github.com/Racta-1/evidence-grounded-confidence) (RQ2), and reuses its question suite, prompt wording, answer matching, model loading and metrics, so step 0 here matches GroundCheck's base-model numbers.

## Design

| Piece | What it does | Where |
|---|---|---|
| Training set | SLAKE (English) and VQA-RAD official training splits. Any training image that matches or nearly matches a GroundCheck suite image is dropped (VQA-RAD's official split reuses test images, so many VQA-RAD questions go). | `code/02_build_train.py`, `src/ftdrift/data.py` |
| Fine-tuning | LoRA on the language model only (vision encoder frozen), answer tokens supervised, cosine schedule. | `code/03_finetune.py`, `src/ftdrift/train.py` |
| Checkpoints | Step 0 (= original model), about 12 log-spaced steps (dense early, where change is fastest), and every epoch end. Each has its step, epoch, questions seen, learning rate, train loss and validation loss. The order questions were shown is logged. | `runs/<run>/checkpoints/step_XXXXXX/` |
| Probe set | A fixed, seeded sample from the GroundCheck suite (default 500 per dataset). SLAKE and VQA-RAD are in-domain; PathVQA and MedXpertQA are out-of-domain. The `cal` half refits Platt scaling per checkpoint and the `test` half measures reliability. | `code/01_build_probe.py` |
| Estimators | Max softmax probability (MSP), 1 − normalized entropy, top-2 margin, Platt-scaled MSP; optionally verbalized confidence and sampling consistency. Open answers use token-level versions. | `src/ftdrift/estimators.py` |
| Probing | Every checkpoint answers every probe question; one line per question per checkpoint. Optional GroundCheck variants (image swapped, region hidden) track evidence dependence over training, which links to RQ2. | `code/04_probe_checkpoints.py` |
| Analysis | Per-checkpoint ECE, Brier, AUROC, AURC and overconfidence with bootstrap CIs. Paired-bootstrap change from step 0 (same cases). Per-case trajectories (learned, forgotten, flips, confidence path), four-state transitions (right/wrong × sure/unsure), rank stability, and estimator agreement. | `code/05_analyze.py`, `src/ftdrift/tracking.py` |
| Figures | Reliability over training, change vs step 0, case categories per checkpoint, individual case trajectories. | `code/06_figures.py` |

Table columns are described in [docs/CODEBOOK.md](docs/CODEBOOK.md).

## Run it

Full copy-paste guide, including GPU needs, a 20-step trial run and the step-0 check: [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).

```bash
# 0. GroundCheck next to this repo, with its data fetched and suite built
git clone https://github.com/Racta-1/evidence-grounded-confidence ../evidence-grounded-confidence
(cd ../evidence-grounded-confidence && python code/01_fetch.py && python code/02_build_suite.py)
pip install -r requirements.txt

# 1. CPU check of the whole pipeline with a toy model (about 10 seconds)
python -m pytest -q tests
python tests/toy_data.py runs/_toy_groundcheck
for s in 01_build_probe 02_build_train 03_finetune 04_probe_checkpoints 05_analyze 06_figures; do
  python code/$s.py configs/toy_smoke.yaml; done

# 2. Real run (one GPU, about 40 GB for Qwen2.5-VL-7B in bf16 with LoRA)
C=configs/qwen2_5_vl_7b_lora.yaml
python code/01_build_probe.py $C        # fixed probe set; never rebuild once probing starts
python code/02_build_train.py $C        # read build_report.txt: how many VQA-RAD questions were dropped
python code/03_finetune.py $C           # checkpoints in runs/<run>/checkpoints/
python code/04_probe_checkpoints.py $C  # longest step: every checkpoint x every probe question
python code/05_analyze.py $C
python code/06_figures.py $C
```

Then `python code/07_check_step0.py $C` checks that step 0 reproduces GroundCheck's base-model answers and confidence on the probe questions.

Configs: `configs/qwen2_5_vl_7b_lora.yaml` (main), `configs/gemma3_4b_lora.yaml` (Gemma-3-4B is the general base of MedGemma-4B, so your own fine-tune can be set beside Google's medical one), `configs/toy_smoke.yaml` (CPU check).

## Known limitations (v0.1)

1. LoRA only. Full fine-tuning may change confidence differently; the trainer would need a full-weights checkpoint path.
2. One seed per run. Run several seeds (`train.seed`) before claiming that a change comes from fine-tuning rather than training noise.
3. Answers to open questions are scored by GroundCheck's matching rule, not by a clinician (see GroundCheck's LIMITATIONS 8).
4. MIMIC-CXR is excluded from the probe by default (`probe.include_private: true` turns it on). If you do, outputs stay on your machine only, under the data use agreement.
5. The default LoRA target pattern assumes transformers ≥ 4.52 module names. If it matches nothing, the trainer stops and prints example module names to fix it.
6. Not yet run on a GPU. The Hugging Face path (LoRA training, checkpoint swapping, token-level scoring) is written against the transformers and peft APIs but has only been exercised through the toy model so far.
