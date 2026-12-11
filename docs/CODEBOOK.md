# Codebook: files written to runs/<run>/

## Training
- `train_data/train.jsonl`, `val.jsonl`: one training question per line: `ex_id, dataset, image_path, question, answer, answer_type (closed|choice|open), options, prompt` (exact GroundCheck wording) and `target` (text the model is trained to produce).
- `train_data/build_report.txt`: questions read and dropped (image overlap with the suite) per dataset.
- `train_plan.json`: total optimizer steps, steps per epoch, checkpoint schedule.
- `train_order.jsonl`: `step, epoch, ex_id` for every training question shown, in order.
- `train_log.jsonl`: `step, loss, lr, minutes` every `log_every` steps.
- `checkpoints/step_XXXXXX/`: LoRA weights plus `checkpoint_meta.json` (`step, epoch, examples_seen, lr, train_loss_recent, val_loss, saved`).

## Probing
- `probe_set.json`: `item_id, dataset, split (cal|test), answer_type, domain (in_domain|out_of_domain)`.
- `probe/step_XXXXXX.jsonl`: one line per question and variant: `item_id, step, variant, answer_type, pred, correct, a0` (original answer), `p_a0` (confidence in the original answer; for variants this is the RQ2 link), `conf_msp, conf_entropy, conf_margin, entropy_nats`, closed-set `probs`, open-question `gen_text, min_token_prob, n_tokens`, optional `conf_verbal, verbal_text, conf_consistency`.

## Tables (`tables/`)
- `long.csv`: question × checkpoint × estimator: `conf, correct`, plus dataset, domain, split, epoch, examples_seen. Only questions answered at every checkpoint are kept.
- `reliability_by_checkpoint.csv`: per dataset × estimator × step (test half): `n, accuracy, mean_conf, ece, brier, auroc, aurc, overconf` (mean confidence minus accuracy), each with `_lo/_hi` bootstrap 95% CIs.
- `reliability_change_vs_base.csv`: the same metrics as `d_<metric>` = value at step minus value at step 0, with paired-bootstrap CIs (`d_<metric>_lo/_hi`; the same resampled questions at both steps). `d_ece_lo > 0` means calibration got reliably worse.
- `case_trajectories.csv`: per question × estimator: `correct_base, correct_final, learned` (wrong→right), `forgotten` (right→wrong at the end), `forgotten_ever` (any right→wrong step), `n_flips, first_correct_step, conf_base, conf_final, d_conf, conf_max, conf_min, conf_path_length` (total movement), `share_conf_up, brier_base, brier_final, category_base, category_final`.
- `transitions_vs_base.csv`: counts moving from each step-0 category to each category at each step. Categories: `correct_confident, correct_unsure, wrong_unsure, wrong_confident` (confident = conf ≥ `analysis.confident_threshold`).
- `category_shares.csv`: share of questions in each category per dataset × estimator × step.
- `rank_stability.csv`: Spearman correlation of per-question confidence with step 0 and with the previous checkpoint.
- `estimator_agreement.csv`: Spearman correlation between pairs of estimators at each step.
- `evidence_dependence_by_checkpoint.csv` (only if variants were probed): mean drop in confidence in the original answer under each GroundCheck variant, for all questions and for correctly answered ones.
- `summary.json`: final-vs-base changes and case-level rates for MSP.

## Estimators
| Name | Closed-set questions | Open questions |
|---|---|---|
| `msp` | probability of the chosen option | geometric-mean token probability of the greedy answer |
| `entropy` | 1 − H(p)/log K | exp(−mean token entropy) |
| `margin` | top-1 minus top-2 option probability | mean top-1 minus top-2 token probability |
| `platt_msp` | MSP after Platt scaling refitted per checkpoint on the `cal` half | same |
| `verbal` | "Confidence: N" stated by the model (optional) | same |
| `consistency` | share of k samples agreeing with the greedy answer (optional) | same |
