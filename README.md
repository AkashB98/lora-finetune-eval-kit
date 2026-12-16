# lora-finetune-eval-kit

**LoRA fine-tuning implemented from scratch in numpy — a frozen base model, low-rank adapters trained by hand-written backprop, and a before/after eval harness that also itemises the forgetting bill.**

This is a personal, open-source learning project: my first hands-on training build, written to understand how fine-tuning actually works on the inside — freezing, the low-rank update, merging, and the parameter-efficiency trade-off — rather than to call a framework and watch it happen. Everything runs on CPU in about 25 seconds.

> **Synthetic data only.** Every ticket is generated from templates by a seeded generator. No real tickets, no real user text, no personal data.

## What this does NOT demonstrate

Plainly, up front:

- **This is not fine-tuning an LLM.** The model is a tiny classifier (6,628 parameters) trained on synthetic support tickets. The numbers say nothing about real language-model performance.
- **It does not reproduce the LoRA paper's results**, and it makes no general claim like "LoRA cuts training cost by X%." The parameter counts below are this kit's own arithmetic, nothing more.
- **It is not production or professional training experience.** It is a from-scratch study of the mechanics, with the gradient math verified against finite differences so the mechanics are provably the real ones.
- The base model's features are a frozen hashed bag-of-words projection — a stand-in for a pretrained representation, not a pretrained transformer.

What it *does* demonstrate: the LoRA update rule (`W' = W + (α/r)·A·B`) implemented and gradient-checked by hand, a real train/eval split under a planted domain shift, a rank sweep, a full fine-tune baseline for comparison, and an eval harness that measures both the gain and what the gain cost the original task.

## The experiment

A base classifier is trained ("pretrained") on a SOURCE support desk, then frozen. The TARGET desk uses the same four intents (billing / technical / account / shipping) — but three phrases change meaning there:

| phrase | source intent | target intent |
|---|---|---|
| card declined | technical | billing |
| charged twice | technical | billing |
| locked out | technical | account |

The shift is planted in the generator and disclosed here, not hidden: 25% of the target test split is built from these phrases, so the frozen base has a specific, measurable failure. Adapters are then trained on 240 target examples and scored on held-out target data, on a shift-only slice, and back on source data (the forgetting check). All figures are mean ± std over 5 seeds.

## Headline results (5 seeds)

| arm | trainable params | target acc (before → after) | shift-slice acc | source acc | source-core acc |
|---|---|---|---|---|---|
| frozen base | 0 | 0.7500 | 0.0000 | 1.0000 | 1.0000 |
| LoRA rank 2 | 520 (7.8% of base) | **1.0000** | 1.0000 | 0.7500 | 1.0000 |
| LoRA rank 4 | 1,040 (15.7%) | **1.0000** | 1.0000 | 0.7500 | 1.0000 |
| LoRA rank 8 | 2,080 (31.4%) | **1.0000** | 1.0000 | 0.7500 | 1.0000 |
| full fine-tune baseline | 6,628 (100%) | **1.0000** | 1.0000 | 0.7500 | 1.0000 |

Read honestly:

- **The gap and the recovery are real but the task is easy.** Rank 2 already saturates it — the flipped mapping is low-dimensional almost by construction, so this kit shows *no* rank-scaling effect, and says so instead of manufacturing one.
- **The forgetting bill is exactly the flipped slice, for every method.** Source accuracy falls 1.00 → 0.75 after adapting, and that 0.25 is precisely the tickets whose labels changed: learning the new meaning *is* unlearning the old one. On unambiguous source phrases (source-core), every arm — LoRA and full fine-tune alike — retains 1.0000. On this synthetic task LoRA's advantage is parameter efficiency, not retention; the harness would have shown a retention difference if one existed.
- **Integrity checks, all green:** the frozen base is bit-identical before/after LoRA training (SHA-256 over the weight bytes); a fresh adapter is an exact no-op; merged weights (`W + ΔW` folded in) reproduce the adapted model's predictions exactly; the hand-written gradients match central finite differences to <1e-5 relative error.

## Quickstart

```bash
pip install numpy
python3 demo.py                  # the full table, one run
python3 cli.py run               # same experiment via the CLI
python3 cli.py check             # integrity checks only (exit 0 = pass)
python3 -m unittest discover -s tests   # 15 tests, incl. the gradient check
python3 evals/run_evals.py       # 14 golden evals
```

## Layout

- `generator.py` — synthetic ticket generator; the planted shift lives here, documented.
- `model.py` — featurisation, the base MLP, the LoRA adapter, manual backprop, merge + save/load.
- `pipeline.py` — the 5-seed experiment (pretrain → freeze → adapt → score all splits).
- `metrics.py` — accuracy / macro-F1, no sklearn.
- `cli.py` / `demo.py` — entry points.
- `tests/` — unit tests incl. the finite-difference gradient check.
- `evals/run_evals.py` — golden evals: exact pins for counts/checks, tolerance bands for accuracies.

## POC framing

- **Problem:** a model that is perfect on its home distribution can fail in a specific, diagnosable way when the same words change meaning in a new domain — and "fine-tune it" is a claim that should come with a measured before/after and a measured cost.
- **Success criteria, declared up front:** (1) the frozen base shows the planted gap (target 0.75, shift slice 0.00) while scoring 1.00 at home; (2) a LoRA adapter trained on 240 examples closes the target gap; (3) the base weights provably never move; (4) forgetting is measured, not assumed — split into "the flipped slice" vs "everything else."
- **Result:** all four criteria met on the seeded data — see the table. The rank sweep's flat line and the identical forgetting bill across methods are reported as findings, not hidden as disappointments.

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021 (arXiv:2106.09685) — the update rule implemented here.
- Sibling kit (planned): `preference-tuning-dpo-starter-kit` — DPO loss mechanics on the same tiny model family (Rafailov et al., 2023, arXiv:2305.18290).
