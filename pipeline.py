"""The full experiment, run over 5 seeds: pretrain -> freeze -> adapt -> eval.

Every arm is scored on the SAME held-out splits per seed:
- target test (did fine-tuning teach the new domain?)
- target shift-only slice (did it learn the flipped phrases?)
- source test (forgetting: did adapting destroy the original skill?)

Reported numbers are mean +/- std across seeds. Only parameter counts,
the frozen-base check and the merge check are exact by construction.
Deterministic: fixed seeds, full-batch gradient descent, stable hashing.
"""
import copy

import numpy as np

import generator
import metrics
import model as M

RANKS = (2, 4, 8)
SEEDS = (1, 2, 3, 4, 5)
EPOCHS = 300
LR = 0.5
ARMS = ("base_frozen", "lora_r2", "lora_r4", "lora_r8", "full_finetune")


def _xy(tickets, proj):
    feats = M.featurize([t["text"] for t in tickets], proj)
    y = np.array([generator.INTENT_ID[t["intent"]] for t in tickets])
    return feats, y


def _run_seed(seed):
    proj = M.make_projection()
    src_x, src_y = _xy(generator.source_train(seed=100 + seed), proj)
    srctest_x, srctest_y = _xy(generator.source_test(seed=500 + seed), proj)
    tgt_x, tgt_y = _xy(generator.target_train(seed=200 + seed), proj)
    test_x, test_y = _xy(generator.target_test(seed=300 + seed), proj)
    shift_x, shift_y = _xy(generator.target_test_shift_only(seed=400 + seed), proj)
    score_x, score_y = _xy(generator.source_test_core_only(seed=600 + seed), proj)

    base = M.BaseModel()
    M.train_base(base, src_x, src_y, epochs=EPOCHS, lr=LR)
    base_hash_before = base.weights_hash()

    def acc(m, adapter, x, y):
        return metrics.accuracy(y, M.predict(m, x, adapter))

    out = {"base_params": base.param_count(), "arms": {}}
    out["arms"]["base_frozen"] = {
        "target_accuracy": acc(base, None, test_x, test_y),
        "target_macro_f1": metrics.macro_f1(test_y, M.predict(base, test_x, None)),
        "shift_accuracy": acc(base, None, shift_x, shift_y),
        "source_accuracy": acc(base, None, srctest_x, srctest_y),
        "source_core_accuracy": acc(base, None, score_x, score_y),
        "trainable_params": 0,
    }
    adapters = {}
    for rank in RANKS:
        ad = M.LoRAAdapter(rank=rank, seed=23 + seed)
        M.train_lora(base, ad, tgt_x, tgt_y, epochs=EPOCHS, lr=LR)
        adapters[rank] = ad
        out["arms"][f"lora_r{rank}"] = {
            "target_accuracy": acc(base, ad, test_x, test_y),
            "target_macro_f1": metrics.macro_f1(test_y, M.predict(base, test_x, ad)),
            "shift_accuracy": acc(base, ad, shift_x, shift_y),
            "source_accuracy": acc(base, ad, srctest_x, srctest_y),
            "source_core_accuracy": acc(base, ad, score_x, score_y),
            "trainable_params": ad.param_count(),
        }
    full = copy.deepcopy(base)
    M.train_full(full, tgt_x, tgt_y, epochs=EPOCHS, lr=LR)
    out["arms"]["full_finetune"] = {
        "target_accuracy": acc(full, None, test_x, test_y),
        "target_macro_f1": metrics.macro_f1(test_y, M.predict(full, test_x, None)),
        "shift_accuracy": acc(full, None, shift_x, shift_y),
        "source_accuracy": acc(full, None, srctest_x, srctest_y),
        "source_core_accuracy": acc(full, None, score_x, score_y),
        "trainable_params": full.param_count(),
    }
    merged_pred = M.predict_merged(M.merged_weights(base, adapters[4]), test_x)
    out["checks"] = {
        "base_weights_frozen": base.weights_hash() == base_hash_before,
        "merge_matches_adapted": bool(
            (merged_pred == M.predict(base, test_x, adapters[4])).all()),
        "adapter_starts_as_noop": _adapter_noop_check(proj),
    }
    out["sizes"] = {"source_train": len(src_y), "target_train": len(tgt_y),
                    "target_test": len(test_y), "shift_test": len(shift_y),
                    "source_test": len(srctest_y),
                    "source_core_test": len(score_y)}
    return out


def _adapter_noop_check(proj):
    base = M.BaseModel()
    x, _ = _xy(generator.target_test(), proj)
    ad = M.LoRAAdapter(rank=4)
    return bool((M.predict(base, x, ad) == M.predict(base, x, None)).all())


def run_experiment(seeds=SEEDS):
    runs = [_run_seed(s) for s in seeds]
    agg = {"n_seeds": len(runs), "base_params": runs[0]["base_params"],
           "sizes": runs[0]["sizes"], "arms": {},
           "checks": runs[0]["checks"]}
    for arm in ARMS:
        agg["arms"][arm] = {"trainable_params": runs[0]["arms"][arm]["trainable_params"]}
        for key in ("target_accuracy", "target_macro_f1", "shift_accuracy",
                    "source_accuracy", "source_core_accuracy"):
            vals = np.array([r["arms"][arm][key] for r in runs])
            agg["arms"][arm][key] = {"mean": round(float(vals.mean()), 4),
                                     "std": round(float(vals.std()), 4)}
    agg["checks"] = {k: all(r["checks"][k] for r in runs) for k in runs[0]["checks"]}
    return agg
