"""Golden evals for lora-finetune-eval-kit.

Exact pins: parameter counts, the frozen-base check, the merge check, the
no-op check — these hold by construction. Tolerance pins: the accuracy
means across 5 seeds (band +/- 0.02) — a single seed's number would be
noise dressed as precision, so the eval asserts the band, not a point.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline

TOL = 0.02
CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


R = pipeline.run_experiment()


@case("param counts exact: base 6628, r2 520, r4 1040, r8 2080")
def _():
    assert R["base_params"] == 6628
    assert R["arms"]["lora_r2"]["trainable_params"] == 520
    assert R["arms"]["lora_r4"]["trainable_params"] == 1040
    assert R["arms"]["lora_r8"]["trainable_params"] == 2080
    assert R["arms"]["full_finetune"]["trainable_params"] == 6628


@case("frozen base is bit-identical after LoRA training (all seeds)")
def _():
    assert R["checks"]["base_weights_frozen"] is True


@case("merged weights reproduce adapted predictions exactly (all seeds)")
def _():
    assert R["checks"]["merge_matches_adapted"] is True


@case("fresh adapter is an exact no-op")
def _():
    assert R["checks"]["adapter_starts_as_noop"] is True


@case("BEFORE: frozen base target accuracy 0.75 (the planted gap)")
def _():
    m = R["arms"]["base_frozen"]["target_accuracy"]["mean"]
    assert abs(m - 0.75) <= TOL, m


@case("BEFORE: frozen base shift-slice accuracy 0.00")
def _():
    m = R["arms"]["base_frozen"]["shift_accuracy"]["mean"]
    assert abs(m - 0.0) <= TOL, m


@case("BEFORE: frozen base source accuracy 1.00 (no gap at home)")
def _():
    m = R["arms"]["base_frozen"]["source_accuracy"]["mean"]
    assert abs(m - 1.0) <= TOL, m


@case("AFTER: LoRA r4 target accuracy >= 0.99")
def _():
    m = R["arms"]["lora_r4"]["target_accuracy"]["mean"]
    assert m >= 0.99, m


@case("AFTER: LoRA r4 shift-slice accuracy 1.00")
def _():
    m = R["arms"]["lora_r4"]["shift_accuracy"]["mean"]
    assert abs(m - 1.0) <= TOL, m


@case("rank 2 already saturates this shift (honest negative for rank scaling)")
def _():
    m = R["arms"]["lora_r2"]["target_accuracy"]["mean"]
    assert m >= 0.99, m


@case("forgetting bill: adapted source accuracy 0.75 = exactly the flipped slice")
def _():
    for arm in ("lora_r4", "full_finetune"):
        m = R["arms"][arm]["source_accuracy"]["mean"]
        assert abs(m - 0.75) <= TOL, (arm, m)


@case("no collateral forgetting: source-CORE accuracy stays 1.00 after adapting")
def _():
    for arm in ("lora_r2", "lora_r4", "lora_r8", "full_finetune"):
        m = R["arms"][arm]["source_core_accuracy"]["mean"]
        assert abs(m - 1.0) <= TOL, (arm, m)


@case("full fine-tune baseline also recovers target (>= 0.99)")
def _():
    m = R["arms"]["full_finetune"]["target_accuracy"]["mean"]
    assert m >= 0.99, m


@case("LoRA r4 uses < 16% of the full fine-tune's trainable parameters")
def _():
    ratio = (R["arms"]["lora_r4"]["trainable_params"]
             / R["arms"]["full_finetune"]["trainable_params"])
    assert ratio < 0.16, ratio


def main():
    failed = 0
    for name, fn in CASES:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}  -> {e}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} evals passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
