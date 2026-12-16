import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generator
import metrics
import model as M
import pipeline


class TestAdapterMath(unittest.TestCase):
    def test_fresh_adapter_is_exact_noop(self):
        proj = M.make_projection()
        base = M.BaseModel()
        feats = M.featurize([t["text"] for t in generator.target_test()], proj)
        ad = M.LoRAAdapter(rank=4)
        self.assertTrue((M.predict(base, feats, ad)
                         == M.predict(base, feats, None)).all())

    def test_delta_shapes_match_weights(self):
        ad = M.LoRAAdapter(rank=4)
        base = M.BaseModel()
        self.assertEqual(ad.delta_W1().shape, base.W1.shape)
        self.assertEqual(ad.delta_W2().shape, base.W2.shape)

    def test_param_counts(self):
        ad = M.LoRAAdapter(rank=4)
        # (64*4 + 4*96) + (96*4 + 4*4) = 640 + 400
        self.assertEqual(ad.param_count(), 1040)
        self.assertEqual(M.LoRAAdapter(rank=2).param_count(), 520)
        self.assertEqual(M.LoRAAdapter(rank=8).param_count(), 2080)
        self.assertLess(ad.param_count(), M.BaseModel().param_count())

    def test_gradient_check_finite_differences(self):
        """Hand-derived backprop vs central finite differences (float64).

        This is the check that makes 'manual backprop' a claim with
        evidence: every adapter parameter's analytic gradient must match
        the numeric one to ~1e-6 relative error.
        """
        proj = M.make_projection()
        base = M.BaseModel()
        tickets = generator.target_train(seed=999)[:24]
        feats = M.featurize([t["text"] for t in tickets], proj)
        y = np.array([generator.INTENT_ID[t["intent"]] for t in tickets])
        ad = M.LoRAAdapter(rank=2)
        # Move B off zero so all four matrices have non-trivial grads.
        rng = np.random.default_rng(5)
        ad.B1 = rng.normal(0, 0.1, ad.B1.shape)
        ad.B2 = rng.normal(0, 0.1, ad.B2.shape)
        _, grads = M.adapter_loss_and_grads(base, ad, feats, y)
        eps = 1e-6
        for mat, grad in zip((ad.A1, ad.B1, ad.A2, ad.B2), grads):
            num = np.zeros_like(mat)
            it = np.nditer(mat, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig = mat[idx]
                mat[idx] = orig + eps
                lp = M.adapter_loss(base, ad, feats, y)
                mat[idx] = orig - eps
                lm = M.adapter_loss(base, ad, feats, y)
                mat[idx] = orig
                num[idx] = (lp - lm) / (2 * eps)
                it.iternext()
            rel = np.abs(num - grad).max() / max(1.0, np.abs(grad).max())
            self.assertLess(rel, 1e-5, f"gradient mismatch, rel err {rel}")


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = pipeline.run_experiment(seeds=(1,))

    def test_base_weights_frozen_bit_exact(self):
        self.assertTrue(self.res["checks"]["base_weights_frozen"])

    def test_merge_matches_adapted(self):
        self.assertTrue(self.res["checks"]["merge_matches_adapted"])

    def test_base_fails_on_shift(self):
        arm = self.res["arms"]["base_frozen"]
        self.assertEqual(arm["shift_accuracy"]["mean"], 0.0)
        self.assertEqual(arm["target_accuracy"]["mean"], 0.75)
        self.assertEqual(arm["source_accuracy"]["mean"], 1.0)

    def test_lora_recovers_target(self):
        for rank in (2, 4, 8):
            arm = self.res["arms"][f"lora_r{rank}"]
            self.assertGreaterEqual(arm["target_accuracy"]["mean"], 0.99)
            self.assertEqual(arm["shift_accuracy"]["mean"], 1.0)

    def test_forgetting_is_only_the_flipped_phrases(self):
        # Source accuracy drops to exactly 0.75 (the 25% shift slice) for
        # every adapted arm, while source-CORE accuracy stays at 1.0:
        # adapting necessarily unlearns the old meaning of the flipped
        # phrases, and costs nothing on unambiguous phrases.
        for arm_name in ("lora_r4", "full_finetune"):
            arm = self.res["arms"][arm_name]
            self.assertEqual(arm["source_accuracy"]["mean"], 0.75)
            self.assertEqual(arm["source_core_accuracy"]["mean"], 1.0)

    def test_training_reduces_loss_and_keeps_base_untouched(self):
        proj = M.make_projection()
        base = M.BaseModel()
        sx = M.featurize([t["text"] for t in generator.source_train()], proj)
        sy = np.array([generator.INTENT_ID[t["intent"]]
                       for t in generator.source_train()])
        M.train_base(base, sx, sy, epochs=50, lr=0.5)
        before = base.weights_hash()
        tx = M.featurize([t["text"] for t in generator.target_train()], proj)
        ty = np.array([generator.INTENT_ID[t["intent"]]
                       for t in generator.target_train()])
        ad = M.LoRAAdapter(rank=4)
        losses = M.train_lora(base, ad, tx, ty, epochs=50, lr=0.5)
        self.assertLess(losses[-1], losses[0])
        self.assertEqual(base.weights_hash(), before)


class TestAdapterIO(unittest.TestCase):
    def test_save_load_roundtrip(self):
        import tempfile, os
        ad = M.LoRAAdapter(rank=4)
        ad.B1[:] = 0.01
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "adapter.npz")
            M.save_adapter(ad, p)
            back = M.load_adapter(p)
        self.assertTrue(np.array_equal(back.A1, ad.A1))
        self.assertTrue(np.array_equal(back.B1, ad.B1))
        self.assertEqual(back.rank, 4)


class TestGeneratorAndMetrics(unittest.TestCase):
    def test_shift_labels_flip(self):
        src = {t["text"].split()[-2] + " " + t["text"].split()[-1]: t["intent"]
               for t in generator.generate("source", 1, 0, 300)}
        tgt = {t["text"].split()[-2] + " " + t["text"].split()[-1]: t["intent"]
               for t in generator.generate("target", 1, 0, 300)}
        for phrase, (s_int, t_int) in generator.SHIFT_PHRASES.items():
            self.assertEqual(src[phrase], s_int)
            self.assertEqual(tgt[phrase], t_int)
            self.assertNotEqual(s_int, t_int)

    def test_split_sizes(self):
        self.assertEqual(len(generator.target_train()), 240)
        self.assertEqual(len(generator.target_test()), 320)
        self.assertEqual(len(generator.target_test_shift_only()), 75)

    def test_metrics_sanity(self):
        y = np.array([0, 1, 2, 3])
        self.assertEqual(metrics.accuracy(y, y), 1.0)
        self.assertEqual(metrics.macro_f1(y, y), 1.0)
        self.assertEqual(metrics.accuracy(y, np.array([0, 0, 0, 0])), 0.25)

    def test_full_finetune_baseline_also_recovers(self):
        res = pipeline.run_experiment(seeds=(1,))
        self.assertGreaterEqual(
            res["arms"]["full_finetune"]["target_accuracy"]["mean"], 0.99)


if __name__ == "__main__":
    unittest.main()
