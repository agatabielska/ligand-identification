"""Automated unit and integration tests for src/xai/."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np

from src.xai import METHODS
from src.xai.adapters.base import ModelAdapter, discover_checkpoints
from src.xai.runner import explain_sample
from src.xai.storage import XaiStoreReader, XaiStoreWriter, store_dir_for
from src.xai.superpoints import segment_superpoints
from src.xai.targets import adaptive_keep_prob, logit_margin, min_keep_points
from src.xai.types import PointCloudSample, XaiConfig


class _SyntheticSignedAdapter(ModelAdapter):
    """Analytical 3-class point-cloud model with known positive (+X) and negative (-X) regions.

    Class 0 logit = +sum(density for x > +1.5 Å) - sum(density for x < -1.5 Å)
    Class 1 logit = 0.0
    Class 2 logit = -0.5
    Thus points at x > +1.5 Å strictly SUPPORT class 0, points at x < -1.5 Å strictly OPPOSE class 0,
    and points near x ~ 0 are neutral.
    """

    def __init__(self, num_classes: int = 3) -> None:
        self.model_name = "synthetic"
        self.dataset_name = "UP"
        self.objective = "val_acc"
        self.checkpoint_path = Path("synthetic.ckpt")
        self.num_classes = num_classes

    def predict_logits_batch(
        self,
        clouds: Sequence[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 128,
    ) -> np.ndarray:
        out = np.zeros((len(clouds), self.num_classes), dtype=np.float32)
        for i, (idx_zyx, vals) in enumerate(clouds):
            if len(idx_zyx) == 0:
                out[i, 0] = -1.0
                out[i, 1] = 0.0
                out[i, 2] = -0.5
                continue
            # Convert voxel x (col 2) to Ångström centered at 10.0 Å (voxel 50)
            x_ang = idx_zyx[:, 2].astype(np.float64) * 0.2 - 10.0
            v = vals.astype(np.float64)
            pos_contrib = float(v[x_ang > 1.5].sum())
            neg_contrib = float(v[x_ang < -1.5].sum())
            out[i, 0] = float(0.15 * pos_contrib - 0.10 * neg_contrib)
            out[i, 1] = 0.0
            out[i, 2] = -0.5
        return out


class _ConstantDummyAdapter(ModelAdapter):
    """Flat, default-predicting model returning identical logits regardless of input."""

    def __init__(self) -> None:
        self.model_name = "flat"
        self.dataset_name = "TU"
        self.objective = "val_acc"
        self.checkpoint_path = Path("flat.ckpt")

    def predict_logits_batch(
        self,
        clouds: Sequence[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 128,
    ) -> np.ndarray:
        out = np.zeros((len(clouds), 3), dtype=np.float32)
        out[:, 0] = 5.0
        out[:, 1] = 1.0
        out[:, 2] = -1.0
        return out


def _make_synthetic_sample(
    n_pos: int = 80,
    n_mid: int = 80,
    n_neg: int = 80,
    true_class: str = "ATP",
    true_idx: int = 0,
    seed: int = 0,
) -> PointCloudSample:
    rng = np.random.default_rng(seed)
    # 3 distinct clusters along X (voxel col 2): +3 Å (x=65), 0 Å (x=50), -3 Å (x=35)
    pos_zyx = np.column_stack(
        [
            rng.normal(50.0, 2.0, n_pos),
            rng.normal(50.0, 2.0, n_pos),
            rng.normal(65.0, 2.0, n_pos),
        ]
    )
    mid_zyx = np.column_stack(
        [
            rng.normal(50.0, 2.0, n_mid),
            rng.normal(50.0, 2.0, n_mid),
            rng.normal(50.0, 2.0, n_mid),
        ]
    )
    neg_zyx = np.column_stack(
        [
            rng.normal(50.0, 2.0, n_neg),
            rng.normal(50.0, 2.0, n_neg),
            rng.normal(35.0, 2.0, n_neg),
        ]
    )
    idx_zyx = np.vstack([pos_zyx, mid_zyx, neg_zyx]).astype(np.float32)
    vals = np.ones(len(idx_zyx), dtype=np.float32)
    coords_ang = (idx_zyx[:, [2, 1, 0]] * 0.2).astype(np.float32)
    return PointCloudSample(
        sample_id="SYN_A_1_ATP",
        dataset="UP",
        true_class=true_class,
        true_class_idx=true_idx,
        indices_zyx=idx_zyx,
        values=vals,
        coords_angstrom=coords_ang,
        shape_zyx=(100, 100, 100),
    )


class TestXaiCoreAndMethods(unittest.TestCase):
    def test_logit_margin_and_adaptive_keep(self) -> None:
        logits = np.array([[4.0, 1.0, -2.0], [1.0, 3.5, 2.0]], dtype=np.float32)
        m0 = logit_margin(logits, 0)
        np.testing.assert_allclose(m0, [3.0, -2.5], atol=1e-5)

        cfg = XaiConfig()
        p_large = adaptive_keep_prob(2000, cfg)
        p_small = adaptive_keep_prob(100, cfg)
        self.assertAlmostEqual(p_large, cfg.base_keep_prob)
        self.assertGreater(p_small, p_large)
        self.assertLessEqual(p_small, cfg.small_cloud_max_keep_prob)
        self.assertEqual(min_keep_points(25), 16)
        self.assertEqual(min_keep_points(10), 10)

    def test_superpoints_deterministic_and_adaptive(self) -> None:
        sample = _make_synthetic_sample(60, 60, 60)
        sp1, k1 = segment_superpoints(sample.coords_angstrom, k_min=6, k_max=16, target_pts_per_sp=30)
        sp2, k2 = segment_superpoints(sample.coords_angstrom, k_min=6, k_max=16, target_pts_per_sp=30)
        self.assertEqual(k1, k2)
        self.assertEqual(k1, 6)
        np.testing.assert_array_equal(sp1, sp2)
        self.assertEqual(set(np.unique(sp1)), set(range(k1)))

    def test_all_four_methods_recover_signed_attributions_and_faithfulness(self) -> None:
        sample = _make_synthetic_sample(80, 80, 80, true_class="ATP", true_idx=0)
        adapter = _SyntheticSignedAdapter()
        classes = ("ATP", "ADP", "GTP")
        cfg = XaiConfig.from_preset("fast", sp_k_min=9, sp_k_max=12, sp_target_pts=25, seed=7)

        baseline, target_results = explain_sample(sample, adapter, classes, cfg)
        self.assertEqual(baseline.pred_class, "ATP")
        self.assertFalse(baseline.is_misclassified)
        self.assertEqual(len(target_results), 1)
        t_kind, attrs_map, faith_map = target_results[0]
        self.assertEqual(t_kind, "pred")

        for method in METHODS:
            scores = attrs_map[method].scores
            self.assertEqual(scores.shape, (sample.n_points,))
            pos_mean = float(scores[:80].mean())
            mid_mean = float(scores[80:160].mean())
            neg_mean = float(scores[160:].mean())
            self.assertGreater(pos_mean, 0.0, f"{method}: expected positive mean on supporting cluster")
            self.assertLess(neg_mean, 0.0, f"{method}: expected negative mean on opposing cluster")
            self.assertGreater(pos_mean, mid_mean, f"{method}: pos > mid failed")
            self.assertGreater(mid_mean, neg_mean, f"{method}: mid > neg failed")

            faith = faith_map[method]
            self.assertGreater(faith.ins_del_gap, 0.0, f"{method}: expected positive Ins-Del gap")
            self.assertFalse(faith.is_flat_attribution)
            self.assertFalse(faith.is_default_prediction)
            self.assertTrue(faith.is_small_cloud)  # 240 < 500

        # KernelSHAP efficiency check: sum(phi_k) == m_full - m_empty
        shap_extra = attrs_map["kernelshap"].extra
        self.assertAlmostEqual(
            shap_extra["efficiency_sum"], shap_extra["efficiency_target"], places=3
        )

    def test_misclassified_sample_explains_both_pred_and_true(self) -> None:
        # True class is ADP (idx 1), while synthetic model predicts ATP (idx 0)
        sample = _make_synthetic_sample(60, 60, 60, true_class="ADP", true_idx=1)
        adapter = _SyntheticSignedAdapter()
        classes = ("ATP", "ADP", "GTP")
        cfg = XaiConfig.from_preset("fast", sp_k_min=6, sp_k_max=9, sp_target_pts=30)

        baseline, target_results = explain_sample(sample, adapter, classes, cfg)
        self.assertTrue(baseline.is_misclassified)
        self.assertEqual([t[0] for t in target_results], ["pred", "true"])

        # For true class ADP (idx 1), margin = z_1 - z_0 = -z_0, so signs should flip!
        pred_scores = target_results[0][1]["rise"].scores
        true_scores = target_results[1][1]["rise"].scores
        self.assertGreater(float(pred_scores[:60].mean()), 0.0)
        self.assertLess(float(true_scores[:60].mean()), 0.0)

    def test_flatness_and_default_prediction_flags(self) -> None:
        sample = _make_synthetic_sample(20, 20, 20)
        adapter = _ConstantDummyAdapter()
        classes = ("ATP", "ADP", "GTP")
        cfg = XaiConfig.from_preset("fast", sp_k_min=6, sp_k_max=6, sp_target_pts=10)

        _, target_results = explain_sample(sample, adapter, classes, cfg)
        _, _, faith_map = target_results[0]
        for method in METHODS:
            self.assertTrue(faith_map[method].is_flat_attribution)
            self.assertTrue(faith_map[method].is_default_prediction)

    def test_csr_memmap_storage_roundtrip_and_resume(self) -> None:
        sample1 = _make_synthetic_sample(40, 40, 40, true_class="ADP", true_idx=1, seed=1)
        sample2 = PointCloudSample(
            sample_id="SYN_B_2_ATP",
            dataset="UP",
            true_class="ATP",
            true_class_idx=0,
            indices_zyx=sample1.indices_zyx[:90],
            values=sample1.values[:90],
            coords_angstrom=sample1.coords_angstrom[:90],
            shape_zyx=sample1.shape_zyx,
        )
        adapter = _SyntheticSignedAdapter()
        classes = ("ATP", "ADP", "GTP")
        cfg = XaiConfig.from_preset("fast", sp_k_min=6, sp_k_max=8, sp_target_pts=20)

        b1, r1 = explain_sample(sample1, adapter, classes, cfg)
        b2, r2 = explain_sample(sample2, adapter, classes, cfg)

        with tempfile.TemporaryDirectory() as td:
            sdir = store_dir_for(Path(td), "synthetic", "UP")
            w1 = XaiStoreWriter(sdir, "synthetic", "UP", "val_acc", Path("c.ckpt"), classes, cfg.to_dict(), resume=False)
            w1.append_sample(sample1.sample_id, sample1.n_points, b1, r1)
            w1.close()

            # Resume and append second sample
            w2 = XaiStoreWriter(sdir, "synthetic", "UP", "val_acc", Path("c.ckpt"), classes, cfg.to_dict(), resume=True)
            self.assertTrue(w2.is_sample_done(sample1.sample_id))
            self.assertFalse(w2.is_sample_done(sample2.sample_id))
            w2.append_sample(sample2.sample_id, sample2.n_points, b2, r2)
            w2.close()

            reader = XaiStoreReader(sdir)
            self.assertEqual(reader.sample_ids, [sample1.sample_id, sample2.sample_id])
            self.assertEqual(reader.available_targets(sample1.sample_id), ["pred", "true"])
            self.assertEqual(reader.available_targets(sample2.sample_id), ["pred"])

            sc1 = reader.get_scores(sample1.sample_id, "rise", "pred")
            assert sc1 is not None
            np.testing.assert_allclose(sc1, r1[0][1]["rise"].scores, rtol=1e-2, atol=2e-2)

            sc2 = reader.get_scores(sample2.sample_id, "kernelshap", "pred")
            assert sc2 is not None
            self.assertEqual(len(sc2), sample2.n_points)

            del_c, ins_c = reader.get_curves(sample1.sample_id, "occlusion", "true") or (None, None)
            assert del_c is not None and ins_c is not None
            self.assertEqual(len(del_c), cfg.curve_steps)

    def test_checkpoint_discovery_on_workspace(self) -> None:
        root = Path(__file__).resolve().parents[2]
        local_dir = root / "final_models_original_pipeline"
        minkloc_root = root / "minkloc"
        if not local_dir.is_dir():
            self.skipTest("final_models_original_pipeline not present")
        found, missing = discover_checkpoints(
            models=("minkloc", "spectral", "radialCNN"),
            datasets=("TU", "TP", "UP"),
            objective="val_acc",
            local_checkpoints_dir=local_dir,
            minkloc_root=minkloc_root,
        )
        found_pairs = {(s.model, s.dataset) for s in found}
        for ds in ("TU", "TP", "UP"):
            self.assertIn(("minkloc", ds), found_pairs)
            self.assertIn(("spectral", ds), found_pairs)


if __name__ == "__main__":
    unittest.main()
