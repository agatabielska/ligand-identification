"""Automated unit and integration tests for src/visualizations/."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from src.visualizations.chemistry import (
    add_missing_hydrogens,
    align_ligand_to_density,
    apply_rigid_transform_to_cloud,
    fetch_ccd_ideal_structure,
    fetch_ligand_structure,
    get_element_info,
    orient_structure_to_cloud,
    parse_ligand_from_cif,
    parse_mmcif_categories,
    resolve_mismatched_cloud_alignment,
    structure_to_viewer_payload,
)
from src.visualizations.data_index import (
    CLOUD_SPECS,
    VOXEL_SIZE_ANGSTROM,
    build_or_load_catalog,
    load_cloud,
    load_dense_zyx,
    parse_sample_id,
)
from src.visualizations.desktop_export import build_desktop_bundle_zip, encode_mrc2014_bytes
from src.visualizations.predictions_index import load_predictions_catalog
from src.visualizations.viewer_builder import build_viewer_html
from src.visualizations.xai_index import load_xai_catalog, to_signed_cloud


SAMPLE_MULTI_CIF = """data_test
_chem_comp.id TST
_chem_comp.name 'TEST LIGAND'
_chem_comp.formula 'C2 O1'
_chem_comp.formula_weight 40.02
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
HETATM 1 C "C1'" . TST 10.0 20.0 30.0
HETATM 2 C C2 . TST 11.4 20.0 30.0
HETATM 3 O O1 . TST 12.6 20.0 30.0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
TST "C1'" C2 SING N
TST C2 O1 DOUB N
"""

SAMPLE_SINGLE_ION_CIF = """data_ion
_chem_comp.id MG
_chem_comp.name 'MAGNESIUM ION'
_chem_comp.formula 'Mg 2'
_chem_comp.formula_weight 24.305
_atom_site.group_PDB HETATM
_atom_site.id 1
_atom_site.type_symbol MG
_atom_site.label_atom_id MG
_atom_site.label_alt_id .
_atom_site.label_comp_id MG
_atom_site.Cartn_x 100.0
_atom_site.Cartn_y 110.0
_atom_site.Cartn_z 120.0
"""


class TestChemistryParsing(unittest.TestCase):
    def test_parse_loop_and_quoted_atom_ids(self) -> None:
        cats = parse_mmcif_categories(SAMPLE_MULTI_CIF)
        self.assertEqual(len(cats["_atom_site"]), 3)
        self.assertEqual(cats["_atom_site"][0]["label_atom_id"], "C1'")
        s = parse_ligand_from_cif(SAMPLE_MULTI_CIF, "1TST_A_1_TST", "1TST", "A", "1", "TST", "unit")
        self.assertEqual(len(s.atoms), 3)
        self.assertEqual(len(s.bonds), 2)
        self.assertEqual(s.bonds_source, "chem_comp_bond")
        self.assertEqual(s.bonds[0].order, 1)
        self.assertEqual(s.bonds[1].order, 2)
        self.assertEqual(s.metadata.name, "TEST LIGAND")
        self.assertAlmostEqual(s.metadata.formula_weight or 0.0, 40.02, places=2)
        self.assertEqual(get_element_info("O"), ("Oxygen", 8, 15.999))
        self.assertEqual(get_element_info("mg"), ("Magnesium", 12, 24.305))

    def test_parse_single_atom_key_value_cif(self) -> None:
        s = parse_ligand_from_cif(SAMPLE_SINGLE_ION_CIF, "3JBT_A_1302_MG", "3JBT", "A", "1302", "MG", "unit")
        self.assertEqual(len(s.atoms), 1)
        self.assertEqual(s.atoms[0].element, "MG")
        self.assertEqual(len(s.bonds), 0)
        self.assertEqual(s.bonds_source, "none")

    def test_synthetic_alignment_recovers_shift(self) -> None:
        s = parse_ligand_from_cif(SAMPLE_MULTI_CIF, "SYN_A_1_TST", "SYN", "A", "1", "TST", "unit")
        # Create synthetic 3D density centered +2 voxels along X, -1 along Y, +1 along Z
        shape_zyx = (31, 31, 41)
        dense = np.zeros(shape_zyx, dtype=np.float32)
        mid_xyz = (np.array([41, 31, 31]) - 1) * 0.5 * VOXEL_SIZE_ANGSTROM
        atom_xyz = np.array([[a.x, a.y, a.z] for a in s.atoms])
        atom_mid = 0.5 * (atom_xyz.min(0) + atom_xyz.max(0))
        shifted_xyz = atom_xyz - atom_mid + mid_xyz + np.array([2, -1, 1]) * VOXEL_SIZE_ANGSTROM
        for pt in shifted_xyz:
            ix, iy, iz = np.rint(pt / VOXEL_SIZE_ANGSTROM).astype(int)
            dense[iz - 1 : iz + 2, iy - 1 : iy + 2, ix - 1 : ix + 2] = 1.0
        al = align_ligand_to_density(s, dense, use_cache=False)
        self.assertEqual(al.xcorr_shift_voxels_zyx, (1, -1, 2))
        self.assertAlmostEqual(al.heavy_in_density_frac, 1.0)
        payload = structure_to_viewer_payload(al)
        self.assertEqual(payload["atoms"][0]["name"], "Carbon")
        self.assertAlmostEqual(payload["atoms"][0]["weight"], 12.011, places=3)
        self.assertEqual(payload["atoms"][2]["name"], "Oxygen")
        self.assertEqual(payload["atoms"][2]["z_num"], 8)


class TestDataAndPredictions(unittest.TestCase):
    def test_parse_sample_id(self) -> None:
        self.assertEqual(parse_sample_id("7R46_j_101_LMT"), ("7R46", "j", "101", "LMT"))

    def test_load_dense_and_sparse_npz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_dense = Path(td) / "dense.npz"
            arr = np.zeros((10, 12, 14), dtype=np.float32)
            arr[2, 3, 4] = 0.5
            arr[5, 6, 7] = 1.0
            np.savez(p_dense, arr_0=arr)
            c_dense = load_cloud(p_dense, "no_threshold")
            self.assertEqual(c_dense.shape_zyx, (10, 12, 14))
            self.assertEqual(c_dense.shape_xyz, (14, 12, 10))
            self.assertEqual(c_dense.total_nonzero, 2)
            # (z=2, y=3, x=4) -> physical (x=0.8, y=0.6, z=0.4)
            np.testing.assert_allclose(c_dense.coords_xyz[0], [0.8, 0.6, 0.4], atol=1e-5)

            p_sparse = Path(td) / "sparse.npz"
            np.savez(
                p_sparse,
                indices=np.array([[2, 3, 4], [5, 6, 7]], dtype=np.int64),
                values=np.array([0.5, 1.0], dtype=np.float32),
                shape=np.array([10, 12, 14], dtype=np.int64),
            )
            c_sparse = load_cloud(p_sparse, "thresholded_uniform")
            np.testing.assert_allclose(c_sparse.coords_xyz, c_dense.coords_xyz, atol=1e-5)

    def test_mrc2014_encoding(self) -> None:
        arr = np.zeros((6, 8, 10), dtype=np.float32)
        arr[1, 2, 3] = 2.5
        raw = encode_mrc2014_bytes(arr, voxel_size=0.2)
        self.assertEqual(len(raw), 1024 + arr.size * 4)
        self.assertEqual(raw[208:212], b"MAP ")
        nx, ny, nz, mode = struct.unpack_from("<4i", raw, 0)
        self.assertEqual((nx, ny, nz, mode), (10, 8, 6, 2))

    def test_real_catalog_predictions_viewer_and_export(self) -> None:
        cat = build_or_load_catalog()
        if len(cat) == 0:
            self.skipTest("Dataset directories not present in this environment")
        self.assertGreater(len(cat), 1000)

        preds = load_predictions_catalog()
        self.assertEqual(len(preds.runs), 12)
        self.assertEqual(preds.available_objectives, ["min_val_loss"])
        self.assertEqual(len(preds.sample_ids), 13172)

        dis = preds.filter_samples(objective="min_val_loss", preset="dataset_disagreement")
        self.assertGreater(len(dis), 100)
        custom = preds.filter_samples(
            objective="min_val_loss",
            preset="a_correct_b_wrong",
            run_a_id="MinkLoc | UP | min_val_loss",
            run_b_id="MinkLoc | TU | min_val_loss",
        )
        self.assertGreater(len(custom), 100)

        sid = "7R46_j_101_LMT"
        entry = cat.get(sid)
        self.assertIsNotNone(entry)
        assert entry is not None

        clouds = {}
        cloud_paths = {}
        for spec in CLOUD_SPECS:
            p = cat.resolve_path(sid, spec.key)
            self.assertIsNotNone(p)
            assert p is not None
            cloud_paths[spec.key] = p
            clouds[spec.key] = load_cloud(p, spec.key, max_points=5000 if spec.is_raw else 0)

        struct_obj = fetch_ligand_structure(sid, entry["pdb_id"], entry["chain"], entry["resseq"], entry["comp_id"])
        dense = load_dense_zyx(cloud_paths["no_threshold"])
        aligned = align_ligand_to_density(struct_obj, dense)
        self.assertGreaterEqual(aligned.heavy_in_density_frac, 0.90)

        html = build_viewer_html(
            aligned,
            [clouds[s.key] for s in CLOUD_SPECS],
            clouds["no_threshold"].shape_xyz,
            options={"cloud_mode": "points", "chem_rep": "ball_and_stick", "theme": "light", "layout": "grid", "show_molecule": True},
        )
        self.assertNotIn("__PAYLOAD__", html)
        self.assertNotIn("__THREE_B64__", html)
        self.assertIn(sid, html)

        zip_bytes = build_desktop_bundle_zip(sid, aligned, cloud_paths, clouds)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = set(zf.namelist())
            self.assertIn(f"{sid}_ligand.cif", names)
            self.assertIn("open_in_pymol.pml", names)
            self.assertIn("open_in_chimerax.cxc", names)
            self.assertIn(f"{sid}_no_threshold.mrc", names)
            self.assertEqual(zf.read(f"{sid}_no_threshold.mrc")[208:212], b"MAP ")

    def test_7x3u_z_case_swap_co_orientation(self) -> None:
        from scipy.spatial import cKDTree

        cat = build_or_load_catalog()
        sid = "7X3U_z_601_ADP"
        entry = cat.get(sid)
        if entry is None:
            self.skipTest(f"{sid} not present in this environment")
        nt_path = cat.resolve_path(sid, "no_threshold")
        th_path = cat.resolve_path(sid, "thresholded")
        assert nt_path is not None and th_path is not None

        nt_dense = load_dense_zyx(nt_path)
        th_dense = load_dense_zyx(th_path)
        self.assertNotEqual(nt_dense.shape, th_dense.shape)

        s_ref = fetch_ligand_structure(sid, entry["pdb_id"], entry["chain"], entry["resseq"], entry["comp_id"])
        al_ref = align_ligand_to_density(s_ref, nt_dense)
        _, co = resolve_mismatched_cloud_alignment(al_ref, th_dense)

        self.assertTrue(co.is_chain_swap)
        self.assertEqual(co.detected_chain, "Z")
        self.assertAlmostEqual(float(np.linalg.det(co.rotation)), 1.0, places=5)
        self.assertLess(co.rmsd, 1.0)

        th_cloud = load_cloud(th_path, "thresholded")
        th_aligned = apply_rigid_transform_to_cloud(th_cloud, co)
        heavy_pts = np.array(
            [c for a, c in zip(s_ref.atoms, al_ref.coords_xyz) if a.element != "H"],
            dtype=np.float64,
        )
        dists, _ = cKDTree(th_aligned.coords_xyz).query(heavy_pts)
        self.assertGreaterEqual(float((dists <= 1.0).mean()), 0.90)

    def test_6rkd_renumbered_residue_alignment(self) -> None:
        cat = build_or_load_catalog()
        sid = "6RKD_L_905_ATP"
        entry = cat.get(sid)
        if entry is None:
            self.skipTest(f"{sid} not present in this environment")
        nt_path = cat.resolve_path(sid, "no_threshold")
        assert nt_path is not None
        s = fetch_ligand_structure(sid, entry["pdb_id"], entry["chain"], entry["resseq"], entry["comp_id"])
        self.assertNotEqual(s.source, "rcsb_ccd_ideal")
        al = align_ligand_to_density(s, load_dense_zyx(nt_path), use_cache=False)
        self.assertGreaterEqual(al.heavy_in_density_frac, 0.90)

        # Verify automatic hydrogen placement adds valid C-H / N-H / O-H bonds (~0.9-1.15 Å)
        n_h_before = sum(1 for a in al.structure.atoms if a.element == "H")
        al_h = add_missing_hydrogens(al)
        n_h_after = sum(1 for a in al_h.structure.atoms if a.element == "H")
        self.assertGreater(n_h_after, n_h_before)
        h_bond_lens = [
            float(np.linalg.norm(al_h.coords_xyz[b.atom1_idx] - al_h.coords_xyz[b.atom2_idx]))
            for b in al_h.structure.bonds
            if al_h.structure.atoms[b.atom1_idx].element == "H"
            or al_h.structure.atoms[b.atom2_idx].element == "H"
        ]
        self.assertGreater(len(h_bond_lens), 0)
        self.assertTrue(all(0.85 <= d <= 1.25 for d in h_bond_lens), f"Unexpected H bond lengths: {h_bond_lens}")

    def test_ccd_pca_fitting_and_class_summary(self) -> None:
        preds = load_predictions_catalog()
        summary = preds.get_class_summary("ATP", objective="min_val_loss")
        self.assertGreater(len(summary["sample_ids"]), 10)
        self.assertFalse(summary["per_run_df"].empty)
        self.assertFalse(summary["top_confusions_df"].empty)
        self.assertGreater(len(summary["errors_by_predicted"]), 0)

        up_only = preds.get_class_summary("ATP", objective="min_val_loss", datasets=["UP"])
        self.assertTrue(set(up_only["per_run_df"]["Dataset"].unique()) <= {"UP"})
        for err_list in up_only["errors_by_predicted"].values():
            self.assertTrue(all(e["dataset"] == "UP" for e in err_list))

        ccd_atp = fetch_ccd_ideal_structure("ATP")
        ccd_adp = fetch_ccd_ideal_structure("ADP")
        raw_pts = np.array([[a.x, a.y, a.z] for a in ccd_atp.atoms if a.element != "H"], dtype=np.float32)
        al_adp = orient_structure_to_cloud(ccd_adp, raw_pts, np.ones(len(raw_pts), dtype=np.float32), auto_rotate=True)
        # Exact 1:1 Ångström scale preserved (no rescaling of inter-atomic distances)
        orig_adp = np.array([[a.x, a.y, a.z] for a in ccd_adp.atoms], dtype=np.float64)
        d_orig = float(np.linalg.norm(orig_adp[0] - orig_adp[-1]))
        d_new = float(np.linalg.norm(al_adp.coords_xyz[0].astype(np.float64) - al_adp.coords_xyz[-1].astype(np.float64)))
        self.assertAlmostEqual(d_orig, d_new, places=3)

        html = build_viewer_html(
            aligned=al_adp,
            clouds=[None, None],
            shape_xyz=(40, 40, 40),
            options={"cloud_mode": "points", "chem_rep": "ball_and_stick", "theme": "light", "layout": "strip", "show_molecule": True},
            panel_molecules=[al_adp, al_adp],
            panel_titles=["True: ATP", "Predicted: ADP"],
            panel_subtitles=["sub1", "sub2"],
        )
        self.assertIn("Predicted: ADP", html)
        self.assertNotIn("__PAYLOAD__", html)

    def test_signed_xai_cloud_and_diverging_viewer_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_sparse = Path(td) / "sparse.npz"
            np.savez(
                p_sparse,
                indices=np.array([[2, 3, 4], [5, 6, 7], [8, 9, 10]], dtype=np.int64),
                values=np.array([0.5, 1.0, 0.8], dtype=np.float32),
                shape=np.array([15, 15, 15], dtype=np.int64),
            )
            c = load_cloud(p_sparse, "unthresholded_probabilistic")
            scores = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
            signed_c, scale = to_signed_cloud(c, scores, clip_pct=100.0)
            self.assertAlmostEqual(scale, 2.0, places=4)
            np.testing.assert_allclose(signed_c.values_norm, [0.0, 0.5, 1.0], atol=1e-5)

            html = build_viewer_html(
                aligned=None,
                clouds=[signed_c],
                shape_xyz=signed_c.shape_xyz,
                options={"cloud_mode": "points", "theme": "light", "layout": "strip", "show_molecule": False},
                panel_color_modes=["diverging"],
                panel_colormaps=["bwr"],
                panel_signed_scales=[scale],
            )
            self.assertIn('"color_mode": "diverging"', html)
            self.assertIn('"colormap": "bwr"', html)
            self.assertIn("Signed XAI Attribution", html)

            # Empty directory loads cleanly with has_data=False
            empty_xai = load_xai_catalog(Path(td) / "no_maps")
            self.assertFalse(empty_xai.has_data)


class TestStreamlitAppEndToEnd(unittest.TestCase):
    def test_ligand_cloud_viewer_apptest(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("src/visualizations/ligand_cloud_viewer.py", default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Exceptions: {at.exception}")
        # Normal mode shows 3 dataframes (cloud summary, color-coded Model x Dataset matrix, full details)
        n_df_normal = len(at.dataframe)
        self.assertGreaterEqual(n_df_normal, 3)

        # Changing sidebar controls below Rand and clicking '🎲 Rand' must preserve ALL settings
        h_cb = next(cb for cb in at.checkbox if cb.label == "Hydrogens")
        h_cb.set_value(True).run()
        ab_slider = next(sl for sl in at.slider if "Alpha boost" in sl.label)
        ab_slider.set_value(0.25).run()
        prev_sid = at.session_state["selected_sample_id"]
        rand_btn = next(b for b in at.button if "Rand" in b.label)
        rand_btn.click().run()
        self.assertEqual(len(at.exception), 0, f"Rand click exceptions: {at.exception}")
        self.assertNotEqual(at.session_state["selected_sample_id"], prev_sid)
        self.assertTrue(next(cb for cb in at.checkbox if cb.label == "Hydrogens").value)
        self.assertAlmostEqual(next(sl for sl in at.slider if "Alpha boost" in sl.label).value, 0.25, places=2)

        # Clicking the 'Compare true ... vs all distinct wrong predictions' button opens the popout cleanly
        cmp_btns = [b for b in at.button if "Compare true" in b.label]
        if cmp_btns:
            cmp_btns[0].click().run()
            self.assertEqual(len(at.exception), 0, f"Popout exceptions: {at.exception}")
        # Presentation mode cleanly hides prediction dataframes
        at.toggle[0].set_value(True).run()
        self.assertEqual(len(at.exception), 0)
        self.assertLess(len(at.dataframe), n_df_normal)

        # Turn presentation mode off, check 'Only ligands with XAI maps', and verify XAI auto-enables & all comparison modes work
        at.toggle[0].set_value(False).run()
        xai_cbs = [cb for cb in at.checkbox if "Only ligands with XAI maps" in cb.label]
        if xai_cbs:
            xai_cbs[0].set_value(True).run()
            self.assertEqual(len(at.exception), 0, f"Only XAI filter exceptions: {at.exception}")
            self.assertTrue(at.session_state["lcv_xai_on"])
            for mode_opt in (
                "Custom Grid (Models × Datasets × Methods)",
                "Compare Models",
                "Compare Datasets (TU / TP / UP)",
                "Predicted vs. True (Misclassified)",
                "5-Cloud Overlay (Density + XAI on TU/TP/UP)",
                "Compare All 4 XAI Methods",
            ):
                sb = next(s for s in at.selectbox if s.label == "XAI comparison mode")
                sb.set_value(mode_opt).run()
                self.assertEqual(
                    len(at.exception), 0, f"Main-page XAI mode {mode_opt} exceptions: {at.exception}"
                )

    def test_class_explorer_apptest(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("src/visualizations/class_explorer.py", default_timeout=45)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Class Explorer exceptions: {at.exception}")
        # Only Section 2 has inline gallery dataset buttons (removed from Section 1 & replaced by checkboxes in Section 3)
        mol_btns = [b for b in at.button if b.label == "Molecule Only"]
        self.assertEqual(len(mol_btns), 1)
        mol_btns[0].click().run()
        self.assertEqual(len(at.exception), 0, f"Molecule Only button exception: {at.exception}")
        self.assertEqual(at.session_state["ce_cloud_key"], "none")
        up_btns = [b for b in at.button if b.label == "UP"]
        up_btns[0].click().run()
        self.assertEqual(len(at.exception), 0, f"UP button exception: {at.exception}")
        self.assertEqual(at.session_state["ce_cloud_key"], "unthresholded_probabilistic")

        # Section 3 dataset checkboxes filter the performance & confusion tables, and 'All' restores them
        tu_cb = next(cb for cb in at.checkbox if cb.label == "TU")
        tu_cb.set_value(False).run()
        self.assertEqual(len(at.exception), 0)
        self.assertFalse(at.session_state["ce_ds_TU"])
        all_btn = next(b for b in at.button if b.label == "All")
        all_btn.click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(at.session_state["ce_ds_TU"])

        # Performance & Confusions are both rendered as clean st.dataframe tables (with Compare & Show class links)
        self.assertGreaterEqual(len(at.dataframe), 2)
        conf_table_df = at.dataframe[-1].value
        self.assertIn("Compare", conf_table_df.columns)
        self.assertIn("Show class", conf_table_df.columns)
        self.assertGreater(len(conf_table_df), 0)

    def test_xai_explorer_apptest(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("src/visualizations/xai_explorer.py", default_timeout=45)
        at.run()
        self.assertEqual(len(at.exception), 0, f"XAI Explorer exceptions: {at.exception}")

        # Exercise all 4 comparison layouts when precomputed xai_maps exist
        xai = load_xai_catalog()
        if xai.has_data:
            for opt in (
                "Custom Grid (Models × Datasets × Methods)",
                "Compare Models",
                "Compare Datasets (TU / TP / UP)",
                "Predicted vs. True (Misclassified)",
                "Compare 4 Methods",
            ):
                mode_radio = next(r for r in at.radio if r.label == "Comparison layout")
                mode_radio.set_value(opt).run()
                self.assertEqual(
                    len(at.exception), 0, f"XAI Explorer exceptions in mode {opt}: {at.exception}"
                )
            self.assertGreaterEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
