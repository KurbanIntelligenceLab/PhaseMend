import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "runners"))
import audit_spice_dipeptide_curation as audit


def make_synthetic_cache():
    entries = []
    rid_v12 = []
    rid_v13 = []
    records = {}
    molecules = {}
    next_rid = 100
    next_mid = 1000
    fam_specs = [
        ("ala-ala", [6, 1, 7, 8], 0, 1, 6, False),
        ("cys-gly", [6, 1, 7, 8, 16], 0, 1, 6, True),
        ("phe-trp", [6, 1, 7, 8], 0, 1, 6, True),
        ("asp-ala", [6, 1, 7, 8], -1, 1, 6, True),
        ("lys-gly", [6, 1, 7, 8], 1, 1, 6, False),
        ("met-val", [6, 1, 7, 8, 16], 0, 1, 6, False),
        ("ser-thr", [6, 1, 7, 8], 0, 1, 6, False),
        ("tyr-pro", [6, 1, 7, 8], 0, 1, 6, True),
        ("gln-asn", [6, 1, 7, 8], 0, 1, 6, False),
        ("leu-ile", [6, 1, 7, 8], 0, 1, 6, True),
    ]
    for fam, z_list, charge, mult, n_conf, affected in fam_specs:
        for k in range(n_conf):
            entry = f"{fam}-{k}"
            entries.append(entry)
            mid = next_mid
            next_mid += 1
            coords = np.zeros((len(z_list), 3), dtype=np.float64)
            coords[:, 0] = np.arange(len(z_list), dtype=np.float64) * 1.2 + 0.02 * k
            molecules[mid] = dict(
                z=np.asarray(z_list, dtype=np.int16),
                r=coords,
                charge=charge,
                mult=mult,
                smiles=f"SMILES_{fam}",
            )
            e_clean = -100.0 - 0.5 * len(z_list) + 0.01 * k + 0.2 * charge
            r12 = next_rid
            next_rid += 1
            if affected and k == n_conf - 1:
                r13 = next_rid
                next_rid += 1
                corrupt_shift = -0.5 if fam in {"phe-trp", "tyr-pro", "cys-gly"} else -0.01
                records[r12] = dict(
                    status="invalid",
                    molecule_id=mid,
                    energy_ha=e_clean + corrupt_shift,
                    has_grad=True,
                    grad_len=3 * len(z_list),
                    max_abs_grad=0.2 if fam == "phe-trp" else 1.5,
                    max_norm_grad=0.3 if fam == "phe-trp" else 1.7,
                    ch_len=1,
                    ch_sorted=True,
                    ch_status_last="complete",
                    ch_has_complete=True,
                    psi4_last="1.4a3.dev63" if fam == "phe-trp" else "1.5",
                    psi4_latest_complete="1.4a3.dev63" if fam == "phe-trp" else "1.5",
                    wall_time_last=10.0,
                    modified_on_last="2022-02-20T00:00:00Z",
                    creator_last="Psi4",
                )
                records[r13] = dict(
                    status="complete",
                    molecule_id=mid,
                    energy_ha=e_clean,
                    has_grad=True,
                    grad_len=3 * len(z_list),
                    max_abs_grad=0.05,
                    max_norm_grad=0.07,
                    ch_len=1,
                    ch_sorted=True,
                    ch_status_last="complete",
                    ch_has_complete=True,
                    psi4_last="1.8.2",
                    psi4_latest_complete="1.8.2",
                    wall_time_last=5.0,
                    modified_on_last="2024-01-31T00:00:00Z",
                    creator_last="Psi4",
                )
                rid_v12.append(r12)
                rid_v13.append(r13)
            else:
                records[r12] = dict(
                    status="complete",
                    molecule_id=mid,
                    energy_ha=e_clean,
                    has_grad=True,
                    grad_len=3 * len(z_list),
                    max_abs_grad=0.05,
                    max_norm_grad=0.08,
                    ch_len=1,
                    ch_sorted=True,
                    ch_status_last="complete",
                    ch_has_complete=True,
                    psi4_last="1.5",
                    psi4_latest_complete="1.5",
                    wall_time_last=5.0,
                    modified_on_last="2022-02-20T00:00:00Z",
                    creator_last="Psi4",
                )
                rid_v12.append(r12)
                rid_v13.append(r12)

    order = np.argsort(entries)
    entries_sorted = [entries[i] for i in order]
    rid_v12_arr = np.asarray([rid_v12[i] for i in order], dtype=np.int64)
    rid_v13_arr = np.asarray([rid_v13[i] for i in order], dtype=np.int64)
    data = dict(
        entry_names=audit.str_array(entries_sorted),
        in_v12_entries=np.ones(len(entries_sorted), dtype=bool),
        in_v13_entries=np.ones(len(entries_sorted), dtype=bool),
        entry_rid_v12=rid_v12_arr,
        entry_rid_v13=rid_v13_arr,
        entry_rid_v12_spec4=np.full(len(entries_sorted), -1, dtype=np.int64),
    )
    data.update(audit.pack_record_table(sorted(records.keys()), records))
    data.update(audit.pack_molecule_table(sorted(molecules.keys()), molecules))
    meta = dict(source="synthetic", unique_records=len(records), unique_molecules=len(molecules))
    return meta, data


class SpiceDipeptideCurationTests(unittest.TestCase):
    def test_entry_to_family_strips_index_and_slash(self):
        self.assertEqual(audit.entry_to_family("phe-trp-23"), "phe-trp")
        self.assertEqual(audit.entry_to_family("ala-ala-0"), "ala-ala")
        self.assertEqual(audit.entry_to_family("a/b-c-12"), "ab-c")

    def test_gradient_metrics_abs_vs_norm_and_nonfinite(self):
        ok, length, max_abs, max_norm = audit.gradient_metrics([0.6, 0.8, 0.0, -0.1, 0.0, 0.0])
        self.assertTrue(ok)
        self.assertEqual(length, 6)
        self.assertAlmostEqual(max_abs, 0.8, places=12)
        self.assertAlmostEqual(max_norm, 1.0, places=12)
        ok_bad, _, abs_bad, norm_bad = audit.gradient_metrics([0.1, float("nan"), 0.0])
        self.assertFalse(ok_bad)
        self.assertTrue(math.isnan(abs_bad) and math.isnan(norm_bad))

    def test_parse_compute_history_prefers_latest_complete(self):
        history = [
            dict(status="complete", modified_on="2022-03-01T00:00:00Z", provenance=dict(version="1.4a3.dev63", wall_time=12.0)),
            dict(status="error", modified_on="2022-02-01T00:00:00Z", provenance=dict(version="1.5", wall_time=1.0)),
        ]
        parsed = audit.parse_compute_history(history)
        self.assertFalse(parsed["ch_sorted"])
        self.assertEqual(parsed["psi4_last"], "1.5")
        self.assertEqual(parsed["psi4_latest_complete"], "1.4a3.dev63")
        self.assertTrue(parsed["ch_has_complete"])

    def test_pr91_rule_classification(self):
        grads = np.asarray([0.2, 1.2, 0.5, 1.5, np.nan])
        vers = np.asarray(["1.5", "1.5", "1.4a3.dev63", "1.4a3.dev63", "1.5"])
        flagged, gflag, vflag = audit.classify_pr91_rule(grads, vers)
        self.assertEqual(flagged.tolist(), [False, True, True, True, False])
        self.assertEqual(gflag.tolist(), [False, True, False, True, False])
        self.assertEqual(vflag.tolist(), [False, False, True, True, False])

    def test_energy_conversion_and_false_minimum_detection(self):
        meta, data = make_synthetic_cache()
        summary = audit.analyze(meta, data, seed=0)
        self.assertTrue(summary["matching"]["geometry"]["exact_zero_rmsd_all_matched"])
        self.assertEqual(summary["matching"]["record_id_changed"], 5)
        phe = summary["phe_trp_verification"]
        self.assertTrue(phe["found"])
        rec = phe["records"][0]
        self.assertEqual(rec["entry"], "phe-trp-5")
        self.assertAlmostEqual(rec["delta_ha"], -0.5, places=12)
        self.assertAlmostEqual(rec["delta_ev"], -0.5 * audit.HARTREE_TO_EV, places=10)
        self.assertAlmostEqual(rec["delta_mev_atom"], -0.5 * audit.HARTREE_TO_EV * 1000.0 / 4.0, places=8)
        self.assertEqual(phe["min_v12_all50"], "phe-trp-5")
        self.assertEqual(phe["min_v13_valid"], "phe-trp-0")
        fm = summary["false_minimum_audit"]
        self.assertEqual(fm["families_with_dE_gt_10_mev_atom"], 5)
        self.assertEqual(fm["argmin_changed"], 3)
        self.assertEqual(fm["argmin_changed_apparent_gt_100_mev_atom"], 3)
        expected_min_regret_atom = 0.05 * audit.HARTREE_TO_EV * 1000.0 / 5.0
        expected_max_regret_atom = 0.05 * audit.HARTREE_TO_EV * 1000.0 / 4.0
        self.assertAlmostEqual(fm["regret_mev_atom"]["min"], expected_min_regret_atom, places=8)
        self.assertAlmostEqual(fm["regret_mev_atom"]["max"], expected_max_regret_atom, places=8)

    def test_geometry_audit_detects_different_molecule_rmsd_and_z_mismatch(self):
        meta, data = make_synthetic_cache()
        ptr = data["mol_ptr"]
        data["mol_id"] = np.append(data["mol_id"], 9999)
        data["mol_ptr"] = np.append(ptr, ptr[-1] + 4)
        z_new = np.asarray([6, 1, 7, 8], dtype=np.int16)
        r_new = data["mol_r"][ptr[0]:ptr[1]].copy()
        r_new[0, 0] += 0.2
        data["mol_z"] = np.concatenate([data["mol_z"], z_new])
        data["mol_r"] = np.concatenate([data["mol_r"], r_new], axis=0)
        data["mol_charge"] = np.append(data["mol_charge"], 0)
        data["mol_mult"] = np.append(data["mol_mult"], 1)
        data["mol_smiles"] = audit.str_array(list(data["mol_smiles"]) + ["extra"])
        data["rec_id"] = np.append(data["rec_id"], 5000)
        for key, val in (
            ("rec_status", "complete"),
            ("rec_mol_id", 9999),
            ("rec_energy_ha", -102.0),
            ("rec_has_grad", True),
            ("rec_grad_len", 12),
            ("rec_max_abs_grad", 0.05),
            ("rec_max_norm_grad", 0.05),
            ("rec_ch_len", 1),
            ("rec_ch_sorted", True),
            ("rec_ch_status_last", "complete"),
            ("rec_ch_has_complete", True),
            ("rec_psi4_last", "1.8.2"),
            ("rec_psi4_latest_complete", "1.8.2"),
            ("rec_wall_time_last", 1.0),
            ("rec_modified_on_last", "2024-01-01T00:00:00Z"),
            ("rec_creator_last", "Psi4"),
        ):
            arr = data[key]
            if arr.dtype.kind == "U":
                data[key] = audit.str_array(list(arr) + [val])
            else:
                data[key] = np.append(arr, val)
        data["entry_rid_v13"][0] = 5000
        views = audit.build_aligned_views(data)
        geo = audit.geometry_audit(data, views)
        self.assertFalse(geo["exact_zero_rmsd_all_matched"])
        self.assertEqual(geo["different_molecule_id"], 1)
        self.assertEqual(geo["z_order_mismatches"], 0)
        self.assertAlmostEqual(geo["rmsd_angstrom"]["max"], 0.1, places=12)

    def test_split_design_count_invariants(self):
        meta, data = make_synthetic_cache()
        summary = audit.analyze(meta, data, seed=1)
        s_all = summary["split_feasibility"]["all_charges_pr91_recalc"]
        da = s_all["design_a_conformer_level"]
        self.assertFalse(da["parent_disjoint"])
        self.assertEqual(da["retain_rows"] + da["forget_rows"] + da["val_aff_rows"] + da["val_ret_rows"], 60)
        self.assertTrue(da["retain_full_element_support"])
        db = s_all["design_b_dipeptide_disjoint_80_20"]
        self.assertTrue(db["parent_disjoint"])
        self.assertEqual(db["retain_rows"] + db["forget_rows"] + db["val_aff_rows"] + db["val_ret_rows"], 60)
        self.assertEqual(db["dev_aff_families"] + db["val_aff_families"], s_all["affected_families"])
        self.assertEqual(db["dev_unaff_families"] + db["val_ret_families"], s_all["unaffected_families"])
        self.assertTrue(db["retain_full_element_support"])
        s_neut = summary["split_feasibility"]["neutral_only_pr91_recalc"]
        self.assertEqual(s_neut["eligible_families"], 8)
        self.assertEqual(s_neut["affected_families"], 4)


if __name__ == "__main__":
    unittest.main()
