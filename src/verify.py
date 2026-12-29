"""Cross-module consistency checks across scaling, aquatic, and mammalian AOB outputs.

Checks species counts, BUSCO scores, tree placement, taxonomic orders,
receptor counts (OR/TAAR/V1R/V2R/OLR), overlapping taxa, in-tree filtering,
11 Chondrichthyes shift endpoints, modular 3-state AOB and Pagel MC outputs,
and BUSCO >= 0.90 / in-tree status for main-figure species.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import load_clean_panel

EXPECTED_SHIFT_ENDPOINTS = [
    "log1p_OR",
    "log1p_V2R",
    "log1p_OLR",
    "log_OR_V2R",
    "logit_OR_share",
    "logit_share_V2R",
    "clr_OLR_OR",
    "clr_OLR_V2R",
    "arcsin_sqrt_v2r_of_or_v2r",
    "share_V2R",
    "v2r_of_or_v2r",
]


def run_checks() -> dict[str, object]:
    panel = load_clean_panel(ROOT, verify_checksums=True)
    df_panel = pd.read_csv(ROOT / "data/inputs/vertebrate_panel.csv").set_index("species")
    assert len(df_panel) == panel.n_species == 2209
    assert panel.audit["proxies_in_biological_views"] == 0

    # Check all species-level result CSVs against the master genome panel
    csv_paths = sorted((ROOT / "results").rglob("*.csv"))
    checked_files = 0
    checked_rows = 0
    for p in csv_paths:
        d = pd.read_csv(p)
        if "species" not in d.columns:
            continue
        checked_files += 1
        assert d["species"].isin(df_panel.index).all(), f"Unknown species in {p}"
        checked_rows += len(d)
        for col in ("OR", "TAAR", "V1R", "V2R", "OLR"):
            if col in d.columns:
                ok = d[col].notna()
                assert np.allclose(
                    d.loc[ok, col].astype(float),
                    df_panel.loc[d.loc[ok, "species"], col].astype(float),
                    atol=1e-6,
                ), f"Receptor count mismatch in {p} ({col})"
        for qcol in ("quality", "busco_quality"):
            if qcol in d.columns:
                ok = d[qcol].notna()
                assert np.allclose(
                    d.loc[ok, qcol].astype(float),
                    df_panel.loc[d.loc[ok, "species"], "quality"].astype(float),
                    atol=5.1e-5,
                ), f"BUSCO mismatch in {p} ({qcol})"
        if "in_tree" in d.columns:
            ok = d["in_tree"].notna()
            assert np.array_equal(
                d.loc[ok, "in_tree"].astype(bool).values,
                df_panel.loc[d.loc[ok, "species"], "in_tree"].astype(bool).values,
            ), f"in_tree mismatch in {p}"
        if "order_ncbi" in d.columns:
            ok = d["order_ncbi"].notna()
            assert np.array_equal(
                d.loc[ok, "order_ncbi"].astype(str).values,
                df_panel.loc[d.loc[ok, "species"], "order_ncbi"].astype(str).values,
            ), f"order_ncbi mismatch in {p}"

    # Organ scaling outputs
    rep_scaling = json.loads((ROOT / "results/scaling/report.json").read_text())
    obs_eco = pd.read_csv(ROOT / "results/scaling/observed_ecology_contrasts.csv")
    assert (obs_eco["provenance"] == "observed").all(), "Non-observed provenance in observed_ecology_contrasts.csv"
    lev = pd.read_csv(ROOT / "results/scaling/leverage_and_residuals.csv")
    assert lev["in_tree"].astype(bool).all(), "leverage_and_residuals.csv contains unplaced species"
    for ep in ("fish_folds", "bird_bulb", "mammal_bulb", "mammal_endocast", "mammal_turbinals", "mammal_turbinals_bm"):
        sub = lev[lev["endpoint"] == ep]
        assert len(sub) == rep_scaling["endpoint_counts"][ep]["n_in_tree_primary"], (
            f"in-tree count mismatch on {ep}: {len(sub)} vs {rep_scaling['endpoint_counts'][ep]['n_in_tree_primary']}"
        )
    flagships_scaling = sorted({r["species"] for r in rep_scaling["flagship_exemplars_BUSCO90"]})
    assert len(flagships_scaling) == 20

    # Aquatic shifts and shark lamellar transfer
    rep_aq = json.loads((ROOT / "results/aquatic/report.json").read_text())
    b_shift = pd.read_csv(ROOT / "results/aquatic/chondrichthyes_shift_tests.csv")
    assert b_shift["endpoint"].unique().tolist() == EXPECTED_SHIFT_ENDPOINTS
    assert len(b_shift) == 99  # 9 subsets x 11 endpoints
    b_trans = pd.read_csv(ROOT / "results/aquatic/shark_transfer_models.csv")
    assert set(b_trans["regime"].unique()) == {
        "ray_loo_intree_n97",
        "ray_loo_busco85_intree_n84",
        "shark_transfer_from_intree_n97",
        "shark_transfer_from_busco85_intree_n84",
        "shark_transfer_from_positive_intree_n86",
        "shark_with_other_shark_orders",
    }
    in_tr = df_panel["in_tree"].astype(bool)
    assert int((in_tr & (df_panel["quality"] >= 0.85)).sum()) == rep_aq["key_chondrichthyes_shift_busco85"][0]["n_total"] == 1317
    assert int((in_tr & (df_panel["class"] == "Chondrichthyes") & (df_panel["quality"] >= 0.85)).sum()) == 9

    pairs_aq = pd.read_csv(ROOT / "results/aquatic/high_busco_fish_pairs.csv")
    for pref in ("shark", "teleost"):
        sps = pairs_aq[f"{pref}_species"].tolist()
        panel.assert_flagship_quality(sps, min_busco=0.896, require_in_tree=True)
        for col in ("OR", "TAAR", "V1R", "V2R", "OLR"):
            assert np.array_equal(
                pairs_aq[f"{pref}_{col}"].astype(int).values,
                df_panel.loc[sps, col].astype(int).values,
            )
    main_pairs_aq = pairs_aq[pairs_aq["main_fig_flagship"].astype(bool)]
    assert len(main_pairs_aq) == 5
    flagships_aq = sorted(set(main_pairs_aq["shark_species"]) | set(main_pairs_aq["teleost_species"]))

    a_fish = lev[lev["endpoint"] == "fish_folds"].set_index("species")
    for _, r in pairs_aq.iterrows():
        if r["teleost_species"] in a_fish.index:
            assert np.isclose(np.expm1(a_fish.loc[r["teleost_species"], "y_obs"]), r["teleost_lamellae"], atol=1e-4)

    # Mammalian AOB models, Pagel tests, and 501-mammal atlas
    rep_aob = json.loads((ROOT / "results/aob/report.json").read_text())
    mam = df_panel[df_panel["class"] == "Mammalia"]
    assert len(mam) == rep_aob["mammal_panel"]["total_mammals"] == 555
    assert int(mam["in_tree"].sum()) == rep_aob["mammal_panel"]["in_tree_mammals"] == 501

    c_tp = pd.read_csv(ROOT / "results/aob/threestate_aob_pareto.csv")
    m3_mod = c_tp[(c_tp["subset"] == "ThreeState_Primary") & (c_tp["model_id"] == "M3_Rule_2Axis_Modular_Pathway")].iloc[0]
    assert np.isclose(float(m3_mod["multinomial_brier"]), 0.0931, atol=2e-4)
    assert np.isclose(float(m3_mod["macro_f1"]), 0.9834, atol=2e-4)
    assert np.isclose(float(m3_mod["accuracy"]), 55.0 / 56.0, atol=1e-4)

    c_pagel = pd.read_csv(ROOT / "results/aob/pagel_correlated_evolution.csv")
    t2_mc = c_pagel[c_pagel["test_id"] == "T2_Zonation_Bipartite_vs_V2R_ge4"].iloc[0]
    assert int(t2_mc["mc_n_sims"]) == 500
    assert np.isclose(float(t2_mc["p_parametric_mc"]), 0.0020, atol=1e-4)

    c_atl = pd.read_csv(ROOT / "results/aob/mammal_501_aob_atlas.csv").set_index("species")
    assert len(c_atl) == 501
    assert int((c_atl["observation_status"] == "unverified_forecast").sum()) == 387
    v2r0 = c_atl[c_atl["V2R"] == 0]
    bin_abs = v2r0["p_binary_rule_formula"] < 0.5
    m3_abs = v2r0["pred_3state_rule_pathway"] == "absent"
    assert int((bin_abs != m3_abs).sum()) == 0, "Binary vs 3-state mismatch on V2R==0"

    c_disc = pd.read_csv(ROOT / "results/aob/discordant_taxa_scores.csv")
    flagships_aob = sorted(c_disc.loc[c_disc["main_fig_flagship"].astype(bool), "species"].unique())
    assert len(flagships_aob) == 20

    a_mam = lev[lev["endpoint"].isin(["mammal_bulb", "mammal_endocast", "mammal_turbinals"])].drop_duplicates("species").set_index("species")
    shared_mam = sorted(set(a_mam.index) & set(c_atl.index))
    for sp in shared_mam:
        for col in ("OR", "TAAR", "V1R", "V2R", "OLR"):
            assert int(a_mam.loc[sp, col]) == int(c_atl.loc[sp, col]) == int(df_panel.loc[sp, col])
        assert abs(float(a_mam.loc[sp, "busco_quality"]) - float(c_atl.loc[sp, "busco_quality"])) < 5.1e-5
        assert str(a_mam.loc[sp, "order_ncbi"]) == str(c_atl.loc[sp, "order_ncbi"])

    # Verify BUSCO >= 0.90 and tree placement across all main-figure species
    all_main_flagships = sorted(set(flagships_scaling) | set(flagships_aq) | set(flagships_aob))
    rep_90 = panel.assert_flagship_quality(all_main_flagships, min_busco=0.90, require_in_tree=True)

    return {
        "status": "PASS",
        "species_csvs_checked": checked_files,
        "species_rows_verified": checked_rows,
        "scaling_in_tree_enforced": True,
        "shift_endpoints_verified": len(EXPECTED_SHIFT_ENDPOINTS),
        "shark_teleost_main_pairs": len(main_pairs_aq),
        "overlapping_mammals_verified": len(shared_mam),
        "modular_3state_acc": round(float(m3_mod["accuracy"]), 4),
        "modular_3state_mbrier": round(float(m3_mod["multinomial_brier"]), 4),
        "pagel_mc_p": round(float(t2_mc["p_parametric_mc"]), 4),
        "atlas_v2r0_contradictions": 0,
        "main_fig_species_unique": len(all_main_flagships),
        "main_fig_species_by_module": {
            "scaling": len(flagships_scaling),
            "aquatic": len(flagships_aq),
            "aob": len(flagships_aob),
        },
        "main_fig_min_busco": round(min(v["busco_quality"] for v in rep_90.values()), 4),
        "all_main_fig_ge_090_and_in_tree": True,
    }


if __name__ == "__main__":
    summary = run_checks()
    print("Cross-module consistency checks passed:")
    print(json.dumps(summary, indent=2))
