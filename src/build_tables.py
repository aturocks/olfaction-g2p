#!/usr/bin/env python3
"""Build Supplementary_Tables.xlsx and individual CSV tables from results/.

Run from the repository root:
    python src/build_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import load_clean_panel

OUT_DIR = ROOT / "supplementary_tables"
CSV_DIR = OUT_DIR / "csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

DATA = ROOT / "data" / "curated"
RES_SCALING = ROOT / "results" / "scaling"
RES_AQUATIC = ROOT / "results" / "aquatic"
RES_AOB = ROOT / "results" / "aob"


def build_s1_feature_audit() -> pd.DataFrame:
    panel = load_clean_panel(root=ROOT)
    rows: list[dict[str, object]] = []
    view_meta = [
        ("summary_clean", "Intact receptor tabular (30 family summaries)", "Retained (biological predictor)"),
        ("subfamily_7tm", "Intact receptor tabular (91 seven-transmembrane subfamilies)", "Retained (biological predictor)"),
        ("sequence_clean", "Intact protein sequence diversity (30 MAFFT descriptors)", "Retained (sequence predictor)"),
        ("pseudo_frac", "Isolated pseudogene fractions (7 family ratios)", "Isolated sensitivity control only"),
        ("confound_controls", "Assembly & genome-size covariates", "Isolated confound control only"),
    ]
    seen: set[tuple[str, str]] = set()
    for vname, group_desc, role in view_meta:
        fv = panel.views.get(vname)
        if fv is None:
            continue
        for col in fv.columns:
            if (vname, col) in seen:
                continue
            seen.add((vname, col))
            rows.append(
                {
                    "feature_name": col,
                    "feature_view": vname,
                    "category": group_desc,
                    "modeling_role": role,
                    "status": "RETAINED" if "Retained" in role else "CONTROL_ONLY",
                }
            )
    for pname in panel.audit["summary_stripped_proxy_names"]:
        rows.append(
            {
                "feature_name": pname,
                "feature_view": "excluded_summary_proxy",
                "category": "Assembly fragmentation / non-7TM / edge proxy",
                "modeling_role": "Excluded by construction (zero leakage)",
                "status": "EXCLUDED_PROXY",
            }
        )
    raw_strip = panel.audit["raw_stripped_proxies"]
    for k in ("Ambiguous", "Edge", "Truncated", "Completeno7tm"):
        rows.append(
            {
                "feature_name": f"raw_subfamily_{k}_columns (n={raw_strip[k]})",
                "feature_view": "excluded_raw_subfamily_proxy",
                "category": f"Raw {k} subfamily count columns",
                "modeling_role": "Excluded by construction (zero leakage)",
                "status": "EXCLUDED_PROXY",
            }
        )
    return pd.DataFrame(rows)


def build_s11_dugong_trpc2() -> pd.DataFrame:
    audit = json.loads((RES_AOB / "dugong_trpc2_audit.json").read_text())
    rows = []
    for ex in audit["all_22_exons"]:
        indels_str = "; ".join(
            f"{d['type']} {d['length']}bp at nt {d['exon_nt']} ({'FS' if d['frameshift'] else 'in-frame'}: {d['seq']})"
            for d in ex["dugong_indels"]
        ) or "none"
        stops_str = "; ".join(
            f"codon {s['local_codon']} ({s['codon']} @ CM057467.1:{s['genomic_pos']:,})"
            for s in ex["dugong_local_stops"]
        ) or "none"
        ele_acc, ele_don = ex["elephant_splice"].split("..")
        dug_acc, dug_don = ex["dugong_splice"].split("..")
        man_acc, man_don = ex["manatee_splice"].split("..")
        splice_flag = "canonical"
        if ex["exon"] < 22 and dug_don != ele_don:
            shared = " (shared with T. manatus)" if man_don == dug_don else " (dugong-specific)"
            splice_flag = f"donor {ele_don}->{dug_don}{shared}"
        note = ""
        if ex["exon"] == 15:
            note = "SHARED SIRENIAN 26-bp frameshift deletion (identical in T. manatus); premature TGA at Ex15 codon 58 (75,841,547) and Ex16 codons 61 & 72"
        elif ex["exon"] == 11:
            note = "Dugong +1bp (A) & -4bp (ATCA) frameshifts producing 5 premature stop codons in Ex11"
        elif ex["exon"] == 22:
            note = "Dugong-specific nonsense CGA (Arg) -> TGA (Stop) at Ex22 codon 47 (75,851,619)"
        rows.append(
            {
                "exon": ex["exon"],
                "elephant_ref_len_bp": ex["elephant_len"],
                "elephant_splice": ex["elephant_splice"],
                "dugong_genomic_coord_CM057467_1": ex["dugong_genomic"],
                "dugong_len_bp": ex["dugong_len"],
                "dugong_delta_bp": ex["dugong_delta_bp"],
                "dugong_splice": ex["dugong_splice"],
                "manatee_delta_bp": ex["manatee_delta_bp"],
                "manatee_splice": ex["manatee_splice"],
                "splice_site_status": splice_flag,
                "dugong_indels": indels_str,
                "dugong_premature_stops": stops_str,
                "functional_interpretation": note,
            }
        )
    pv = audit["model_prospective_validation"]
    rows.append(
        {
            "exon": "SUMMARY",
            "elephant_ref_len_bp": 3879,
            "elephant_splice": "GCF_030014295.1 (XP_064144687.1)",
            "dugong_genomic_coord_CM057467_1": "GCA_030035585.1 CM057467.1:75,810,000-75,860,000 (0 N-bases)",
            "dugong_len_bp": 50001,
            "dugong_delta_bp": 0,
            "dugong_splice": "EGAPx PS065_010140 LOW QUALITY PROTEIN",
            "manatee_delta_bp": 0,
            "manatee_splice": "GCF_000243295.1 (NW_004444024.1)",
            "splice_site_status": "Pseudogenized in stem Sirenia",
            "dugong_indels": f"Blind LOOO P(AOB)={pv['sirenia_withheld_looo_dugong_blind_s0']:.3f} -> in silico s=-1 P(AOB)={pv['sirenia_withheld_looo_dugong_verified_s_neg1']:.3f}",
            "dugong_premature_stops": f"Full formula P(AOB): {pv['full_formula_dugong_blind_s0']:.3f} -> {pv['full_formula_dugong_verified_s_neg1']:.3f}",
            "functional_interpretation": f"Binary LOOO n=107: {pv['binary_looo_n107_accuracy_blind']} -> {pv['binary_looo_n107_accuracy_after_insilico']} (Brier {pv['binary_looo_n107_brier_blind']:.4f} -> {pv['binary_looo_n107_brier_after_insilico']:.4f}); 3-state n=56: 55/56 -> {pv['threestate_n56_after_insilico']['accuracy']}",
        }
    )
    return pd.DataFrame(rows)


def style_sheet(ws, df: pd.DataFrame, title: str, subtitle: str) -> None:
    title_font = Font(name="Calibri", size=12, bold=True, color="1B263B")
    sub_font = Font(name="Calibri", size=10, italic=True, color="415A77")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    hdr_fill = PatternFill("solid", fgColor="1B4965")
    zebra_fill = PatternFill("solid", fgColor="F4F7FA")
    body_font = Font(name="Calibri", size=10, color="111111")
    border = Border(bottom=Side(border_style="thin", color="D9E2EC"))

    ws.cell(1, 1, title).font = title_font
    ws.cell(2, 1, subtitle).font = sub_font

    start_row = 4
    cols = list(df.columns)
    for c_idx, col_name in enumerate(cols, 1):
        cell = ws.cell(start_row, c_idx, str(col_name))
        cell.font = hdr_font
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row_vals in enumerate(df.itertuples(index=False, name=None), start_row + 1):
        is_zebra = (r_idx - start_row) % 2 == 0
        for c_idx, val in enumerate(row_vals, 1):
            if pd.isna(val):
                val = ""
            elif not isinstance(val, (int, float)):
                val = str(val)
            cell = ws.cell(r_idx, c_idx, val)
            cell.font = body_font
            cell.border = border
            if is_zebra:
                cell.fill = zebra_fill
            cell.alignment = Alignment(vertical="center")

    ws.freeze_panes = f"A{start_row + 1}"
    ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(cols))}{start_row + len(df)}"
    for c_idx, col_name in enumerate(cols, 1):
        max_len = len(str(col_name))
        for val in df.iloc[:200, c_idx - 1]:
            s = "" if pd.isna(val) else str(val)
            if len(s) > max_len:
                max_len = len(s)
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 10), 48)


def main() -> None:
    tables: list[tuple[str, str, str, pd.DataFrame]] = [
        ("S1_Feature_Audit", "Supplementary Table 1 | Intact chemoreceptor feature panel and excluded proxy audit",
         "121 intact chemoreceptor features (30 family summaries, 91 7TM subfamilies), 30 sequence-diversity descriptors, isolated controls, and excluded assembly/fragmentation proxies (n = 2,209 genomes; SEED = 20261224).",
         build_s1_feature_audit()),
        ("S2_Ecology_Audit", "Supplementary Table 2 | Eight-trait ecological and life-history cross-validation audit",
         "Genus-blocked evaluation across 8 ecological traits (1,829 withheld records, 339 genera, 86 orders; 50,000 paired bootstraps).",
         pd.read_csv(RES_SCALING / "ecology_clean_audit.csv")),
        ("S3_Organ_Scaling", "Supplementary Table 3 | Quantitative vertebrate olfactory organ-scaling benchmarks",
         "Locked holdout, leave-one-genus-out (LOGO), and leave-one-order-out (LOOO) benchmarks across five tree-placed olfactory organs.",
         pd.read_csv(RES_SCALING / "pareto_summary.csv")),
        ("S4_Observed_Ecology", "Supplementary Table 4 | Observed-anatomy ecological contrasts",
         "REML-lambda PGLS and within-order/between-order ecological contrasts computed strictly on measured anatomy.",
         pd.read_csv(RES_SCALING / "observed_ecology_contrasts.csv")),
        ("S5_Chondrichthyes_Shifts", "Supplementary Table 5 | Chondrichthyes phylogenetic regime-shift sensitivity matrix",
         "11-endpoint x 9-control phylogenetic shift matrix (REML-lambda PGLS, pure BM, ML-lambda, two-optimum OU, OU-plus-nugget, and B = 5,000 parametric MC simulations).",
         pd.read_csv(RES_AQUATIC / "chondrichthyes_shift_tests.csv")),
        ("S6_Chondrichthyes_Anatomy", "Supplementary Table 6 | Curated cartilaginous fish olfactory neuroanatomy",
         "Primary-literature lamellar counts, secondary-fold surface multipliers, convergence ratios, and olfactory bulb mass shares.",
         pd.read_csv(DATA / "chondrichthyes_anatomy_curated.csv")),
        ("S7_Shark_Transfer", "Supplementary Table 7 | Cross-clade ray-finned fish to shark lamellar transfer models",
         "Within-Actinopterygii LOO benchmarks (n = 97 all in-tree; n = 84 BUSCO >= 85%) and cross-clade transfer onto six sharks.",
         pd.read_csv(RES_AQUATIC / "shark_transfer_models.csv")),
        ("S8_Mammal_AOB_Curated", "Supplementary Table 8 | Curated mammalian AOB neuroanatomy (n = 118)",
         "Species-level mammalian accessory olfactory bulb presence, absence, and Galpha-i2/Galpha-o zonation records with primary citations and DOIs.",
         pd.read_csv(DATA / "mammal_aob_curated.csv")),
        ("S9_Pathway_Genes", "Supplementary Table 9 | Curated mammalian TRPC2 and ancV1R ORF status (n = 153)",
         "Primary-literature genomic ORF curations for TRPC2 (144 directly verified) and ancV1R (140 directly verified).",
         pd.read_csv(DATA / "pathway_genes_curated.csv")),
        ("S10_Discordant_Validation", "Supplementary Table 10 | Diagnostic matched-OR pairs and anomalous mammals",
         "High-completeness matched-OR species contrasts, observed anomalies, and prospective test candidates with primary literature citations.",
         pd.read_csv(DATA / "discordant_literature_validation.csv")),
        ("S11_Dugong_TRPC2_InSilico", "Supplementary Table 11 | In silico 22-exon verification of Dugong dugon TRPC2 pseudogenization",
         "Gap-free chromosome-8 locus (GCA_030035585.1, CM057467.1:75,810,000-75,860,000) aligned against intact Loxodonta africana (GCF_030014295.1) and Trichechus manatus (GCF_000243295.1).",
         build_s11_dugong_trpc2()),
        ("S12_Binary_AOB_Benchmarks", "Supplementary Table 12 | Binary mammalian AOB cross-validation benchmarks",
         "LOOO and LOCO Brier, log-loss, AUROC, accuracy, and specificity across ten mammalian sensitivity cohorts.",
         pd.read_csv(RES_AOB / "binary_aob_pareto.csv")),
        ("S13_ThreeState_Benchmarks", "Supplementary Table 13 | Three-state AOB architecture and zonation benchmarks",
         "LOOO benchmarks for three-state AOB classification (n = 56 primary, 11 orders) and binary zonation (n = 23, 22, 20).",
         pd.read_csv(RES_AOB / "threestate_aob_pareto.csv")),
        ("S14_Pagel_Correlated_Evol", "Supplementary Table 14 | Pagel (1994) correlated-evolution LRTs and Monte Carlo calibration",
         "Discrete four-state CTMC LRTs across 22 hypotheses plus B = 500 parametric Monte Carlo null simulations.",
         pd.read_csv(RES_AOB / "pagel_correlated_evolution.csv")),
        ("S15_Mammal_501_AOB_Atlas", "Supplementary Table 15 | Genome-wide 501-mammal tree-placed AOB atlas",
         "501 tree-placed mammals across 24 orders; observation_status separates 114 anatomically studied species from 387 unexamined prospective forecasts.",
         pd.read_csv(RES_AOB / "mammal_501_aob_atlas.csv")),
    ]

    wb = Workbook()
    ws_idx = wb.active
    ws_idx.title = "README"

    idx_rows = []
    for idx, (sheet_name, title, desc, df) in enumerate(tables, 1):
        csv_name = f"Supplementary_Table_{idx:02d}_{sheet_name.split('_', 1)[1]}.csv"
        df.to_csv(CSV_DIR / csv_name, index=False)
        idx_rows.append(
            {"Table": f"Supplementary Table {idx}", "Sheet": sheet_name, "CSV_File": f"csv/{csv_name}",
             "Rows": len(df), "Columns": len(df.columns), "Description": desc}
        )

    style_sheet(
        ws_idx,
        pd.DataFrame(idx_rows),
        "Supplementary Tables: Modular chemoreceptor pathway models predict vertebrate olfactory neuroanatomy",
        "Deterministic outputs (SEED = 20261224). NCBI assemblies for in silico Dugong TRPC2 analysis: GCA_030035585.1, GCF_030014295.1, GCF_000243295.1.",
    )
    for sheet_name, title, desc, df in tables:
        ws = wb.create_sheet(title=sheet_name[:31])
        style_sheet(ws, df, title, desc)

    out_xlsx = OUT_DIR / "Supplementary_Tables.xlsx"
    wb.save(out_xlsx)
    print(f"Saved {out_xlsx} ({out_xlsx.stat().st_size / 1e6:.2f} MB, {len(tables)} tables + README)")


if __name__ == "__main__":
    main()
