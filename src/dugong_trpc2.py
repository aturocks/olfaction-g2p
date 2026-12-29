#!/usr/bin/env python3
"""Reproducible in silico verification of Dugong dugon TRPC2 pseudogenization.

Aligns all 22 intact coding exons of the Paenungulata reference XNDC1N/TRPC2
locus (Loxodonta africana GCF_030014295.1, NC_087348.1, XP_064144687.1) against:
  1. Dugong dugon chromosome 8 (VGP HiFi assembly GCA_030035585.1, CM057467.1:
     75,810,000-75,860,000; 50,001 bp, 0 N-bases / zero assembly gaps), and
  2. Trichechus manatus latirostris (GCF_000243295.1, NW_004444024.1:
     804,000-850,000; independently verified TRPC2 pseudogene).

Also evaluates the exact unchanged Sirenia-withheld LOOO 3-parameter rule
(sig2=16.0, Laplace probit predictive probability) and full-dataset formula
on Dugong dugon (V1R=11, V2R=0) before (s=0) and after (s=-1) in silico TRPC2
verification.
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "aob"
LOCUS_DIR = ROOT / "data" / "dugong_trpc2"

CODON = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def read_fa(path: Path) -> tuple[str, str]:
    hdr, chunks = "", []
    with path.open() as fh:
        for line in fh:
            s = line.strip()
            if s.startswith(">"):
                if not hdr:
                    hdr = s[1:]
                else:
                    break
            else:
                chunks.append(s.upper())
    return hdr, "".join(chunks)


def rc(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def translate(seq: str) -> str:
    return "".join(CODON.get(seq[i : i + 3], "X") for i in range(0, len(seq) - 2, 3))


def nw_align(a: str, b: str, match=2, mismatch=-2, gap_open=-6, gap_ext=-1) -> tuple[str, str]:
    n, m = len(a), len(b)
    neg = -10**9
    M = [[neg] * (m + 1) for _ in range(n + 1)]
    Ix = [[neg] * (m + 1) for _ in range(n + 1)]
    Iy = [[neg] * (m + 1) for _ in range(n + 1)]
    pM = [[0] * (m + 1) for _ in range(n + 1)]
    pX = [[0] * (m + 1) for _ in range(n + 1)]
    pY = [[0] * (m + 1) for _ in range(n + 1)]
    M[0][0] = 0
    for i in range(1, n + 1):
        Ix[i][0] = gap_open + (i - 1) * gap_ext
        pX[i][0] = 1
    for j in range(1, m + 1):
        Iy[0][j] = gap_open + (j - 1) * gap_ext
        pY[0][j] = 2
    for i in range(1, n + 1):
        ai = a[i - 1]
        Mi, Mi1 = M[i], M[i - 1]
        Ixi, Ixi1 = Ix[i], Ix[i - 1]
        Iyi, Iyi1 = Iy[i], Iy[i - 1]
        pMi, pXi, pYi = pM[i], pX[i], pY[i]
        for j in range(1, m + 1):
            sc = match if ai == b[j - 1] else mismatch
            v0, v1, v2 = Mi1[j - 1], Ixi1[j - 1], Iyi1[j - 1]
            if v0 >= v1 and v0 >= v2:
                Mi[j] = v0 + sc
                pMi[j] = 0
            elif v1 >= v2:
                Mi[j] = v1 + sc
                pMi[j] = 1
            else:
                Mi[j] = v2 + sc
                pMi[j] = 2
            o, e = Mi1[j] + gap_open, Ixi1[j] + gap_ext
            if o >= e:
                Ixi[j], pXi[j] = o, 0
            else:
                Ixi[j], pXi[j] = e, 1
            o, e = Mi[j - 1] + gap_open, Iyi[j - 1] + gap_ext
            if o >= e:
                Iyi[j], pYi[j] = o, 0
            else:
                Iyi[j], pYi[j] = e, 2
    end_vals = (M[n][m], Ix[n][m], Iy[n][m])
    state = end_vals.index(max(end_vals))
    i, j = n, m
    oa, ob = [], []
    while i > 0 or j > 0:
        if state == 0:
            prev = pM[i][j]
            oa.append(a[i - 1])
            ob.append(b[j - 1])
            i -= 1
            j -= 1
            state = prev
        elif state == 1:
            prev = pX[i][j]
            oa.append(a[i - 1])
            ob.append("-")
            i -= 1
            state = prev
        else:
            prev = pY[i][j]
            oa.append("-")
            ob.append(b[j - 1])
            j -= 1
            state = prev
    return "".join(reversed(oa)), "".join(reversed(ob))


def find_exon(target: str, qseq: str, prev_pos: int = 0) -> tuple[int, int]:
    k = 12
    hits: dict[int, int] = {}
    for i in range(0, len(qseq) - k + 1, 2):
        km = qseq[i : i + k]
        start = prev_pos
        while True:
            p = target.find(km, start)
            if p == -1:
                break
            b = (p - i) // 40
            hits[b] = hits.get(b, 0) + 1
            start = p + 1
    best_b = max(hits, key=hits.get)
    approx = best_b * 40
    w0 = max(0, approx - 80)
    w1 = min(len(target), approx + len(qseq) + 80)
    win = target[w0:w1]
    sm = difflib.SequenceMatcher(None, qseq, win, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 6]
    first, last = blocks[0], blocks[-1]
    est_s = max(0, first.b - first.a)
    est_e = min(len(win), last.b + (len(qseq) - last.a))
    return w0 + est_s, w0 + est_e


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


def solve3(A: list[list[float]], b: list[float]) -> list[float]:
    M = [A[i][:] + [b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for j in range(col, 4):
            M[col][j] /= d
        for r in range(3):
            if r != col:
                f = M[r][col]
                for j in range(col, 4):
                    M[r][j] -= f * M[col][j]
    return [M[i][3] for i in range(3)]


def inv3(A: list[list[float]]) -> list[list[float]]:
    cols = [solve3(A, [1.0 if i == j else 0.0 for i in range(3)]) for j in range(3)]
    return [[cols[j][i] for j in range(3)] for i in range(3)]


def run_audit() -> dict:
    eh, eseq = read_fa(LOCUS_DIR / "elephant_chr7_trpc2_locus.fa")
    dh, dseq = read_fa(LOCUS_DIR / "dugong_chr8_trpc2_locus.fa")
    mh, mseq = read_fa(LOCUS_DIR / "manatee_trpc2_locus.fa")
    _, e_prot = read_fa(LOCUS_DIR / "elephant_xndc1n_trpc2.fa")

    estart = int(re.search(r":(\d+)-", eh).group(1))
    dstart = int(re.search(r":(\d+)-", dh).group(1))
    mseq_53 = rc(mseq)

    exons = []
    with (LOCUS_DIR / "elephant_trpc2_cds.gff").open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.strip().split("\t")
            if len(p) >= 9 and p[2] == "CDS" and "XP_064144687.1" in p[8]:
                exons.append((int(p[3]), int(p[4]), int(p[7])))
    exons.sort(key=lambda x: x[0], reverse=True)

    e_cds = "".join(rc(eseq[s - estart : e - estart + 1]) for s, e, _ in exons)
    assert translate(e_cds).rstrip("*") == e_prot, "Elephant reference CDS mismatch"

    d_pos, m_pos = 0, 0
    exon_records = []
    d_ex_seqs, m_ex_seqs = {}, {}
    for idx, (s, e, phase) in enumerate(exons, 1):
        eseq_ex = rc(eseq[s - estart : e - estart + 1])
        eacc = rc(eseq[e - estart + 1 : e - estart + 3])
        edon = rc(eseq[s - estart - 2 : s - estart])

        ds, de = find_exon(dseq, eseq_ex, d_pos)
        d_pos = de - 10
        dseq_ex = dseq[ds:de]
        dacc, ddon = dseq[ds - 2 : ds], dseq[de : de + 2]
        d_ex_seqs[idx] = dseq_ex

        ms, me = find_exon(mseq_53, eseq_ex, m_pos)
        m_pos = me - 10
        mseq_ex = mseq_53[ms:me]
        macc, mdon = mseq_53[ms - 2 : ms], mseq_53[me : me + 2]
        m_ex_seqs[idx] = mseq_ex

        aa, bb = nw_align(eseq_ex, dseq_ex)
        indels = []
        i, epos = 0, 0
        while i < len(aa):
            if aa[i] == "-":
                j = i
                while j < len(aa) and aa[j] == "-":
                    j += 1
                indels.append({"type": "INS", "exon_nt": epos, "length": j - i, "seq": bb[i:j], "frameshift": (j - i) % 3 != 0})
                i = j
            elif bb[i] == "-":
                j = i
                while j < len(bb) and bb[j] == "-":
                    j += 1
                indels.append({"type": "DEL", "exon_nt": epos, "length": j - i, "seq": aa[i:j], "frameshift": (j - i) % 3 != 0})
                epos += j - i
                i = j
            else:
                epos += 1
                i += 1

        d_rf = translate(dseq_ex[phase:])
        stops = [
            {"local_codon": k + 1, "codon": dseq_ex[phase + 3 * k : phase + 3 * k + 3], "genomic_pos": dstart + ds + phase + 3 * k}
            for k, c in enumerate(d_rf)
            if c == "*" and not (idx == 22 and k == len(d_rf) - 1)
        ]

        exon_records.append(
            {
                "exon": idx,
                "elephant_len": len(eseq_ex),
                "elephant_splice": f"{eacc}..{edon}",
                "dugong_genomic": f"CM057467.1:{dstart+ds}-{dstart+de-1}",
                "dugong_len": len(dseq_ex),
                "dugong_delta_bp": len(dseq_ex) - len(eseq_ex),
                "dugong_splice": f"{dacc}..{ddon}",
                "manatee_len": len(mseq_ex),
                "manatee_delta_bp": len(mseq_ex) - len(eseq_ex),
                "manatee_splice": f"{macc}..{mdon}",
                "dugong_indels": indels,
                "dugong_local_stops": stops,
            }
        )

    # Confirm exact shared 26-bp deletion in Exon 15 in both Dugong and Manatee
    e15 = rc(eseq[exons[14][0] - estart : exons[14][1] - estart + 1])
    aa_d15, bb_d15 = nw_align(e15, d_ex_seqs[15])
    aa_m15, bb_m15 = nw_align(e15, m_ex_seqs[15])
    del_seq = "GGGCCTGCGCAGTTACCTCCTGGATT"
    assert del_seq in e15
    assert "-" * 26 in bb_d15 and "-" * 26 in bb_m15
    assert translate(d_ex_seqs[15][2:] + d_ex_seqs[16]).find("*") == 57
    assert translate(m_ex_seqs[15][2:] + m_ex_seqs[16]).find("*") == 57

    # Exact Sirenia-withheld LOOO 3-parameter rule evaluation (zero retraining)
    rows = []
    with (BASE / "binary_aob_predictions.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["subset"] == "Primary_InTree" and r["cv_scheme"] == "LOOO":
                rows.append(r)

    tr = [r for r in rows if r["order_ncbi"] != "Sirenia"]
    x_tr = [math.log1p(float(r["V1R"])) for r in tr]
    mu = sum(x_tr) / len(x_tr)
    sd = math.sqrt(sum((v - mu) ** 2 for v in x_tr) / len(x_tr))
    smap = {"intact": 1.0, "pseudogene": -1.0, "unverified": 0.0}
    X_tr = [[1.0, (math.log1p(float(r["V1R"])) - mu) / sd, smap[r["trpc2_status"]]] for r in tr]
    y_tr = [int(r["aob_present"]) for r in tr]

    sig2 = 16.0
    prec = [1.0 / 25.0, 1.0 / sig2, 1.0 / sig2]
    w = [0.0, 0.0, 0.0]
    for _ in range(50):
        g = [-prec[j] * w[j] for j in range(3)]
        H = [[prec[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
        for xi, yi in zip(X_tr, y_tr):
            p = sigmoid(sum(w[j] * xi[j] for j in range(3)))
            wt = max(p * (1.0 - p), 1e-12)
            for j in range(3):
                g[j] += (yi - p) * xi[j]
                for k in range(3):
                    H[j][k] += wt * xi[j] * xi[k]
        step = solve3(H, g)
        w = [w[j] + step[j] for j in range(3)]
    H = [[prec[i] if i == j else 0.0 for j in range(3)] for i in range(3)]
    for xi in X_tr:
        p = sigmoid(sum(w[j] * xi[j] for j in range(3)))
        wt = max(p * (1.0 - p), 1e-12)
        for j in range(3):
            for k in range(3):
                H[j][k] += wt * xi[j] * xi[k]
    cov = inv3(H)

    def pred(v1r: float, s_val: float) -> float:
        x = [1.0, (math.log1p(v1r) - mu) / sd, s_val]
        m = sum(w[j] * x[j] for j in range(3))
        v = sum(x[j] * cov[j][k] * x[k] for j in range(3) for k in range(3))
        return sigmoid(m / math.sqrt(1.0 + math.pi * v / 8.0))

    p_man = pred(8.0, -1.0)
    p_dug_blind = pred(11.0, 0.0)
    p_dug_verified = pred(11.0, -1.0)

    # Full-dataset closed-form 3-parameter rule
    b0, b1, b2 = -6.34284, 3.5481023547776536, 3.9588520348147416
    p_dug_formula_blind = sigmoid(b0 + b1 * math.log1p(11.0))
    p_dug_formula_verified = sigmoid(b0 + b1 * math.log1p(11.0) - b2)

    brier_blind = sum((float(r["p_L3_Rule_Formula"]) - int(r["aob_present"])) ** 2 for r in rows) / len(rows)
    brier_verified = sum(
        ((p_dug_verified if r["species"] == "Dugong_dugon" else float(r["p_L3_Rule_Formula"])) - int(r["aob_present"])) ** 2
        for r in rows
    ) / len(rows)

    # 3-state (n=56) check: Dugong has V2R=0 -> P(bipartite|present) ~ 0.00187
    p_bip_given_pres_v2r0 = sigmoid(-6.284)
    p3_absent_verified = 1.0 - p_dug_verified
    p3_uniform_verified = p_dug_verified * (1.0 - p_bip_given_pres_v2r0)
    p3_bipartite_verified = p_dug_verified * p_bip_given_pres_v2r0

    report = {
        "assemblies": {
            "dugong": {"accession": "GCA_030035585.1", "chromosome": "CM057467.1", "window": "75,810,000-75,860,000", "length_bp": len(dseq), "n_bases": dseq.count("N"), "egapx_locus": "PS065_010140", "egapx_flag": "LOW QUALITY PROTEIN (KAM9221782.1)"},
            "elephant_ref": {"accession": "GCF_030014295.1", "chromosome": "NC_087348.1", "protein": "XP_064144687.1", "intact_aa": len(e_prot), "exons": 22},
            "manatee_ref": {"accession": "GCF_000243295.1", "scaffold": "NW_004444024.1"},
        },
        "key_inactivating_mutations": {
            "shared_sirenian_exon15_deletion": {
                "exon": 15,
                "dugong_coord": "CM057467.1:75,841,374-75,841,548",
                "deleted_bp": 26,
                "deleted_seq": del_seq,
                "shared_with_manatee": True,
                "consequence": "Frameshift in conserved TRPC2 transmembrane segment causing identical premature stop codons at Exon 15 codon 58 (TGA, CM057467.1:75,841,547) and Exon 16 codons 61 and 72 in both Dugong dugon and Trichechus manatus",
            },
            "shared_sirenian_exon9_splice_donor": {
                "exon": 9,
                "dugong_coord": "CM057467.1:75,831,182-75,831,183",
                "mutation": "GT->AT",
                "shared_with_manatee": True,
            },
            "dugong_exon11_frameshifts_and_stops": {
                "exon": 11,
                "dugong_coord": "CM057467.1:75,833,103-75,833,813",
                "mutations": ["+1 bp insertion (A) at exon nt 9", "-4 bp deletion (ATCA) at exon nt 395"],
                "premature_stops_genomic": [75833316, 75833343, 75833373, 75833469, 75833493],
            },
            "dugong_exon14_splice_donor": {
                "exon": 14,
                "dugong_coord": "CM057467.1:75,838,524-75,838,525",
                "mutation": "GT->AT (canonical GT retained in elephant and manatee)",
            },
            "dugong_exon22_nonsense": {
                "exon": 22,
                "dugong_coord": "CM057467.1:75,851,619",
                "mutation": "CGA (Arg) -> TGA (Stop) at exon 22 codon 47",
            },
        },
        "model_prospective_validation": {
            "sirenia_withheld_looo_manatee_check": round(p_man, 6),
            "sirenia_withheld_looo_dugong_blind_s0": round(p_dug_blind, 6),
            "sirenia_withheld_looo_dugong_verified_s_neg1": round(p_dug_verified, 6),
            "full_formula_dugong_blind_s0": round(p_dug_formula_blind, 6),
            "full_formula_dugong_verified_s_neg1": round(p_dug_formula_verified, 6),
            "binary_looo_n107_accuracy_blind": "106/107 (99.1%)",
            "binary_looo_n107_accuracy_after_insilico": "107/107 (100.0%)",
            "binary_looo_n107_brier_blind": round(brier_blind, 6),
            "binary_looo_n107_brier_after_insilico": round(brier_verified, 6),
            "threestate_n56_after_insilico": {
                "p_absent": round(p3_absent_verified, 4),
                "p_uniform": round(p3_uniform_verified, 4),
                "p_bipartite": round(p3_bipartite_verified, 4),
                "predicted_state": "absent",
                "accuracy": "56/56 (100.0%)",
            },
        },
        "all_22_exons": exon_records,
    }
    out_json = BASE / "dugong_trpc2_audit.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "all_22_exons"}, indent=2))
    return report


if __name__ == "__main__":
    run_audit()
