"""Chemoreceptor feature loader and input-integrity checks.

Loads the 2,209-species vertebrate chemoreceptor panel from
data/inputs/vertebrate_panel.csv, data/inputs/arrays.npz, and optionally
data/inputs/seq_features.csv. Excludes assembly-fragmentation, contig-edge,
truncated, and non-7TM proxy columns from predictor views and provides
helpers to check split disjointness, species quality, and provenance.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256: dict[str, str] = {
    "data/inputs/vertebrate_panel.csv": (
        "dbd377c39a4dfd6f09d99ae6812b4cdcd94afb13847c2a260ae85f49892daccf"
    ),
    "data/inputs/arrays.npz": (
        "b77b5a677b3a5a4127e91df2a5d011fe13b3f791c46550b40e706c2cae8abf7f"
    ),
    "data/inputs/seq_features.csv": (
        "d69af6a110155812991469ce80d71879f76319866f1433d6f9a31157dd9919fc"
    ),
}

FAMILIES: tuple[str, ...] = ("OR", "TAAR", "V1R", "V2R", "T1R", "T2R")
OLR_FAMILIES: tuple[str, ...] = ("OR", "TAAR", "V1R", "V2R")
TR_FAMILIES: tuple[str, ...] = ("T1R", "T2R")
ANATOMY_TASKS: tuple[str, ...] = (
    "fish_folds",
    "bird_bulb",
    "mammal_bulb",
    "mammal_endocast",
)
ECOLOGY_TRAITS: tuple[str, ...] = (
    "T1_diet",
    "T2_habitat_medium",
    "T3_mammal_foraging",
    "T4_mammal_activity",
    "T5_fish_salinity",
    "T6_fish_depth",
    "T7_body_mass",
    "T8_longevity",
)

# Forbidden substrings in ANY biological predictor matrix (case-insensitive).
PROXY_DENYLIST_SUBSTRINGS: tuple[str, ...] = (
    "trunc",
    "edge",
    "ambiguous",
    "fragment_frac",
    "intact7tm_frac",
    "completeno7tm",
    "all_loci",
    "genome_size",
    "per_gb",
    "busco",
    "quality",
    "asm_",
    "assembly_",
)

PSEUDO_DENYLIST_SUBSTRINGS: tuple[str, ...] = ("pseudo",)

# Exact allowlists for summary_X (30 clean intact biological summaries out of 76).
FAMILY_COUNT_COLS: tuple[str, ...] = (
    "log1p_complete_OR",
    "log1p_complete_TAAR",
    "log1p_complete_V1R",
    "log1p_complete_V2R",
    "log1p_complete_T1R",
    "log1p_complete_T2R",
    "log1p_OLR_complete",
    "log1p_TR_complete",
)

SUMMARY_SHARE_CLR_COLS: tuple[str, ...] = (
    "clr_OLR_OR",
    "clr_OLR_TAAR",
    "clr_OLR_V1R",
    "clr_OLR_V2R",
    "log1p_OR_airborne",
    "log1p_OR_aquatic",
    "OR_airborne_frac",
)

DERIVED_SHARE_CLR_COLS: tuple[str, ...] = (
    "share_OLR_OR",
    "share_OLR_TAAR",
    "share_OLR_V1R",
    "share_OLR_V2R",
    "log_odds_OR_vs_nonOR",
)

SUBFAMILY_DIVERSITY_COLS: tuple[str, ...] = (
    "subclade_entropy_OR",
    "subclade_eff_num_OR",
    "subclade_n_active_OR",
    "subclade_entropy_V2R",
    "subclade_eff_num_V2R",
    "subclade_n_active_V2R",
    "subclade_entropy_V1R",
    "subclade_eff_num_V1R",
    "subclade_n_active_V1R",
    "subclade_entropy_TAAR",
    "subclade_eff_num_TAAR",
    "subclade_n_active_TAAR",
    "subclade_entropy_ALL_OLR",
    "subclade_eff_num_ALL_OLR",
    "subclade_n_active_ALL_OLR",
)

PSEUDO_FRAC_COLS: tuple[str, ...] = (
    "pseudo_frac_OR",
    "pseudo_frac_TAAR",
    "pseudo_frac_V1R",
    "pseudo_frac_V2R",
    "pseudo_frac_T1R",
    "pseudo_frac_T2R",
    "OLR_pseudo_frac",
)

PSEUDO_RAW_EXCLUDED_SUMMARY_COLS: tuple[str, ...] = (
    "log1p_pseudo_OR",
    "log1p_pseudo_TAAR",
    "log1p_pseudo_V1R",
    "log1p_pseudo_V2R",
    "log1p_pseudo_T1R",
    "log1p_pseudo_T2R",
    "log1p_OLR_pseudo",
)

CONFOUND_CONTROL_COLS: tuple[str, ...] = (
    "busco_quality",
    "log10_genome_size",
    "asm_chromosome",
    "asm_scaffold",
    "asm_contig",
    "mean_olr_fragment_frac",
)

SEQUENCE_METRICS: tuple[str, ...] = (
    "aa_pdist",
    "aa_site_sd",
    "aa_site_h",
    "aa2_h",
    "aa2_js",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_proxies(
    feature_names: Iterable[str],
    *,
    allow_pseudo: bool = False,
    context: str = "biological predictor matrix",
) -> None:
    """Hard assertion that ZERO assembly, fragmentation, genome-size, or
    incomplete-7TM proxy features exist in ``feature_names``.

    When ``allow_pseudo=False`` (default for all primary intact receptor views),
    pseudogene columns are also rejected so degradation features can never leak
    silently into intact repertoire models.
    """
    names = [str(c) for c in feature_names]
    forbidden = list(PROXY_DENYLIST_SUBSTRINGS)
    if not allow_pseudo:
        forbidden.extend(PSEUDO_DENYLIST_SUBSTRINGS)

    violations: list[tuple[str, str]] = []
    for name in names:
        low = name.lower()
        for token in forbidden:
            if token in low:
                violations.append((name, token))
                break
    if violations:
        preview = ", ".join(f"{n} (matched '{t}')" for n, t in violations[:10])
        raise AssertionError(
            f"CONFOUND/PROXY VIOLATION in {context}: {len(violations)} forbidden "
            f"feature(s) detected: {preview}"
        )


def assert_observed_only(provenance: str, context: str = "ecological regression") -> None:
    """Guard prohibiting ecological/habitat regressions on model-imputed atlases."""
    if provenance != "observed":
        raise AssertionError(
            f"CIRCULARITY VIOLATION in {context}: provenance must be 'observed', "
            f"got {provenance!r}. Imputed anatomical atlases cannot be regressed "
            "against ecological or habitat traits."
        )


def assert_no_split_leakage(
    train_idx: Sequence[int] | np.ndarray,
    test_idx: Sequence[int] | np.ndarray,
    group_labels: Sequence[object] | np.ndarray | None = None,
    *,
    group_name: str = "group",
) -> None:
    """Assert strict species-level AND optional group-level (genus/order/clade) disjointness."""
    tr = np.asarray(train_idx, dtype=int)
    te = np.asarray(test_idx, dtype=int)
    if len(tr) == 0 or len(te) == 0:
        raise AssertionError("Train and test index sets must both be non-empty.")
    overlap = set(tr.tolist()) & set(te.tolist())
    if overlap:
        raise AssertionError(
            f"SPLIT LEAKAGE: {len(overlap)} overlapping species index(es) between train and test."
        )
    if group_labels is not None:
        g = np.asarray(group_labels)
        g_overlap = set(g[tr].tolist()) & set(g[te].tolist())
        if g_overlap:
            sample = sorted(str(x) for x in g_overlap)[:5]
            raise AssertionError(
                f"GROUP SPLIT LEAKAGE ({group_name}): {len(g_overlap)} shared "
                f"{group_name}(s) between train and test: {sample}"
            )


def standardize_train_only(
    X: np.ndarray,
    train_idx: Sequence[int] | np.ndarray,
    *,
    clip: float | None = None,
    min_finite_train: int = 5,
    min_std: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leak-free standardization and NaN imputation fitted STRICTLY on ``train_idx``.

    Returns ``(Z_all, keep_mask, train_mean, train_std)`` where ``Z_all`` has shape
    ``(X.shape[0], keep_mask.sum())`` with all non-finite entries imputed to the
    training column mean (0.0 after centering).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    tr = np.asarray(train_idx, dtype=int)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {X_arr.shape}")
    if len(tr) < 2:
        raise ValueError("Need at least 2 training rows to standardize.")

    X_tr = X_arr[tr]
    finite_tr = np.isfinite(X_tr)
    n_ok = finite_tr.sum(axis=0)
    mu = np.zeros(X_arr.shape[1], dtype=np.float64)
    sd = np.zeros(X_arr.shape[1], dtype=np.float64)
    for j in range(X_arr.shape[1]):
        if n_ok[j] >= min_finite_train:
            vals = X_tr[finite_tr[:, j], j]
            mu[j] = float(np.mean(vals))
            sd[j] = float(np.std(vals))
    keep = (n_ok >= min_finite_train) & (sd > min_std)
    Z = np.empty((X_arr.shape[0], int(keep.sum())), dtype=np.float64)
    k = 0
    for j in np.flatnonzero(keep):
        col = X_arr[:, j]
        filled = np.where(np.isfinite(col), col, mu[j])
        z = (filled - mu[j]) / sd[j]
        if clip is not None:
            z = np.clip(z, -clip, clip)
        Z[:, k] = z
        k += 1
    return Z, keep, mu[keep], sd[keep]


@dataclass(frozen=True)
class FeatureView:
    """Immutable clean feature view with column names and provenance metadata."""

    name: str
    values: np.ndarray
    columns: tuple[str, ...]
    is_biological: bool = True
    is_degradation_view: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError(f"View {self.name!r} must be 2D, got {self.values.shape}")
        if self.values.shape[1] != len(self.columns):
            raise ValueError(
                f"View {self.name!r} width mismatch: {self.values.shape[1]} != {len(self.columns)}"
            )
        if self.is_biological:
            assert_no_proxies(
                self.columns,
                allow_pseudo=self.is_degradation_view,
                context=f"FeatureView('{self.name}')",
            )


@dataclass(frozen=True)
class CleanPanel:
    """Frozen, zero-confound vertebrate chemoreceptor & anatomy panel (n=2,209)."""

    species: np.ndarray
    species_to_idx: Mapping[str, int]
    meta: Mapping[str, np.ndarray]
    anatomy: Mapping[str, Mapping[str, np.ndarray]]
    ecology_traits: Mapping[str, np.ndarray]

    # Core required clean views
    family_counts: FeatureView
    family_counts_7tm: FeatureView
    family_counts_raw_int: FeatureView
    family_shares_clr: FeatureView
    subfamily_diversity: FeatureView
    summary_clean: FeatureView
    subfamily_7tm: FeatureView
    subfamily_7tm_counts: FeatureView
    subfamily_7tm_olr: FeatureView
    pseudo_frac: FeatureView
    sequence_clean: FeatureView | None
    sequence_clean_olr: FeatureView | None
    confound_controls: FeatureView
    C_full: np.ndarray

    # Stripping audit metadata
    audit: Mapping[str, object]

    @property
    def n_species(self) -> int:
        return int(len(self.species))

    @property
    def views(self) -> dict[str, FeatureView]:
        out: dict[str, FeatureView] = {
            "family_counts": self.family_counts,
            "family_counts_7tm": self.family_counts_7tm,
            "family_counts_raw_int": self.family_counts_raw_int,
            "family_shares_clr": self.family_shares_clr,
            "subfamily_diversity": self.subfamily_diversity,
            "summary_clean": self.summary_clean,
            "subfamily_7tm": self.subfamily_7tm,
            "subfamily_7tm_counts": self.subfamily_7tm_counts,
            "subfamily_7tm_olr": self.subfamily_7tm_olr,
            "pseudo_frac": self.pseudo_frac,
            "confound_controls": self.confound_controls,
        }
        if self.sequence_clean is not None:
            out["sequence_clean"] = self.sequence_clean
        if self.sequence_clean_olr is not None:
            out["sequence_clean_olr"] = self.sequence_clean_olr
        return out

    def get_feature_matrix(
        self,
        view_names: Sequence[str],
        *,
        allow_pseudo: bool = False,
        deduplicate: bool = True,
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        """Assemble a clean biological predictor matrix from one or more allowlisted views.

        Raises ValueError if ``confound_controls`` is requested, and raises
        AssertionError if ``pseudo_frac`` is requested without ``allow_pseudo=True``
        or if any denylisted proxy substring is present.
        """
        if not view_names:
            raise ValueError("view_names must contain at least one clean view name.")
        all_views = self.views
        mats: list[np.ndarray] = []
        cols: list[str] = []
        seen: set[str] = set()
        for vn in view_names:
            if vn == "confound_controls":
                raise ValueError(
                    "FORBIDDEN: 'confound_controls' cannot be included in biological "
                    "predictor matrices. Access panel.confound_controls only for "
                    "covariate sensitivity or BUSCO quality gating."
                )
            if vn not in all_views:
                raise KeyError(f"Unknown feature view: {vn!r}")
            view = all_views[vn]
            if not view.is_biological:
                raise ValueError(f"View {vn!r} is not an allowlisted biological view.")
            if view.is_degradation_view and not allow_pseudo:
                raise AssertionError(
                    f"View {vn!r} is a biological degradation (pseudogene) view and "
                    "must be evaluated separately with allow_pseudo=True and "
                    "genome_size covariate control."
                )
            keep_j = []
            for j, cname in enumerate(view.columns):
                if deduplicate and cname in seen:
                    continue
                seen.add(cname)
                keep_j.append(j)
                cols.append(cname)
            if keep_j:
                mats.append(view.values[:, keep_j].astype(np.float64, copy=False))
        X = np.hstack(mats) if mats else np.empty((self.n_species, 0), dtype=np.float64)
        assert_no_proxies(
            cols,
            allow_pseudo=allow_pseudo,
            context=f"get_feature_matrix({list(view_names)})",
        )
        return X, tuple(cols)

    def get_confound_column(self, name: str) -> np.ndarray:
        """Retrieve a single confound/covariate control vector (e.g. 'busco_quality', 'log10_genome_size')."""
        try:
            j = self.confound_controls.columns.index(name)
        except ValueError as exc:
            raise KeyError(
                f"Unknown confound control {name!r}; available: {self.confound_controls.columns}"
            ) from exc
        return self.confound_controls.values[:, j].copy()

    def quality_mask(
        self,
        *,
        min_busco: float = 0.85,
        require_in_tree: bool = True,
    ) -> np.ndarray:
        """Boolean mask for quality-gated analyses (default: BUSCO >= 0.85 and in_tree)."""
        mask = self.get_confound_column("busco_quality") >= float(min_busco)
        if require_in_tree:
            mask &= self.meta["in_tree"]
        return mask

    def assert_flagship_quality(
        self,
        species_list: Iterable[str],
        *,
        min_busco: float = 0.85,
        require_in_tree: bool = True,
    ) -> dict[str, dict[str, object]]:
        """Hard gate enforcing BUSCO >= min_busco (and tree placement) for EVERY
        species highlighted as a flagship exemplar in a main figure.
        """
        busco = self.get_confound_column("busco_quality")
        in_tree = self.meta["in_tree"]
        report: dict[str, dict[str, object]] = {}
        failures: list[str] = []
        for sp in species_list:
            if sp not in self.species_to_idx:
                failures.append(f"{sp} (NOT IN PANEL)")
                continue
            i = self.species_to_idx[sp]
            q = float(busco[i])
            tr = bool(in_tree[i])
            report[sp] = {
                "busco_quality": q,
                "in_tree": tr,
                "assembly_level": str(self.meta["assembly_level"][i]),
                "order_ncbi": str(self.meta["order_ncbi"][i]),
            }
            if q < min_busco:
                failures.append(f"{sp} (BUSCO={q:.3f} < {min_busco:.2f})")
            elif require_in_tree and not tr:
                failures.append(f"{sp} (not placed in vertebrate consensus tree)")
        if failures:
            raise AssertionError(
                "FLAGSHIP EXEMPLAR QUALITY GATE FAILED: " + "; ".join(failures)
            )
        return report

    def get_tree_submatrix(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        require_in_tree: bool = True,
    ) -> np.ndarray:
        """Return verified symmetric unit-diagonal PSD phylogenetic correlation submatrix."""
        idx = np.asarray(indices, dtype=int)
        if require_in_tree:
            missing = idx[~self.meta["in_tree"][idx]]
            if len(missing) > 0:
                sp_miss = [str(self.species[i]) for i in missing[:5]]
                raise AssertionError(
                    f"PHYLOGENY GATE: {len(missing)} species not in 1,987-tip tree: {sp_miss}"
                )
        C_sub = self.C_full[np.ix_(idx, idx)].astype(np.float64, copy=True)
        C_sub = 0.5 * (C_sub + C_sub.T)
        assert np.allclose(np.diag(C_sub), 1.0, atol=1e-6), "Diagonal of C_sub must be 1."
        assert np.isfinite(C_sub).all(), "Non-finite entries in C_sub."
        return C_sub

    def species_indices(self, species_list: Sequence[str]) -> np.ndarray:
        """Map species names to integer panel indices, raising KeyError on any miss."""
        out = []
        for sp in species_list:
            if sp not in self.species_to_idx:
                raise KeyError(f"Species not found in 2,209-species panel: {sp!r}")
            out.append(self.species_to_idx[sp])
        return np.asarray(out, dtype=int)


def _classify_b_cols(b_cols: Sequence[str]) -> dict[str, list[int]]:
    """Exhaustively partition all 528 raw genomic columns in arrays.npz."""
    groups: dict[str, list[int]] = {
        "subfamily_7tm": [],
        "complete7tm_totals": [],
        "complete_totals": [],
        "stripped_ambiguous": [],
        "stripped_edge": [],
        "stripped_truncated": [],
        "stripped_completeno7tm": [],
        "excluded_pseudogene": [],
    }
    for i, c in enumerate(b_cols):
        if c.startswith("number.Complete7tm_"):
            if c.endswith("_Total"):
                groups["complete7tm_totals"].append(i)
            else:
                groups["subfamily_7tm"].append(i)
        elif c.startswith("number.Complete_"):
            assert c.endswith("_Total"), f"Unexpected Complete column: {c}"
            groups["complete_totals"].append(i)
        elif c.startswith("number.Ambiguous_"):
            groups["stripped_ambiguous"].append(i)
        elif c.startswith("number.Edge_"):
            groups["stripped_edge"].append(i)
        elif c.startswith("number.Truncated_"):
            groups["stripped_truncated"].append(i)
        elif c.startswith("number.Completeno7tm_"):
            groups["stripped_completeno7tm"].append(i)
        elif c.startswith("number.Pseudogene_"):
            groups["excluded_pseudogene"].append(i)
        else:
            raise AssertionError(f"Unclassified raw b_cols entry: {c!r}")

    total_accounted = sum(len(v) for v in groups.values())
    assert total_accounted == len(b_cols) == 528, (
        f"Expected exhaustive partition of 528 b_cols, got {total_accounted}"
    )
    assert len(groups["subfamily_7tm"]) == 91
    assert len(groups["complete7tm_totals"]) == 6
    assert len(groups["complete_totals"]) == 6
    assert len(groups["stripped_ambiguous"]) == 75
    assert len(groups["stripped_edge"]) == 85
    assert len(groups["stripped_truncated"]) == 88
    assert len(groups["stripped_completeno7tm"]) == 84
    assert len(groups["excluded_pseudogene"]) == 93
    return groups


def _classify_summary_cols(summary_cols: Sequence[str]) -> dict[str, list[int]]:
    """Exhaustively partition all 76 summary_X columns in arrays.npz."""
    fam_set = set(FAMILY_COUNT_COLS)
    clr_set = set(SUMMARY_SHARE_CLR_COLS)
    div_set = set(SUBFAMILY_DIVERSITY_COLS)
    pf_set = set(PSEUDO_FRAC_COLS)
    pr_set = set(PSEUDO_RAW_EXCLUDED_SUMMARY_COLS)

    groups: dict[str, list[int]] = {
        "family_counts": [],
        "summary_share_clr": [],
        "subfamily_diversity": [],
        "pseudo_frac": [],
        "pseudo_raw_excluded": [],
        "stripped_proxies": [],
    }
    for i, c in enumerate(summary_cols):
        if c in fam_set:
            groups["family_counts"].append(i)
        elif c in clr_set:
            groups["summary_share_clr"].append(i)
        elif c in div_set:
            groups["subfamily_diversity"].append(i)
        elif c in pf_set:
            groups["pseudo_frac"].append(i)
        elif c in pr_set:
            groups["pseudo_raw_excluded"].append(i)
        else:
            # Must match a denylisted proxy token!
            low = c.lower()
            assert any(tok in low for tok in PROXY_DENYLIST_SUBSTRINGS), (
                f"Unclassified non-proxy summary column: {c!r}"
            )
            groups["stripped_proxies"].append(i)

    total_accounted = sum(len(v) for v in groups.values())
    assert total_accounted == len(summary_cols) == 76, (
        f"Expected exhaustive partition of 76 summary_cols, got {total_accounted}"
    )
    assert len(groups["family_counts"]) == 8
    assert len(groups["summary_share_clr"]) == 7
    assert len(groups["subfamily_diversity"]) == 15
    assert len(groups["pseudo_frac"]) == 7
    assert len(groups["pseudo_raw_excluded"]) == 7
    assert len(groups["stripped_proxies"]) == 32
    return groups


def _parse_float(val: str) -> float:
    return np.nan if val == "" else float(val)


def load_clean_panel(
    root: str | Path = DEFAULT_ROOT,
    *,
    include_sequence: bool = True,
    verify_checksums: bool = True,
) -> CleanPanel:
    """Load the vertebrate chemoreceptor panel with zero-confound hard assertions."""
    base = Path(root).resolve()
    csv_path = base / "data/inputs/vertebrate_panel.csv"
    npz_path = base / "data/inputs/arrays.npz"
    seq_path = base / "data/inputs/seq_features.csv"

    if verify_checksums:
        for rel, path in [
            ("data/inputs/vertebrate_panel.csv", csv_path),
            ("data/inputs/arrays.npz", npz_path),
        ]:
            digest = _sha256_file(path)
            assert digest == EXPECTED_SHA256[rel], (
                f"SHA-256 mismatch for {rel}: got {digest}, expected {EXPECTED_SHA256[rel]}"
            )
        if include_sequence:
            digest = _sha256_file(seq_path)
            assert digest == EXPECTED_SHA256["data/inputs/seq_features.csv"], (
                f"SHA-256 mismatch for sequence features.csv: {digest}"
            )

    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    assert n == 2209, f"Expected 2,209 species in vertebrate_panel.csv, got {n}"

    arr = np.load(npz_path, allow_pickle=False)
    sp_npz = np.asarray([str(x) for x in arr["species"]], dtype=object)
    sp_csv = np.asarray([r["species"] for r in rows], dtype=object)
    assert np.array_equal(sp_csv, sp_npz), "Species ordering mismatch between CSV and NPZ."
    species = sp_csv.astype(str)
    species_to_idx = {sp: i for i, sp in enumerate(species)}
    assert len(species_to_idx) == n, "Duplicate species detected."

    b_cols = [str(c) for c in arr["b_cols"]]
    summary_cols = [str(c) for c in arr["summary_cols"]]
    raw_log1p = arr["raw_log1p"].astype(np.float64)
    summary_X = arr["summary_X"].astype(np.float64)
    C_full = arr["C_full"].astype(np.float64)

    # Exhaustive audit of source columns BEFORE constructing views
    b_part = _classify_b_cols(b_cols)
    s_part = _classify_summary_cols(summary_cols)
    s_idx = {c: i for i, c in enumerate(summary_cols)}
    b_idx = {c: i for i, c in enumerate(b_cols)}

    # Metadata & anatomy & ecology targets
    meta: dict[str, np.ndarray] = {
        "class": np.asarray([r["class"] for r in rows], dtype=str),
        "order_ncbi": np.asarray([r["order_ncbi"] for r in rows], dtype=str),
        "genus": np.asarray([r["genus"] for r in rows], dtype=str),
        "order_group": np.asarray([r["order_group"] for r in rows], dtype=str),
        "assembly_level": np.asarray([r["assembly_level"] for r in rows], dtype=str),
        "assembly_accession": np.asarray([r["assembly_accession"] for r in rows], dtype=str),
        "fold": np.asarray([int(r["fold"]) for r in rows], dtype=np.int64),
        "split": np.asarray([r["split"] for r in rows], dtype=str),
        "in_tree": np.asarray([r["in_tree"] == "True" for r in rows], dtype=bool),
    }
    assert int(meta["in_tree"].sum()) == 1987

    anatomy: dict[str, dict[str, np.ndarray]] = {}
    for task in ANATOMY_TASKS:
        y = np.asarray([_parse_float(r[f"y_{task}"]) for r in rows], dtype=np.float64)
        x = np.asarray([_parse_float(r[f"x_{task}"]) for r in rows], dtype=np.float64)
        mask = np.isfinite(y)
        anatomy[task] = {"y": y, "x": x, "mask": mask}

    ecology_traits: dict[str, np.ndarray] = {}
    for tr in ECOLOGY_TRAITS:
        if tr in ("T6_fish_depth", "T7_body_mass", "T8_longevity"):
            ecology_traits[tr] = np.asarray([_parse_float(r[tr]) for r in rows], dtype=np.float64)
        else:
            ecology_traits[tr] = np.asarray([int(r[tr]) for r in rows], dtype=np.int64)

    # Verify phylogenetic covariance matrix integrity
    assert C_full.shape == (n, n)
    assert np.allclose(C_full, C_full.T, atol=1e-7), "C_full must be symmetric."
    assert np.allclose(np.diag(C_full), 1.0, atol=1e-7), "C_full diagonal must be 1."
    assert np.isfinite(C_full).all() and C_full.min() >= -1e-7 and C_full.max() <= 1.0 + 1e-7
    C_full = np.clip(0.5 * (C_full + C_full.T), 0.0, 1.0)
    np.fill_diagonal(C_full, 1.0)

    # 1. family_counts (8 clean log1p complete counts + exact raw int counts + 7tm-only sensitivity)
    fam_int = np.column_stack(
        [np.asarray([int(r[k]) for r in rows], dtype=np.int64) for k in (*FAMILIES, "OLR", "TR")]
    )
    assert np.array_equal(fam_int[:, :4].sum(axis=1), fam_int[:, 6]), "OLR != OR+TAAR+V1R+V2R"
    assert np.array_equal(fam_int[:, 4:6].sum(axis=1), fam_int[:, 7]), "TR != T1R+T2R"
    fam_counts_mat = np.column_stack([summary_X[:, s_idx[c]] for c in FAMILY_COUNT_COLS])
    assert np.allclose(fam_counts_mat, np.log1p(fam_int.astype(np.float64)), atol=1e-5)

    family_counts = FeatureView(
        name="family_counts",
        values=fam_counts_mat,
        columns=FAMILY_COUNT_COLS,
        description="Log1p complete chemoreceptor family counts (6 families + OLR + TR).",
    )
    family_counts_raw_int = FeatureView(
        name="family_counts_raw_int",
        values=fam_int.astype(np.float64),
        columns=("OR", "TAAR", "V1R", "V2R", "T1R", "T2R", "OLR", "TR"),
        description="Exact integer complete chemoreceptor family counts.",
    )

    c7_fam_int = np.column_stack(
        [
            np.rint(np.expm1(raw_log1p[:, b_idx[f"number.Complete7tm_{fam}_Total"]])).astype(np.int64)
            for fam in FAMILIES
        ]
    )
    c7_olr = c7_fam_int[:, :4].sum(axis=1, keepdims=True)
    c7_tr = c7_fam_int[:, 4:6].sum(axis=1, keepdims=True)
    c7_all = np.hstack([c7_fam_int, c7_olr, c7_tr])
    family_counts_7tm = FeatureView(
        name="family_counts_7tm",
        values=np.log1p(c7_all.astype(np.float64)),
        columns=(
            "log1p_complete7tm_OR",
            "log1p_complete7tm_TAAR",
            "log1p_complete7tm_V1R",
            "log1p_complete7tm_V2R",
            "log1p_complete7tm_T1R",
            "log1p_complete7tm_T2R",
            "log1p_OLR_complete7tm",
            "log1p_TR_complete7tm",
        ),
        description="Strict 7TM-intact log1p family counts (excludes Completeno7tm).",
    )

    # 2. family_shares_clr (7 from summary_X + 5 clean Dirichlet shares & OR log-odds = 12)
    or_c, taar_c, v1r_c, v2r_c = [fam_int[:, j].astype(np.float64) for j in range(4)]
    olr_c = fam_int[:, 6].astype(np.float64)
    denom4 = olr_c + 2.0
    shares4 = np.column_stack(
        [
            (or_c + 0.5) / denom4,
            (taar_c + 0.5) / denom4,
            (v1r_c + 0.5) / denom4,
            (v2r_c + 0.5) / denom4,
        ]
    )
    assert np.allclose(shares4.sum(axis=1), 1.0, atol=1e-12)
    log_odds_or = np.log((or_c + 0.5) / (olr_c - or_c + 0.5))[:, None]
    sum_clr_mat = np.column_stack([summary_X[:, s_idx[c]] for c in SUMMARY_SHARE_CLR_COLS])
    family_shares_clr = FeatureView(
        name="family_shares_clr",
        values=np.hstack([sum_clr_mat, shares4, log_odds_or]),
        columns=SUMMARY_SHARE_CLR_COLS + DERIVED_SHARE_CLR_COLS,
        description=(
            "Clean compositional OLR family shares (CLR + Dirichlet shares + OR log-odds) "
            "and Complete7tm airborne vs aquatic OR class partitioning."
        ),
    )

    # 3. subfamily_diversity (15 clean Complete7tm entropy / effective number / active counts)
    subfamily_diversity = FeatureView(
        name="subfamily_diversity",
        values=np.column_stack([summary_X[:, s_idx[c]] for c in SUBFAMILY_DIVERSITY_COLS]),
        columns=SUBFAMILY_DIVERSITY_COLS,
        description="Shannon entropy, log1p effective number, and log1p active Complete7tm subfamilies.",
    )

    # 4. summary_clean (30 exact clean intact summaries from the original 76 summary_X)
    summary_clean_cols = FAMILY_COUNT_COLS + SUMMARY_SHARE_CLR_COLS + SUBFAMILY_DIVERSITY_COLS
    summary_clean = FeatureView(
        name="summary_clean",
        values=np.column_stack([summary_X[:, s_idx[c]] for c in summary_clean_cols]),
        columns=summary_clean_cols,
        description="Exact 30 clean intact biological summary features retained from summary_X (76 -> 30).",
    )

    # 5. subfamily_7tm (91 Complete7tm subfamilies ONLY; 67 OLR-only subset also exposed)
    sub7_idx = b_part["subfamily_7tm"]
    sub7_cols = tuple(b_cols[i] for i in sub7_idx)
    sub7_log1p = raw_log1p[:, sub7_idx].copy()
    sub7_int = np.rint(np.expm1(sub7_log1p)).astype(np.int64)
    assert sub7_int.min() >= 0
    subfamily_7tm = FeatureView(
        name="subfamily_7tm",
        values=sub7_log1p,
        columns=sub7_cols,
        description="Log1p counts of the 91 Complete7tm intact chemoreceptor subfamilies (528 -> 91).",
    )
    subfamily_7tm_counts = FeatureView(
        name="subfamily_7tm_counts",
        values=sub7_int.astype(np.float64),
        columns=sub7_cols,
        description="Exact non-negative integer counts of the 91 Complete7tm intact subfamilies.",
    )

    olr_sub_pos = [
        j
        for j, c in enumerate(sub7_cols)
        if any(c.startswith(f"number.Complete7tm_{fam}_") for fam in OLR_FAMILIES)
    ]
    assert len(olr_sub_pos) == 67, f"Expected 67 OLR Complete7tm subfamilies, got {len(olr_sub_pos)}"
    subfamily_7tm_olr = FeatureView(
        name="subfamily_7tm_olr",
        values=sub7_log1p[:, olr_sub_pos].copy(),
        columns=tuple(sub7_cols[j] for j in olr_sub_pos),
        description="Log1p counts of the 67 Complete7tm intact olfactory (OR/TAAR/V1R/V2R) subfamilies.",
    )

    # 6. pseudo_frac (7 family pseudogene fractions, kept separate from intact views)
    pseudo_frac = FeatureView(
        name="pseudo_frac",
        values=np.column_stack([summary_X[:, s_idx[c]] for c in PSEUDO_FRAC_COLS]),
        columns=PSEUDO_FRAC_COLS,
        is_biological=True,
        is_degradation_view=True,
        description=(
            "Separate biological degradation view: pseudogene fractions pseudo/(complete+pseudo+1). "
            "Must ONLY be tested as an explicit ablation WITH genome_size covariate control."
        ),
    )

    # 7. sequence_clean (30 verified MAFFT amino-acid diversity features; NaN preserved!)
    sequence_clean: FeatureView | None = None
    sequence_clean_olr: FeatureView | None = None
    if include_sequence:
        with seq_path.open("r", newline="") as f:
            srows = list(csv.DictReader(f))
        assert len(srows) == n
        assert [r["species"] for r in srows] == species.tolist(), "Sequence CSV species mismatch."
        seq_cols = tuple(c for c in srows[0].keys() if c != "species")
        assert len(seq_cols) == 30
        seq_mat = np.empty((n, len(seq_cols)), dtype=np.float64)
        for i, r in enumerate(srows):
            for j, c in enumerate(seq_cols):
                seq_mat[i, j] = _parse_float(r[c])
        sequence_clean = FeatureView(
            name="sequence_clean",
            values=seq_mat,
            columns=seq_cols,
            description=(
                "30 verified MAFFT amino-acid diversity metrics (5 metrics x 6 families). "
                "NaN preserved for strict train-fold-only imputation."
            ),
        )
        olr_seq_j = [
            j for j, c in enumerate(seq_cols) if c.split("_", 1)[0] in OLR_FAMILIES
        ]
        assert len(olr_seq_j) == 20
        sequence_clean_olr = FeatureView(
            name="sequence_clean_olr",
            values=seq_mat[:, olr_seq_j].copy(),
            columns=tuple(seq_cols[j] for j in olr_seq_j),
            description="20 verified MAFFT amino-acid diversity metrics for OLR families only.",
        )

    # 8. confound_controls (kept separate from biological predictor matrices)
    olr_frag = np.column_stack(
        [summary_X[:, s_idx[f"fragment_frac_{fam}"]] for fam in OLR_FAMILIES]
    )
    mean_olr_frag = olr_frag.mean(axis=1)
    confound_mat = np.column_stack(
        [
            summary_X[:, s_idx["busco_quality"]],
            summary_X[:, s_idx["log10_genome_size"]],
            summary_X[:, s_idx["asm_chromosome"]],
            summary_X[:, s_idx["asm_scaffold"]],
            summary_X[:, s_idx["asm_contig"]],
            mean_olr_frag,
        ]
    )
    confound_controls = FeatureView(
        name="confound_controls",
        values=confound_mat,
        columns=CONFOUND_CONTROL_COLS,
        is_biological=False,
        is_degradation_view=False,
        description=(
            "Confound and quality-control covariates ONLY (BUSCO, genome size, assembly level, "
            "diagnostic OLR fragment fraction). Strictly blocked from biological predictor matrices."
        ),
    )

    # Feature summary
    audit: dict[str, object] = {
        "n_species": n,
        "n_in_tree": int(meta["in_tree"].sum()),
        "n_busco_ge_80": int((confound_mat[:, 0] >= 0.80).sum()),
        "n_busco_ge_85": int((confound_mat[:, 0] >= 0.85).sum()),
        "n_busco_ge_90": int((confound_mat[:, 0] >= 0.90).sum()),
        "raw_subfamily_cols_total": 528,
        "raw_stripped_proxies": {
            "Ambiguous": len(b_part["stripped_ambiguous"]),
            "Edge": len(b_part["stripped_edge"]),
            "Truncated": len(b_part["stripped_truncated"]),
            "Completeno7tm": len(b_part["stripped_completeno7tm"]),
            "total_stripped_proxies": (
                len(b_part["stripped_ambiguous"])
                + len(b_part["stripped_edge"])
                + len(b_part["stripped_truncated"])
                + len(b_part["stripped_completeno7tm"])
            ),
        },
        "raw_excluded_pseudogene_cols": len(b_part["excluded_pseudogene"]),
        "raw_redundant_family_totals": (
            len(b_part["complete_totals"]) + len(b_part["complete7tm_totals"])
        ),
        "subfamily_7tm_retained": len(b_part["subfamily_7tm"]),
        "subfamily_7tm_olr_retained": len(olr_sub_pos),
        "summary_cols_total": 76,
        "summary_stripped_proxies_total": len(s_part["stripped_proxies"]),
        "summary_stripped_proxy_names": [summary_cols[i] for i in s_part["stripped_proxies"]],
        "summary_excluded_raw_pseudo": len(s_part["pseudo_raw_excluded"]),
        "pseudo_frac_isolated": len(s_part["pseudo_frac"]),
        "summary_clean_retained": len(summary_clean_cols),
        "intact_tabular_nonredundant": len(summary_clean_cols) + len(sub7_cols),
        "intact_with_derived_shares": (
            len(summary_clean_cols) + len(DERIVED_SHARE_CLR_COLS) + len(sub7_cols)
        ),
        "sequence_clean_cols": 30 if include_sequence else 0,
        "total_source_cols": 604,
        "total_excluded_proxies": 364,
        "proxies_in_biological_views": 0,
    }

    return CleanPanel(
        species=species,
        species_to_idx=species_to_idx,
        meta=meta,
        anatomy=anatomy,
        ecology_traits=ecology_traits,
        family_counts=family_counts,
        family_counts_7tm=family_counts_7tm,
        family_counts_raw_int=family_counts_raw_int,
        family_shares_clr=family_shares_clr,
        subfamily_diversity=subfamily_diversity,
        summary_clean=summary_clean,
        subfamily_7tm=subfamily_7tm,
        subfamily_7tm_counts=subfamily_7tm_counts,
        subfamily_7tm_olr=subfamily_7tm_olr,
        pseudo_frac=pseudo_frac,
        sequence_clean=sequence_clean,
        sequence_clean_olr=sequence_clean_olr,
        confound_controls=confound_controls,
        C_full=C_full,
        audit=audit,
    )


def _run_self_tests() -> None:
    """Self-test for intact feature views and proxy/split checks."""
    panel = load_clean_panel(verify_checksums=True, include_sequence=True)

    # 1. Check all biological views exclude proxy columns
    for vname in (
        "family_counts",
        "family_counts_7tm",
        "family_shares_clr",
        "subfamily_diversity",
        "summary_clean",
        "subfamily_7tm",
        "subfamily_7tm_olr",
        "sequence_clean",
        "sequence_clean_olr",
    ):
        X, cols = panel.get_feature_matrix([vname])
        assert X.shape[0] == 2209 and len(cols) == X.shape[1]
        assert_no_proxies(cols, allow_pseudo=False, context=vname)

    # 2. Verify combined non-redundant intact tabular view (30 + 91 = 121; +5 shares = 126)
    X_comb, cols_comb = panel.get_feature_matrix(
        ["family_counts", "family_shares_clr", "subfamily_diversity", "subfamily_7tm"]
    )
    assert X_comb.shape == (2209, 126), f"Unexpected combined shape: {X_comb.shape}"

    # 3. Verify confound_controls CANNOT enter biological predictor matrix
    try:
        panel.get_feature_matrix(["family_counts", "confound_controls"])
        raise RuntimeError("confound_controls should have been blocked!")
    except ValueError:
        pass

    # 4. Verify pseudo_frac is blocked by default and allowed only via explicit opt-in
    try:
        panel.get_feature_matrix(["family_counts", "pseudo_frac"])
        raise RuntimeError("pseudo_frac should require allow_pseudo=True!")
    except AssertionError:
        pass
    Xp, cp = panel.get_feature_matrix(["family_counts", "pseudo_frac"], allow_pseudo=True)
    assert Xp.shape == (2209, 15) and len(cp) == 15

    # 5. Check that proxy columns are rejected if passed to biological views
    for bad_col in (
        "log1p_edge_OR",
        "log1p_trunc_V2R",
        "fragment_frac_T1R",
        "intact7tm_frac_OR",
        "number.Truncated_OR_alpha",
        "number.Edge_V1R_Total",
        "number.Ambiguous_TAAR_Total",
        "number.Completeno7tm_OR_gamma",
        "log1p_OLR_all_loci",
        "log10_genome_size",
        "busco_quality",
        "olr_per_gb",
        "asm_chromosome",
    ):
        try:
            assert_no_proxies([bad_col], allow_pseudo=True)
            raise RuntimeError(f"Failed to reject forbidden proxy column {bad_col!r}")
        except AssertionError:
            pass

    # 6. Check species quality filter rejects low-BUSCO assemblies and passes high-BUSCO ones
    passed = panel.assert_flagship_quality(
        [
            "Protopterus_annectens",
            "Daubentonia_madagascariensis",
            "Dasypus_novemcinctus",
            "Macaca_mulatta",
            "Callithrix_jacchus",
        ],
        min_busco=0.85,
    )
    assert all(v["busco_quality"] >= 0.90 for v in passed.values())

    for low_busco_sp in (
        "Orycteropus_afer",
        "Cervus_capreolus",
        "Craseonycteris_thonglongyai",
        "Leptonychotes_weddellii",
        "Leucoraja_erinacea",
    ):
        try:
            panel.assert_flagship_quality([low_busco_sp], min_busco=0.85)
            raise RuntimeError(f"Flagship gate failed to reject {low_busco_sp}")
        except AssertionError:
            pass

    # 7. Check split overlap and observed-only provenance checks
    try:
        assert_no_split_leakage([0, 1], [2, 3], group_labels=["A", "B", "B", "C"], group_name="order")
        raise RuntimeError("Failed to reject overlapping group split")
    except AssertionError:
        pass
    try:
        assert_observed_only("imputed_atlas")
        raise RuntimeError("Failed to reject imputed atlas regression")
    except AssertionError:
        pass

    # 8. Verify train-only standardization handles NaNs without test leakage
    X_seq = panel.sequence_clean.values
    Z_seq, keep, _, _ = standardize_train_only(X_seq, np.arange(500), clip=3.5)
    assert np.isfinite(Z_seq).all() and Z_seq.shape[1] == int(keep.sum()) == 30

    import json
    print("Feature panel checks passed.")
    print(json.dumps(panel.audit, indent=2))


if __name__ == "__main__":
    _run_self_tests()
