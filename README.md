# olfaction-g2p

Code, curated comparative tables, and Supplementary Tables for predicting vertebrate olfactory neuroanatomy from intact chemoreceptor gene repertoires and vomeronasal pathway integrity.

All cross-validation splits and simulations use a fixed random seed (`SEED = 20261224`).

## What is in this repo

We start from 2,209 vertebrate genomes (1,987 placed on the consensus time-calibrated tree), keep 121 intact chemoreceptor gene features (30 family summaries and 91 seven-transmembrane subfamilies) plus 30 protein sequence-diversity descriptors, and drop ambiguous, contig-edge, truncated, and non-7TM columns from the predictor set. The code is organized into four analysis modules:

1. **Ecology benchmark and organ scaling (`src/organ_scaling.py`):** Genus-blocked benchmark across eight general ecological and life-history traits (1,829 held-out records, 339 genera, 86 orders), phylogenetic models across five tree-placed olfactory organs (REML-lambda PGLS, phylogenetic ridge/elastic-net, Gaussian process kernels, and two-part hurdle models), and ecological contrasts on measured anatomy.
2. **Cartilaginous fish shifts and shark transfer (`src/aquatic_shifts.py`):** Eleven unbounded and bounded receptor endpoints tested across nine taxonomic/quality subsets (REML/ML-lambda PGLS, pure BM, two-optimum OU, OU-plus-nugget, and `B = 5,000` parametric Monte Carlo nulls), plus cross-clade transfer of ray-finned fish lamellar models to sharks.
3. **Mammalian AOB prediction and 501-mammal atlas (`src/mammalian_aob.py`):** Leave-one-order-out (LOOO) and leave-one-clade-out (LOCO) binary and three-state AOB models using intact V1R/V2R counts and *TRPC2*/*ancV1R* ORF states, Pagel (1994) correlated-evolution tests (`B = 500` parametric Monte Carlo nulls), and the 501-mammal atlas separating 114 anatomically studied species from 387 unexamined species.
4. ***In silico* *Dugong dugon* *TRPC2* analysis (`src/dugong_trpc2.py`):** 22-exon alignment of the gap-free *D. dugon* chromosome 8 locus (`GCA_030035585.1`, `CM057467.1:75,810,000-75,860,000`) against intact *Loxodonta africana* (`GCF_030014295.1`, `XP_064144687.1`) and *Trichechus manatus* (`GCF_000243295.1`, `NW_004444024.1`), plus scoring `s = -1` in the unchanged Sirenia-withheld LOOO model.

## Setup

Python 3.10+ is required.

```bash
git clone https://github.com/aturocks/olfaction-g2p.git
cd olfaction-g2p
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the pipeline

You can run individual stages or the full pipeline via `run_all.py`:

```bash
python run_all.py --step features   # Check input SHA-256 hashes and load the 121 intact features
python run_all.py --step scaling    # 8-trait ecology benchmark, 5-organ scaling, and hurdle models
python run_all.py --step aquatic    # Chondrichthyes phylogenetic shifts and shark transfer
python run_all.py --step aob        # Mammalian binary/3-state AOB, Pagel tests, and 501-mammal atlas
python run_all.py --step dugong     # 22-exon in silico Dugong dugon TRPC2 alignment and scoring
python run_all.py --step verify     # Cross-module consistency checks
python run_all.py --step tables     # Build supplementary_tables/Supplementary_Tables.xlsx and CSVs
python run_all.py --step figures    # Render manuscript figures (Figs. 1-5 and ED Figs. 1-5) into figures/
```

Pre-computed outputs are included under `results/`, so `verify`, `tables`, and `figures` can be run directly without re-running the full cross-validation and Monte Carlo suites.

## Directory structure

```text
olfaction-g2p/
├── run_all.py
├── requirements.txt
├── data/
│   ├── inputs/                 # Chemoreceptor panel, consensus phylogeny, and life-history tables
│   ├── curated/                # Primary-literature anatomical and TRPC2/ancV1R ORF curations
│   └── dugong_trpc2/           # Genomic locus FASTAs and GFF for the Dugong dugon TRPC2 alignment
├── src/
│   ├── features.py             # Intact feature panel loader and split/proxy checks
│   ├── organ_scaling.py        # Ecology benchmark, organ scaling, and hurdle models
│   ├── aquatic_shifts.py       # Chondrichthyes shifts and cross-clade lamellar transfer
│   ├── mammalian_aob.py        # Binary/3-state AOB models, Pagel tests, and 501-mammal atlas
│   ├── dugong_trpc2.py         # In silico Dugong dugon TRPC2 analysis
│   ├── verify.py               # Cross-module consistency checks
│   └── build_tables.py         # Supplementary Tables workbook and CSV builder
├── scripts/
│   ├── style.py                # Shared colors, typography, and layout checks
│   ├── assets/                 # Schematic artwork and Liberation Sans fonts
│   ├── fig1.py .. fig5.py      # Main Figures 1-5
│   └── ed1.py .. ed5.py        # Extended Data Figures 1-5
├── results/
│   ├── scaling/                # Ecology benchmark, organ-scaling models, and leverage diagnostics
│   ├── aquatic/                # Chondrichthyes shift tables, shark transfer, and exemplar pairs
│   └── aob/                    # Binary/3-state AOB benchmarks, Pagel results, Dugong JSON, and 501 atlas
└── supplementary_tables/
    ├── Supplementary_Tables.xlsx
    └── csv/                    # Individual CSV files for Supplementary Tables 1-15
```

## Supplementary Tables

`supplementary_tables/Supplementary_Tables.xlsx` (and the individual files in `supplementary_tables/csv/`) contains all 15 Supplementary Tables:

| Table | Contents |
|---|---|
| **S1** | 121 intact chemoreceptor features, 30 sequence descriptors, isolated controls, and excluded proxy columns |
| **S2** | Genus-blocked 8-trait ecological and life-history cross-validation results (1,829 test records) |
| **S3** | Locked holdout, LOGO, and LOOO organ-scaling and hurdle benchmarks across five anatomical datasets |
| **S4** | Observed-anatomy ecological contrasts (REML-lambda PGLS, within- and between-order) |
| **S5** | 11-endpoint x 9-control Chondrichthyes phylogenetic shift matrix (BM, ML-lambda, OU, OU+nugget, MC) |
| **S6** | Curated cartilaginous fish olfactory anatomy and citations |
| **S7** | Ray-finned fish LOO lamellar models and cross-clade transfer onto six sharks |
| **S8** | Curated mammalian AOB neuroanatomy (n = 118; 114 tree-placed across 20 orders) |
| **S9** | Curated mammalian *TRPC2* (144 verified) and *ancV1R* (140 verified) ORF status (n = 153) |
| **S10** | Matched-OR species contrasts, discordant taxa, and unexamined candidates |
| **S11** | 22-exon *in silico* *Dugong dugon* chr8 *TRPC2* alignment (`GCA_030035585.1`) |
| **S12** | Binary mammalian AOB cross-validation benchmarks (LOOO and LOCO across ten cohorts) |
| **S13** | Three-state AOB architecture (n = 56) and zonation (n = 23, 22, 20) benchmarks |
| **S14** | Pagel (1994) correlated-evolution LRTs (22 hypotheses) and `B = 500` Monte Carlo calibration |
| **S15** | 501-mammal tree-placed AOB atlas (114 studied species and 387 unexamined species) |

## Data sources

Primary chemoreceptor annotations, alignments, and the consensus vertebrate tree come from Policarpo et al. (2024, *Nat. Commun.* 15, 1421; 2022, *BMC Biol.* 20, 195). Quantitative anatomy tables derive from Corfield et al. (2015), Heritage (2014), Christmas et al. (2023), Martinez et al. (2025), and Ferrando et al. (2017, 2019). Ecological and life-history records derive from Policarpo et al. (2024), EltonTraits, and AnAge. Reference genome slices for the *D. dugon* *TRPC2* alignment come from NCBI (`GCA_030035585.1`, `GCF_030014295.1`, `GCF_000243295.1`).

## License

MIT (`LICENSE`).
