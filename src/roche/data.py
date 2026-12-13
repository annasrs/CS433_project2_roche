import re

from pathlib import Path
from os import PathLike, access, R_OK, W_OK

import anndata as ad
import scanpy as sc
import pandas as pd
import pertpy as pt
# import h5py
# import hdf5plugin
from joblib import Memory


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_PATH: Path = PROJECT_ROOT.joinpath("./data/raw/")

CACHE_PATH = PROJECT_ROOT.joinpath(".cache")
_memory = Memory(CACHE_PATH, verbose=1)


def check_path_exists(
    path: Path | PathLike | str,
    and_is_readable: bool = False,
    and_is_writeable: bool = False,
) -> bool:
    """Check that a path exists and has the requested permissions."""
    path = Path(path)
    return (
        path.exists()
        and (not and_is_readable or access(path, R_OK))
        and (not and_is_writeable or access(path, W_OK))
    )


def load_or_download_norman2019(
    raw: bool = True,
) -> ad.AnnData:
    RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)

    dataset_path = (
        RAW_DATA_PATH.joinpath("norman_2019_raw.h5ad")
        if raw
        else RAW_DATA_PATH.joinpath("norman_2019.h5ad")
    )

    if check_path_exists(dataset_path):
        return ad.read_h5ad(dataset_path)
    else:
        print(f"Dataset has to be downloaded, will be saved to {dataset_path!r}")
        RAW_DATA_PATH.mkdir(parents=True)
        sc.settings.datasetdir = RAW_DATA_PATH
        return pt.data.norman_2019_raw() if raw else pt.data.norman_2019()


@_memory.cache
def prep_norman2019(
    pert_col: str = "pert",
    n_hvg: int = 2000,
    min_cells_per_gene: int = 100,
    target_sum: float | None = 1E4,
    log1p: bool = True,
    keep_counts: bool = False,
) -> tuple[ad.AnnData, list[str]]:
    """Load, normalize, and subset the raw Norman 2019 dataset to a fixed gene panel.

    Swaps the ENSG index for HGNC/locus gene symbols, parses the dual-guide
    identities into canonical (i.e. easier to use) perturbation labels, log1p-
    normalizes counts, and subsets `adata` to the union of all single-gene
    perturbation targets and the top `n_hvg` highly variable genes.

    Args:
        path: Path to the raw Norman 2019 `.h5ad` file.
        pert_col: Column name to create in `adata.obs` for parsed labels.
        n_hvg: Number of highly variable genes to retain alongside perturbed
            regulators.
        min_cells_per_gene: Drop genes expressed in fewer than this many cells
            before HVG selection.
        keep_counts: If `True`, stores a copy of the raw counts in `adata.layers["counts"]`

    Returns:
        A tuple `(adata, singles)` where `adata` is the normalized,
        gene-subsetted `AnnData` object and `singles` is the sorted list of
        single-gene perturbation names present in `adata.var_names`.
    """

    adata = load_or_download_norman2019(raw=True)

    # Swap ENSG index for gene symbols while keeping ENSG as a column.
    adata.var["gene_symbols"] = adata.var["gene_symbols"].astype(str)
    adata.var = (
        adata.var.reset_index()
        .rename(columns={"index": "ENSG", "gene_symbols": "gene"})
        .set_index("gene")
    )
    adata.var_names_make_unique()  # just in case

    # Parse dual-guide strings into 'control', 'GENE', or 'GENE_A+GENE_B'.
    pert_series: list[str | None] = []
    for raw in adata.obs["guide_identity"].astype(str):
        left, sep, right = raw.partition("__")
        left = left.strip()
        right_base: str = re.sub(r"_\d+$", "", right.strip())
        if sep and left != right_base:
            print("Invalid:", raw)
            pert_series.append(None)
            continue
        genes: list[str] = sorted(
            g for g in left.split("_") if not g.startswith("NegCtrl")
        )
        pert_series.append("control" if not genes else "+".join(genes))

    adata.obs.insert(
        loc=0,
        column=pert_col,
        value=pd.Categorical(pert_series),
    )

    # Filter ultra-sparse genes, then library-size and log1p normalize.
    sc.pp.filter_genes(adata, min_cells=min_cells_per_gene)
    if keep_counts:
        adata.layers["counts"] = adata.X.copy() # raw UMI counts for SBI / simulator checks
    # Note: we are working with one cell type, this library-size normalization
    # is probably a good idea, as raw UMI counts vary substantially from cell to
    # cell due to capture efficiency and sequencing depth.
    if target_sum is not None:
        sc.pp.normalize_total(adata, target_sum=target_sum) # pyrefly: ignore
    if log1p:
        sc.pp.log1p(adata)

    # Identify single-gene perturbations that exist in the expression matrix.
    var_set: set[str] = set(adata.var_names)
    singles: list[str] = sorted(
        str(p)
        for p in adata.obs[pert_col].unique()
        if p != "control" and "+" not in str(p) and str(p) in var_set
    )

    # Subset once here so every downstream GRN method sees the same gene panel.
    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg)
    hvgs: list[str] = [str(g) for g in adata.var_names[adata.var["highly_variable"]]]
    panel: list[str] = sorted(set(singles) | set(hvgs))
    adata = adata[:, panel].copy()

    return adata, singles


def load_human_TF_list() -> list[str]:
    filepath = RAW_DATA_PATH.joinpath("allTFs_hg38.txt")
    if not check_path_exists(filepath, and_is_readable=True):
        raise FileNotFoundError(f"Could not find {filepath!r}, download it from the GitHub repository.")
    with open(filepath) as f:
        return [line.rstrip() for line in f.readlines()]
