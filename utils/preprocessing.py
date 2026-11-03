import scanpy as sc
import pandas as pd
import anndata as ad


def subset_adata(adata, ngenes=None, ncells=None):
    """
    Return a subset of an AnnData object.

    Parameters
    ----------
    adata : AnnData
        Input AnnData object.
    ngenes : int or None
        Number of genes to keep (first genes).
    ncells : int or None
        Number of cells to keep (first cells).

    Returns
    -------
    AnnData
        Subsetted AnnData object.
    """

    if ncells is None:
        ncells = adata.n_obs

    if ngenes is None:
        ngenes = adata.n_vars

    return adata[:ncells, :ngenes].copy()