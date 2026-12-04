import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import anndata as ad
    import polars as pl

    return ad, pl


@app.cell
def _(ad):
    adata = ad.io.read_h5ad("36122151-f8f8-43a6-8dd5-acd0746586b2.h5ad")
    adata
    return (adata,)


@app.cell
def _(adata, pl):
    obs = pl.DataFrame(adata.obs)
    obs
    return


@app.cell
def _(adata):
    adata.obsm["spatial"]
    return


@app.cell
def _(adata):
    adata.X[0:100, 0:100].toarray()
    return


@app.cell
def _(adata):
    del adata.obsm["X_pca"]
    del adata.obsm["X_umap"]
    return


@app.cell
def _():
    import matplotlib.pyplot as plt

    return (plt,)


@app.cell
def _(adata, plt):
    plt.imshow(adata.uns["spatial"]["MacParland_Catia__C73_A1_VIS"]["images"]["hires"])
    return


@app.cell
def _(adata):
    del adata.uns["spatial"]
    return


@app.cell
def _(adata):
    adata.write_h5ad("out.h5ad", compression="gzip")
    return


if __name__ == "__main__":
    app.run()
