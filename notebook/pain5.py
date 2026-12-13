import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from roche import data, sbi_plot
    from roche.grn import GRN
    from roche.sbi import SBIPipeline
    from roche.sim import SergioSimulator

    return GRN, SBIPipeline, SergioSimulator, data, sbi_plot


@app.cell
def _(data):
    adata, singles = data.prep_norman2019(n_hvg=100, keep_counts=True)
    adata
    return (adata,)


@app.cell
def _(GRN, adata):
    grn = GRN.from_perturbed_de(adata, show_progress=True)
    adata_ctrl = adata[adata.obs["pert"] == "control"]
    adata_ctrl
    return adata_ctrl, grn


@app.cell
def _(SBIPipeline, SergioSimulator, adata_ctrl, grn):
    sim = SergioSimulator.from_grn(grn, valid_genes=adata_ctrl.var_names, decay=0.8, mr_high=3.0)
    pipe = SBIPipeline(simulator=sim)
    return pipe, sim


@app.cell
def _(adata_ctrl, pipe, sbi_plot):
    theta, x = pipe.run_simulations(n_sims=1000, n_cells=200, cache_path="./.cache/sbi.pt")
    x_obs = pipe.summarize_real(adata_ctrl, layer="counts")

    sbi_plot.plot_prior_coverage(x, x_obs)
    return theta, x, x_obs


@app.cell
def _(pipe, sbi_plot, theta, x):
    result = pipe.fit(
        theta,
        x,
        density_estimator="nsf",
        nn_kwargs={"hidden_features": 32, "num_transforms": 3, "num_bins": 8},
        train_kwargs={"learning_rate": 5e-4, "training_batch_size": 128},
    )
    sbi_plot.plot_training_loss(result)
    return (result,)


@app.cell
def _(result, sbi_plot):
    sbi_plot.plot_param_recovery(result)


@app.cell
def _(result, sbi_plot, x_obs):
    samples = result.sample(x_obs, n_samples=2000)
    print(result.summarize_samples(samples).round(3).to_string(index=False))
    sbi_plot.plot_posterior_pairplot(result, samples)
    return (samples,)


@app.cell
def _(adata_ctrl, pipe, result, samples, sbi_plot, sim):
    real_counts = sim.extract_real_counts(adata_ctrl, layer="counts")
    post_counts = sim.simulate_counts(result.median_params(samples), n_cells=500, seed=10000)
    prior_counts = sim.simulate_counts(pipe.prior.sample((1,))[0].numpy(), n_cells=500, seed=10001)
    sbi_plot.plot_ppc(real_counts, post_counts, prior_counts=prior_counts)


if __name__ == "__main__":
    app.run()
