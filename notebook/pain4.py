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
def _(GRN, data):
    adata, singles = data.prep_norman2019(n_hvg=100, keep_raw=True)
    grn = GRN.from_perturbed_de(adata, max_targets_per_reg=3, show_progress=True)
    adata_ctrl = adata[adata.obs["pert"] == "control"].copy()
    return adata_ctrl, grn


@app.cell
def _(SBIPipeline, SergioSimulator, adata_ctrl, grn):
    sim = SergioSimulator.from_grn(grn, valid_genes=adata_ctrl.var_names)

    # Start with top 10 edges (18 params total) or False (8 params) instead of all edges
    pipe = SBIPipeline(simulator=sim, learn_edge_k=10)
    theta, x = pipe.run_simulations(n_sims=1000, n_cells=120, cache_path="./artifacts/sbi_top10.pt")
    return pipe, sim, theta, x


@app.cell
def _(adata_ctrl, pipe, sbi_plot, x):
    x_obs = pipe.summarize_real(adata_ctrl, layer="counts")

    # 1. Check prior coverage before training
    sbi_plot.plot_prior_coverage(x, x_obs)
    return (x_obs,)


@app.cell
def _(pipe, theta, x):
    # Smaller flow so it doesn't memorize 900 sims in 2 epochs
    result = pipe.fit(
        theta,
        x,
        density_estimator="nsf",
        nn_kwargs={"hidden_features": 32, "num_transforms": 3, "num_bins": 8},
        train_kwargs={"learning_rate": 5e-4, "training_batch_size": 128},
    )
    return (result,)


@app.cell
def _(result, sbi_plot):
    # 3. Diagnostics & posterior predictive check
    sbi_plot.plot_training_loss(result)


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
def _(result, samples, sbi_plot):
    import importlib
    importlib.reload(sbi_plot)
    sbi_plot.plot_edge_k_shifts(result, samples)


@app.cell(expand_output=True)
def _(adata_ctrl, pipe, result, samples, sbi_plot, sim):
    real_counts = sim.extract_real_counts(adata_ctrl, layer="counts")
    post_counts = sim.simulate_counts(result.median_params(samples), n_cells=500, seed=9002)
    prior_counts = sim.simulate_counts(pipe.prior.sample((1,))[0].numpy(), n_cells=500, seed=9001)
    sbi_plot.plot_ppc(real_counts, post_counts, prior_counts=prior_counts)


if __name__ == "__main__":
    app.run()
