import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import logging
    import sys

    # Re-attach a handler pointing at marimo's active stderr stream
    pkg_logger = logging.getLogger("roche")  # or logging.getLogger() for everything
    pkg_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    )
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.INFO)  # use logging.DEBUG to see dropped regulators & cycle edges
    pkg_logger.propagate = False


@app.cell
def _():
    from roche import data, sbi_plot
    from roche.grn import GRN
    from roche.sbi import SBIPipeline
    from roche.sim import SergioSimulator, SimParams

    return GRN, SBIPipeline, SergioSimulator, SimParams, data, sbi_plot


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
    sim = SergioSimulator.from_grn(grn, valid_genes=adata_ctrl.var_names)
    pipe = SBIPipeline(simulator=sim)
    return pipe, sim


@app.cell
def _(adata_ctrl, pipe, sbi_plot):
    theta, x = pipe.run_simulations(
        n_sims=1000, n_cells=400, cache_path=".cache/sbi.pt", overwrite=True
    )
    x_obs = pipe.summarize_real(adata_ctrl, layer="counts")

    sbi_plot.plot_prior_coverage(x, x_obs)
    return theta, x, x_obs


@app.cell
def _(pipe, sbi_plot, theta, x):
    result = pipe.fit(
        theta,
        x,
    )
    sbi_plot.plot_training_loss(result)
    return (result,)


@app.cell
def _(result, sbi_plot):
    sbi_plot.plot_param_recovery(result)


@app.cell
def _(result, sbi_plot, x_obs):
    samples = result.sample(x_obs, n_samples=2000)
    sbi_plot.plot_posterior_pairplot(result, samples)
    return (samples,)


@app.cell(expand_output=True)
def _(adata_ctrl, pipe, result, samples, sbi_plot, sim):
    def _():
        real_counts = sim.extract_real_counts(adata_ctrl, layer="counts")
        post_counts = sim.simulate_counts(result.median_params(samples), n_cells=500, seed=10000)
        prior_counts = sim.simulate_counts(
            pipe.prior.sample((1,))[0].numpy(), n_cells=500, seed=10003
        )
        return sbi_plot.plot_ppc(real_counts, post_counts, prior_counts=prior_counts)

    _()


@app.cell
def _(SimParams, adata_ctrl, pipe, result, samples, sbi_plot, sim, x_obs):
    def _():
        real_counts = sim.extract_real_counts(adata_ctrl, layer="counts")
        log_probs = result.posterior.log_prob(samples, x=x_obs)
        map_params = SimParams.from_vector(samples[log_probs.argmax()].numpy())
        post_counts = sim.simulate_counts(map_params, n_cells=500, seed=9002)
        prior_counts = sim.simulate_counts(
            pipe.prior.sample((1,))[0].numpy(), n_cells=500, seed=10003
        )
        return sbi_plot.plot_ppc(real_counts, post_counts, prior_counts=prior_counts)

    _()


@app.cell
def _():
    import marimo as mo


if __name__ == "__main__":
    app.run()
