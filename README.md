# CS433_project2_roche

Use `uv sync --extra cpu` if you don't have a GPU.

Or you can use `uv sync --extra cu130` if you have an NVIDIA GPU.

This project aims to benchmark existing single-cell RNA-seq simulators, such as Splatter, SERGIO, and dyngen, by evaluating how closely their simulated data resemble real experimental datasets by inputting different gene regulatory network. We will systematically compare simulated and real data across key statistical and biological properties, including gene expression distributions, gene–gene correlations, and cell population heterogeneity. The goal is to assess the realism of different simulation frameworks and identify their strengths and limitations in reproducing real single-cell transcriptomic data, by inputing differet gene regulatory neural network structure.
