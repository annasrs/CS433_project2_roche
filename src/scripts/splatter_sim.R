# Splatter baseline: estimate Splat parameters from real counts, simulate, write counts.
#
# Usage: Rscript splatter_sim.R <fit_counts.mtx> <n_cells> <out_dir> <seed> [<seed> ...]
#   fit_counts.mtx  raw UMI counts, cells x genes (MatrixMarket), the fit half
#   n_cells         cells to simulate (the held-out half's size)
# Writes, per seed: <out_dir>/sim_<seed>.mtx (cells x genes, Splat's gene order) and
# <out_dir>/gene_mean_<seed>.csv (Splat's per-gene mean, used to match genes to real genes),
# plus <out_dir>/params.txt (the estimated parameters).
# Splatter as published: default splatEstimate() and splatSimulate(), no tuning.

lib <- path.expand("~/R/library")
.libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({
  library(Matrix)
  library(splatter)
})

args <- commandArgs(trailingOnly = TRUE)
fit_file <- args[1]
n_cells <- as.integer(args[2])
out_dir <- args[3]
seeds <- as.integer(args[-(1:3)])
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

counts <- t(as(readMM(fit_file), "CsparseMatrix"))  # splatter wants genes x cells
counts <- as.matrix(counts)
storage.mode(counts) <- "integer"
params <- splatEstimate(counts)
capture.output(print(params), file = file.path(out_dir, "params.txt"))

for (s in seeds) {
  sim <- splatSimulate(params, nGenes = nrow(counts), batchCells = n_cells, seed = s, verbose = FALSE)
  writeMM(t(as(SingleCellExperiment::counts(sim), "CsparseMatrix")), file.path(out_dir, sprintf("sim_%d.mtx", s)))
  write.csv(data.frame(gene_mean = SummarizedExperiment::rowData(sim)$GeneMean),
            file.path(out_dir, sprintf("gene_mean_%d.csv", s)), row.names = FALSE)
}
cat("done\n")
