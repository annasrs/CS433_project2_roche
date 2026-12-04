suppressPackageStartupMessages({
  library(zellkonverter)
  library(SingleCellExperiment)
  library(splatter)
  library(Matrix)
})

# Load dataset
sce <- readH5AD("~/MA1/CS433_project2_roche/data/GSE133344/adata.h5ad")

# Extract raw counts
counts <- assay(sce, "counts")

# Set random seed
set.seed(123)

# Select a subset of genes and cells
gene_idx <- sample(seq_len(nrow(counts)), 5000)
cell_idx <- sample(seq_len(ncol(counts)), 2000)

# Extract subset and convert to dense matrix
counts_sub <- as.matrix(counts[gene_idx, cell_idx])

# Estimate Splatter parameters
params <- splatEstimate(counts_sub)

# Set simulation dimensions to match subset
params <- setParams(
  params,
  nGenes = 5000,
  batchCells = 2000
)

# Inspect parameters
params

# Simulate data
sim <- splatSimulate(
  params,
  seed = 123
)

# Extract simulated counts
sim_counts <- assay(sim, "counts")

# Check dimensions
dim(sim_counts)

# View simulated SingleCellExperiment
sim

