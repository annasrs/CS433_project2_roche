suppressPackageStartupMessages({library(zellkonverter)
library(SingleCellExperiment)
library(splatter)})

sce <- readH5AD("~/MA1/CS433_project2_roche/data/norman/perturb_processed.h5ad")
#save.image("my_workspace.RData")

# Extract metadata
cell_meta <- as.data.frame(colData(sce))

# Identify all unique perturbation conditions
unique_conditions <- unique(cell_meta$condition)

# Count cells in each condition
table(cell_meta$condition)

cell_meta$Group <- as.factor(
  match(cell_meta$condition, unique_conditions)
)

# Check the grouping
table(cell_meta$Group)

group_mapping <- data.frame(
  Group = seq_along(unique_conditions),
  condition = unique_conditions
)

params <- splatEstimate(sce)

library(SingleCellExperiment)
library(splatter)
