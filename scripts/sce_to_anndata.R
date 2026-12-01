#!/usr/bin/env Rscript

# Load libraries
library(SingleCellExperiment)
library(zellkonverter)
library(HDF5Array)
library(Seurat)
library(SeuratDisk)

args <- commandArgs(trailingOnly=TRUE)
data_dir <- args[1]                
rds_name <- ifelse(length(args) >= 2, args[2], NULL)  
out_dir <- ifelse(length(args) >= 3, args[3], ".")   

if (is.null(rds_name) || rds_name == "") {
  rds_candidates <- list.files(data_dir, pattern="\\.rds$")
  if (length(rds_candidates) == 0) stop("No .rds files found in data_dir")
  rds_name <- rds_candidates[1]
}
rds_path <- file.path(data_dir, rds_name)

# Load object
obj <- readRDS(rds_path)
obj_class <- class(obj)

# Convert if Seurat
if ("Seurat" %in% obj_class) {
  sce <- as.SingleCellExperiment(obj)
} else if ("SingleCellExperiment" %in% obj_class) {
  sce <- obj
} else {
  stop(paste("Unsupported object class:", obj_class))
}

# Sanitize row/col names
if (!is.null(rownames(sce)) && length(rownames(sce)) == 1) {
  rownames(sce) <- make.unique(rep(rownames(sce), nrow(sce)))
}
if (!is.null(colnames(sce)) && length(colnames(sce)) == 1) {
  colnames(sce) <- make.unique(rep(colnames(sce), ncol(sce)))
}

# Write AnnData
writeH5AD(sce, file.path(out_dir, "adata.h5ad"))
