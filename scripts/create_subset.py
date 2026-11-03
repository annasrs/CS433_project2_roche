import sys
from pathlib import Path
import scanpy as sc


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from utils.preprocessing import subset_adata

# Load dataset
adata = sc.read_h5ad("h5ad_files/adata.h5ad")
adata_day35 = sc.read_h5ad("h5ad_files/adata_day35.h5ad")

print("Original dataset:", adata.shape)
print("Original dataset day 35:", adata_day35.shape)

# Create subset
adata_small = subset_adata(
    adata,
    ngenes=2000,
    ncells=5000
)

adata_small_day35 = subset_adata(
    adata_day35,
    ngenes=2000,
    ncells=5000
)

print("Subset:", adata_small.shape)
print("Subset day 35:", adata_small_day35.shape)


# Save subset
adata_small.write_h5ad("data/dryad/adata.h5ad")
adata_small.write_h5ad("data/dryad/adata_day35.h5ad")

print("Subset saved successfully!")