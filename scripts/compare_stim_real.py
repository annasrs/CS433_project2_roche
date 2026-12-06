#!/usr/bin/env python3
"""
Compare real and simulated/stimulated single-cell expression data with
real-vs-simulated classifiers and diagnostic plots.

Assumptions
-----------
* Rows are cells/samples and columns are genes/features.
* Both files contain expression values, not metadata, unless --metadata-cols
  is used to remove metadata columns from CSV/TSV inputs.
* The classifier asks whether a cell looks REAL or SIMULATED. A high AUC means
  the two datasets are easier to distinguish; an AUC near 0.5 means they are
  harder to distinguish under this particular split and feature representation.

Supported inputs: .csv, .tsv, .txt, .parquet, .npy, .npz, .h5ad
Optional dependencies: anndata (for h5ad), pyarrow (for parquet).

Example
-------
python compare_stim_real.py \
  --real real_control.csv --stim stim_control.csv \
  --run-name sergio_control \
  --output-dir classifier_results \
  --metadata-cols cell_id,batch,condition \
  --transform log1p --normalize-total 10000

For already processed/log-transformed data, use --transform none.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wasserstein_distance
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", required=True, help="Real expression matrix file")
    p.add_argument("--stim", required=True, help="Simulated/stimulated expression matrix file")
    p.add_argument("--run-name", required=True, help="Name used for output folder and plot titles")
    p.add_argument("--output-dir", default="classifier_results", help="Parent output directory")
    p.add_argument("--metadata-cols", default="", help="Comma-separated non-expression columns to drop (CSV/TSV)")
    p.add_argument("--transform", choices=["none", "log1p", "log2p1"], default="none",
                   help="Expression transform. Use none if data are already processed.")
    p.add_argument("--normalize-total", type=float, default=None,
                   help="Optional per-cell total-count normalization target, e.g. 10000. "
                        "Usually use this only for count-like nonnegative input.")
    p.add_argument("--top-variable-genes", type=int, default=0,
                   help="Keep this many most-variable genes after aligning datasets; 0 keeps all.")
    p.add_argument("--max-genes-wasserstein", type=int, default=40,
                   help="Number of genes to plot in the per-gene Wasserstein chart.")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=3)
    p.add_argument("--test-size", type=float, default=0.25,
                   help="Used only to cap the number of folds indirectly; retained for record/compatibility.")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-cells-per-class", type=int, default=0,
                   help="Optional random downsampling per class; 0 means keep all.")
    p.add_argument("--no-pca", action="store_true", help="Skip PCA diagnostic plot.")
    return p.parse_args()


def read_matrix(path, metadata_cols=""):
    path = Path(path)
    suffix = path.suffix.lower()
    drop_cols = [x.strip() for x in metadata_cols.split(",") if x.strip()]
    if suffix in [".csv", ".tsv", ".txt"]:
        sep = "\t" if suffix in [".tsv", ".txt"] else ","
        df = pd.read_csv(path, sep=sep)
        # Non-numeric cell identifiers are discarded automatically below;
        # numeric gene columns are retained, including the first column.
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
        # Keep only numeric columns; this also drops stray metadata.
        df = df.select_dtypes(include=[np.number])
        return df
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        if len(drop_cols):
            df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
        df = df.select_dtypes(include=[np.number])
        return df
    if suffix == ".npy":
        arr = np.load(path)
        return pd.DataFrame(arr, columns=[f"gene_{i}" for i in range(arr.shape[1])])
    if suffix == ".npz":
        z = np.load(path)
        key = "X" if "X" in z.files else z.files[0]
        arr = z[key]
        return pd.DataFrame(arr, columns=[f"gene_{i}" for i in range(arr.shape[1])])
    if suffix == ".h5ad":
        try:
            import anndata as ad
        except ImportError as e:
            raise ImportError("Reading .h5ad requires `pip install anndata`.") from e
        adata = ad.read_h5ad(path)
        X = adata.X
        try:
            from scipy import sparse
            if sparse.issparse(X):
                X = X.toarray()
        except Exception:
            pass
        return pd.DataFrame(np.asarray(X), index=adata.obs_names, columns=adata.var_names)
    raise ValueError(f"Unsupported file type: {suffix}")


def clean_and_align(real, stim):
    real = real.copy()
    stim = stim.copy()
    real.columns = real.columns.astype(str)
    stim.columns = stim.columns.astype(str)
    common = sorted(set(real.columns).intersection(stim.columns))
    if len(common) < 2:
        raise ValueError(
            f"Only {len(common)} common features found. Ensure both matrices have "
            "the same gene names as columns and cells/samples as rows."
        )
    real = real.loc[:, common]
    stim = stim.loc[:, common]
    real = real.replace([np.inf, -np.inf], np.nan)
    stim = stim.replace([np.inf, -np.inf], np.nan)
    # Remove genes that are entirely missing in either dataset.
    keep = real.notna().any(axis=0) & stim.notna().any(axis=0)
    real, stim = real.loc[:, keep], stim.loc[:, keep]
    return real, stim


def transform_data(real, stim, args):
    if args.normalize_total is not None:
        if (real.to_numpy(dtype=float) < 0).any() or (stim.to_numpy(dtype=float) < 0).any():
            raise ValueError("--normalize-total requires nonnegative count-like data.")
        for df in (real, stim):
            sums = df.sum(axis=1).replace(0, np.nan)
            df *= (args.normalize_total / sums).fillna(0).to_numpy()[:, None]
    if args.transform == "log1p":
        if (real.to_numpy(dtype=float) < 0).any() or (stim.to_numpy(dtype=float) < 0).any():
            raise ValueError("log1p requires nonnegative values.")
        real, stim = np.log1p(real), np.log1p(stim)
    elif args.transform == "log2p1":
        if (real.to_numpy(dtype=float) < 0).any() or (stim.to_numpy(dtype=float) < 0).any():
            raise ValueError("log2p1 requires nonnegative values.")
        real, stim = np.log2(1 + real), np.log2(1 + stim)
    return real, stim


def make_models(seed):
    # Scaling is inside the pipeline so it is fitted on training folds only.
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
        ),
        "linear_svm": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            SVC(kernel="linear", probability=True, class_weight="balanced", random_state=seed)
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                   class_weight="balanced", n_jobs=-1, random_state=seed)
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2,
                                 class_weight="balanced", n_jobs=-1, random_state=seed)
        ),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                           l2_regularization=1.0, random_state=seed)
        ),
    }


def main():
    args = parse_args()
    out = Path(args.output_dir) / re.sub(r"[^A-Za-z0-9_.-]+", "_", args.run_name)
    out.mkdir(parents=True, exist_ok=True)

    real = read_matrix(args.real, args.metadata_cols)
    stim = read_matrix(args.stim, args.metadata_cols)
    real, stim = clean_and_align(real, stim)
    real, stim = transform_data(real, stim, args)

    # Optional feature selection based only on the combined unlabeled variance.
    if args.top_variable_genes and args.top_variable_genes < real.shape[1]:
        combined = pd.concat([real, stim], axis=0)
        genes = combined.var(axis=0).sort_values(ascending=False).head(args.top_variable_genes).index
        real, stim = real.loc[:, genes], stim.loc[:, genes]

    rng = np.random.default_rng(args.random_state)
    if args.max_cells_per_class:
        nr = min(len(real), args.max_cells_per_class)
        ns = min(len(stim), args.max_cells_per_class)
        real = real.iloc[rng.choice(len(real), nr, replace=False)]
        stim = stim.iloc[rng.choice(len(stim), ns, replace=False)]

    X = np.vstack([real.to_numpy(dtype=float), stim.to_numpy(dtype=float)])
    y = np.r_[np.zeros(len(real), dtype=int), np.ones(len(stim), dtype=int)]
    # Labels: 0=REAL, 1=SIMULATED
    n_splits = min(args.n_splits, int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("Need at least 2 cells/samples in each class.")
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=args.n_repeats,
                                 random_state=args.random_state)
    models = make_models(args.random_state)

    rows, roc_curves, pr_curves, cm_total = [], {}, {}, {}
    for name, model in models.items():
        fold_aucs, fold_acc, fold_bacc, fold_f1 = [], [], [], []
        all_y, all_prob, all_pred = [], [], []
        for train_idx, test_idx in cv.split(X, y):
            fitted = clone(model)
            fitted.fit(X[train_idx], y[train_idx])
            prob = fitted.predict_proba(X[test_idx])[:, 1]
            pred = (prob >= 0.5).astype(int)
            yt = y[test_idx]
            fold_aucs.append(roc_auc_score(yt, prob))
            fold_acc.append(accuracy_score(yt, pred))
            fold_bacc.append(balanced_accuracy_score(yt, pred))
            fold_f1.append(f1_score(yt, pred, zero_division=0))
            all_y.extend(yt.tolist())
            all_prob.extend(prob.tolist())
            all_pred.extend(pred.tolist())

        rows.append({
            "classifier": name,
            "roc_auc_mean": np.mean(fold_aucs), "roc_auc_sd": np.std(fold_aucs, ddof=1) if len(fold_aucs)>1 else 0,
            "accuracy_mean": np.mean(fold_acc), "balanced_accuracy_mean": np.mean(fold_bacc),
            "f1_mean": np.mean(fold_f1), "n_cells_real": len(real), "n_cells_simulated": len(stim),
            "n_genes": X.shape[1]
        })
        fpr, tpr, _ = roc_curve(all_y, all_prob)
        precision, recall, _ = precision_recall_curve(all_y, all_prob)
        roc_curves[name] = (fpr, tpr, roc_auc_score(all_y, all_prob))
        pr_curves[name] = (recall, precision, average_precision_score(all_y, all_prob))
        cm_total[name] = confusion_matrix(all_y, all_pred, labels=[0, 1])

    results = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)
    results.to_csv(out / "classifier_metrics.csv", index=False)

    # Classifier comparison: cross-validation AUC mean +/- fold SD.
    fig, ax = plt.subplots(figsize=(9, 5))
    r = results.sort_values("roc_auc_mean")
    ax.barh(r["classifier"], r["roc_auc_mean"], xerr=r["roc_auc_sd"], capsize=3)
    ax.axvline(0.5, linestyle="--", linewidth=1, color="black")
    ax.set_xlim(0, 1)
    ax.set_xlabel("ROC AUC (0.5 = chance; higher = easier to distinguish)")
    ax.set_title(f"{args.run_name}: real vs simulated classifier performance")
    fig.tight_layout()
    fig.savefig(out / "classifier_auc_comparison.png", dpi=180)
    plt.close(fig)

    # ROC and precision-recall curves.
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (fpr, tpr, auc) in roc_curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="black", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"{args.run_name}: ROC curves", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (recall, precision, ap) in pr_curves.items():
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"{args.run_name}: precision-recall curves",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "precision_recall_curves.png", dpi=180)
    plt.close(fig)

    # Confusion matrices for the best-performing classifier.
    best_name = results.iloc[0]["classifier"]
    cm = cm_total[best_name]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["REAL", "SIMULATED"])
    ax.set_yticks([0, 1], ["REAL", "SIMULATED"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{args.run_name}: {best_name} confusion matrix")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "best_classifier_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Per-gene marginal Wasserstein distances.
    wdist = []
    for gene in real.columns:
        a = real[gene].dropna().to_numpy()
        b = stim[gene].dropna().to_numpy()
        if len(a) and len(b):
            wdist.append((gene, wasserstein_distance(a, b)))
    wd = pd.DataFrame(wdist, columns=["gene", "wasserstein_distance"]).sort_values(
        "wasserstein_distance", ascending=False)
    wd.to_csv(out / "per_gene_wasserstein.csv", index=False)
    top = wd.head(args.max_genes_wasserstein).sort_values("wasserstein_distance")
    fig, ax = plt.subplots(figsize=(9, max(5, 0.22 * len(top))))
    ax.barh(top["gene"], top["wasserstein_distance"])
    ax.set_xlabel("1D Wasserstein distance")
    ax.set_title(f"{args.run_name}: genes with largest marginal distribution differences")
    fig.tight_layout()
    fig.savefig(out / "top_gene_wasserstein.png", dpi=180)
    plt.close(fig)

    # Compare gene-gene Spearman correlation structures on a shared set of
    # highest-variance genes to keep the plot readable.
    n_corr = min(40, real.shape[1])
    var_genes = pd.concat([real, stim]).var().sort_values(ascending=False).head(n_corr).index
    corr_real = real[var_genes].corr(method="spearman")
    corr_stim = stim[var_genes].corr(method="spearman")
    diff = corr_real - corr_stim
    vmax = np.nanmax(np.abs(diff.to_numpy()))
    vmax = max(vmax, 0.05)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, mat, title, lim in [
        (axes[0], corr_real, "Real Spearman correlation", 1),
        (axes[1], corr_stim, "Simulated Spearman correlation", 1),
        (axes[2], diff, "Real - simulated", vmax),
    ]:
        im = ax.imshow(mat, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(var_genes)))
        ax.set_yticks(range(len(var_genes)))
        ax.set_xticklabels(var_genes, rotation=90, fontsize=6)
        ax.set_yticklabels(var_genes, fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{args.run_name}: gene-gene correlation structure")
    fig.tight_layout()
    fig.savefig(out / "spearman_correlation_comparison.png", dpi=180)
    plt.close(fig)

    # PCA is a visualization only (not an independent statistical test).
    if not args.no_pca:
        from sklearn.impute import SimpleImputer
        Ximp = SimpleImputer(strategy="median").fit_transform(X)
        Xscaled = StandardScaler().fit_transform(Ximp)
        n_comp = min(2, Xscaled.shape[0], Xscaled.shape[1])
        if n_comp == 2:
            xy = PCA(n_components=2, random_state=args.random_state).fit_transform(Xscaled)
            fig, ax = plt.subplots(figsize=(7, 6))
            # Plot a reproducible subset if the dataset is very large.
            idx_real = np.where(y == 0)[0]
            idx_sim = np.where(y == 1)[0]
            max_plot = 5000
            if len(idx_real) > max_plot:
                idx_real = rng.choice(idx_real, max_plot, replace=False)
            if len(idx_sim) > max_plot:
                idx_sim = rng.choice(idx_sim, max_plot, replace=False)
            ax.scatter(xy[idx_real, 0], xy[idx_real, 1], s=7, alpha=0.35, label="REAL")
            ax.scatter(xy[idx_sim, 0], xy[idx_sim, 1], s=7, alpha=0.35, label="SIMULATED")
            ax.set(xlabel="PC1", ylabel="PC2", title=f"{args.run_name}: PCA of real and simulated cells")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / "pca_real_vs_simulated.png", dpi=180)
            plt.close(fig)

    # Compact run record.
    record = {
        "run_name": args.run_name, "real_file": args.real, "stim_file": args.stim,
        "n_real": int(len(real)), "n_simulated": int(len(stim)), "n_genes": int(real.shape[1]),
        "transform": args.transform, "normalize_total": args.normalize_total,
        "top_variable_genes": args.top_variable_genes, "n_splits": n_splits,
        "n_repeats": args.n_repeats, "random_state": args.random_state,
        "best_classifier_by_mean_cv_auc": best_name,
        "warning": "Cell-level random splits can overstate realism if cells share donors, batches, libraries, or simulation seeds. Prefer group-wise splits by independent biological replicate/batch when available."
    }
    (out / "run_info.json").write_text(json.dumps(record, indent=2))
    print(f"\nFinished. Results saved to: {out.resolve()}")
    print(results.to_string(index=False))
    print("\nInterpretation: lower real-vs-simulated AUC is generally more desirable, "
          "but AUC near 0.5 is not proof of biological equivalence.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
