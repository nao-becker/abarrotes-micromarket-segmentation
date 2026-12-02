"""Tune K-Means and Hierarchical clustering (S6, Step 4).
Run from the repo root:  python -m src.models.tune_kmeans_hierarchical
"""
from pathlib import Path
import joblib, numpy as np, pandas as pd, yaml
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists())


def scores(X, labels, sil_sample, rs):
    if len(np.unique(labels)) < 2:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan, min_share=1.0)
    return dict(silhouette=round(silhouette_score(X, labels, sample_size=min(sil_sample, len(X)), random_state=rs), 4),
                davies_bouldin=round(davies_bouldin_score(X, labels), 4),
                calinski_harabasz=round(calinski_harabasz_score(X, labels), 1),
                min_share=round(pd.Series(labels).value_counts(normalize=True).min(), 4))


def elbow_k(ks, inertia):
    x = np.asarray(ks, float); y = np.asarray(inertia, float)
    xn = (x - x.min()) / (x.max() - x.min()); yn = (y - y.min()) / (y.max() - y.min())
    d = np.abs((yn[-1] - yn[0]) * xn - (xn[-1] - xn[0]) * yn + xn[-1] * yn[0] - yn[-1] * xn[0])
    return int(x[np.argmax(d)])


def pick_k(df, lo, hi, min_share):
    cand = df[(df.k >= lo) & (df.k <= hi)]
    ok = cand[cand.min_share >= min_share]
    if ok.empty:
        print(f"  ! no k in {lo}-{hi} has every segment >= {min_share:.0%}; using best silhouette anyway")
        ok = cand
    return int(ok.sort_values("silhouette", ascending=False).iloc[0].k)


def run():
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    c, rs = cfg["clustering"], cfg["clustering"]["random_state"]
    proc, models, reports = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
    st = pd.read_parquet(proc / "stores_features.parquet")
    feats = cfg["features"]["selected"]
    ids = st[["id"]].reset_index(drop=True)

    scaler = StandardScaler().fit(st[feats]); X_scaled = scaler.transform(st[feats])
    pca = PCA(n_components=c["pca_components"], random_state=rs).fit(X_scaled); X_pca = pca.transform(X_scaled)
    joblib.dump(scaler, models / "scaler.joblib"); joblib.dump(pca, models / "pca.joblib")
    print(f"PCA keeps {pca.explained_variance_ratio_.sum():.1%} of variance with {c['pca_components']} components")

    ks = list(range(c["k_range"][0], c["k_range"][1] + 1)); lo, hi = c["k_allowed"]
    km_rows, hc_rows, labels_out = [], [], ids.copy()
    for name, X in [("scaled", X_scaled), ("pca", X_pca)]:
        print(f"\n=== {name}: {X.shape[0]:,} stores x {X.shape[1]} dims ===")
        fitted = {}
        for k in ks:
            km = KMeans(n_clusters=k, random_state=rs, **c["kmeans"]).fit(X)
            fitted[k] = km
            row = dict(input=name, k=k, inertia=round(km.inertia_, 1), **scores(X, km.labels_, c["silhouette_sample"], rs))
            km_rows.append(row); print("  K-Means", row)
        res = pd.DataFrame([r for r in km_rows if r["input"] == name])
        k_best = pick_k(res, lo, hi, c["min_segment_share"])
        print(f"  elbow suggests k = {elbow_k(res.k, res.inertia)}; rule picks k = {k_best}")
        for old in models.glob(f"kmeans_{name}_k*.joblib"):
            old.unlink()
        joblib.dump(fitted[k_best], models / f"kmeans_{name}_k{k_best}.joblib")
        labels_out[f"kmeans_{name}"] = fitted[k_best].labels_

        idx = np.sort(np.random.default_rng(rs).choice(len(X), min(c["hierarchical"]["sample_size"], len(X)), replace=False))
        ids.iloc[idx].to_csv(reports / "hierarchical_sample_ids.csv", index=False)
        Z_all = {}
        for method in c["hierarchical"]["linkages"]:
            Z = linkage(X[idx], method=method); Z_all[method] = Z
            for k in ks:
                lab = fcluster(Z, t=k, criterion="maxclust")
                row = dict(input=name, linkage=method, k=k, **scores(X[idx], lab, c["silhouette_sample"], rs))
                row["ari_vs_kmeans"] = round(adjusted_rand_score(fitted[k].labels_[idx], lab), 3)
                hc_rows.append(row)
            best = pd.DataFrame([r for r in hc_rows if r["input"] == name and r["linkage"] == method])
            print(f"  Hierarchical {method:8s} rule picks k = {pick_k(best, lo, hi, c['min_segment_share'])}")
        joblib.dump({"sample_idx": idx, "linkage": Z_all}, models / f"hierarchical_{name}_linkage.joblib")

    pd.DataFrame(km_rows).to_csv(reports / "kmeans_tuning.csv", index=False)
    pd.DataFrame(hc_rows).to_csv(reports / "hierarchical_tuning.csv", index=False)
    labels_out.to_parquet(proc / "labels_s6.parquet", index=False)
    print("\nSaved tuning tables, models and labels.")


if __name__ == "__main__":
    run()