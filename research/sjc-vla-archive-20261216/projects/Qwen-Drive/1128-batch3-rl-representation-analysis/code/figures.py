"""Render cohort figures and retain every embedding configuration."""
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

from prepare import WORK, POSITIONS, read, write
from analyze import STATS

TITLES = ("Body mean", "Sentence period", "Turn ending", "Newline")
COLORS = ("#1b788e", "#d16b38", "#438766", "#86538d")
FIGURES = STATS / "figures"


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def embeddings(vectors):
    coordinates, info = {}, {}
    for p, label in enumerate(POSITIONS):
        x = vectors[:,:,p,:].reshape(-1, 2560).astype(np.float64)
        delta = vectors[:,1,p,:].astype(np.float64) - vectors[:,0,p,:]
        pca, delta_pca = PCA(n_components=2, svd_solver="full"), PCA(n_components=2, svd_solver="full")
        coordinates[f"{label}-pca"] = pca.fit_transform(x).reshape(-1,2,2)
        coordinates[f"{label}-delta"] = delta_pca.fit_transform(delta)
        info[label] = {"pca": pca.explained_variance_ratio_.tolist(), "delta": delta_pca.explained_variance_ratio_.tolist()}
        for seed in (20261128, 20261129):
            for size in (15, 30):
                tsne = TSNE(n_components=2, perplexity=size, random_state=seed, init="pca",
                            learning_rate="auto", max_iter=1000, n_jobs=1)
                umap = UMAP(n_neighbors=size, n_components=2, random_state=seed, n_jobs=1)
                coordinates[f"{label}-tsne-{size}-{seed}"] = tsne.fit_transform(x).reshape(-1,2,2)
                coordinates[f"{label}-umap-{size}-{seed}"] = umap.fit_transform(x).reshape(-1,2,2)
        print("Embedded", label, flush=True)
    return coordinates, info


def style(axis):
    axis.spines[["top","right"]].set_visible(False)
    axis.grid(alpha=.18, linewidth=.5)
    axis.tick_params(labelsize=8)


def pair_scatter(ax, coord, chosen, arrows=False):
    ax.scatter(*coord.reshape(-1,2).T, s=7, alpha=.35, color="#bec5c9")
    a,b = coord[chosen,0], coord[chosen,1]
    ax.scatter(*a.T, s=12, label="Original", c="#526887", alpha=.74)
    ax.scatter(*b.T, s=12, label="Corrected", c="#d16b38", alpha=.79)
    if arrows:
        ax.quiver(*a.T, *(b-a).T, angles="xy", scale_units="xy", scale=1,
                  width=.0027, headwidth=4, color="#286d77", alpha=.38)
    style(ax)


def cohort_figures(groups, tokens, coords, info, rows):
    for n, group in groups.items():
        chosen = np.isin(tokens, group)
        assert int(chosen.sum()) == int(n)
        fig, axs = plt.subplots(4,4, figsize=(15,12.5), layout="constrained")
        for p, (label, title) in enumerate(zip(POSITIONS,TITLES)):
            for row, (name, layout) in enumerate((("PCA pair arrows","pca"),("PCA of differences","delta"),
                                    ("t-SNE","tsne-15-20261128"),("UMAP","umap-15-20261128"))):
                ax = axs[row,p]
                c = coords[f"{label}-{layout}"]
                if row == 1:
                    ax.scatter(*c.T, s=7, color="#c5cbcf", alpha=.4)
                    for category,col in zip(("A1","A2"),("#207083","#8c508d")):
                        select = chosen & np.array([rows[t]["failure_class"] == category for t in tokens])
                        ax.scatter(*c[select].T, s=15, color=col, alpha=.8)
                    style(ax)
                else:
                    pair_scatter(ax,c,chosen,row==0)
                if row in (0,1):
                    ratios = info[label][layout]
                    ax.set_xlabel(f"PC1 {ratios[0]:.1%}")
                    ax.set_ylabel(f"PC2 {ratios[1]:.1%}")
                if row == 0:
                    ax.set_title(title, weight="bold")
                if p == 0:
                    ax.annotate(name, xy=(0, .5), xytext=(-52,0), xycoords="axes fraction", textcoords="offset points",
                                rotation=90, ha="center", va="center", fontsize=10, fontweight="bold")
        fig.suptitle(f"{n} paired scenes   |   Common coordinates fitted on all 156 pairs", weight="bold", fontsize=17)
        fig.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=name)
                            for name,c in zip(("Original","Corrected","A1 difference","A2 difference","Other scenes"),
                                               ("#526887","#d16b38","#207083","#8c508d","#bec5c9"))],
                   loc="outside lower center", ncols=5, frameon=False)
        save(fig, f"cohort-{n}")


def geometry_figures(geometry):
    fig, axes = plt.subplots(2, 4, figsize=(15,6.8), layout="constrained")
    for p, (label,title) in enumerate(zip(POSITIONS,TITLES)):
        for n, result in geometry.items():
            values = result["sites"][label]["full"]
            alpha = .95 if n in ("65","156") else .43
            axes[0,p].plot(np.arange(1,31), values["energy"][:30], alpha=alpha, label=n)
            axes[1,p].plot(np.arange(1,31), values["cumulative"][:30], alpha=alpha)
        axes[0,p].set_title(title, weight="bold")
        axes[0,p].set_yscale("log")
        for ax in axes[:,p]:
            style(ax)
            ax.set_xlabel("Axis")
        axes[1,p].set_ylim(0,1)
    axes[0,0].set_ylabel("Energy per axis (log scale)")
    axes[1,0].set_ylabel("Cumulative energy")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=8,frameon=False)
    save(fig,"spectra")

    fig, axs = plt.subplots(2,4, figsize=(14,7), layout="constrained")
    for ax, (n,result) in zip(axs.flat,geometry.items()):
        a = np.asarray(result["transfer"])
        grid = ax.imshow(a,vmin=0,vmax=max(.5, max(np.max(g["transfer"]) for g in geometry.values())),cmap="YlGnBu")
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,f"{a[i,j]:.0%}", ha="center",va="center",color="white" if a[i,j]>.55 else "#112f39",fontsize=9)
        ax.set_title(f"{n} pairs",weight="bold")
        ax.set_xticks(range(4),["Mean","Period","End","NL"])
        ax.set_yticks(range(4),["Mean","Period","End","NL"])
    fig.colorbar(grid, ax=axs)
    fig.supxlabel("Target representation")
    fig.supylabel("Source axes")
    save(fig,"transfer")


def sensitivity(coords):
    for p,title in zip(POSITIONS,TITLES):
        fig, axes = plt.subplots(2,4, figsize=(14,6), layout="constrained")
        for index,(size,seed) in enumerate((v,s) for v in (15,30) for s in (20261128,20261129)):
            for row,algorithm in enumerate(("tsne","umap")):
                xy = coords[f"{p}-{algorithm}-{size}-{seed}"]
                ax = axes[row,index]
                pair_scatter(ax,xy,np.ones(len(xy),bool))
                ax.set_title(f"{algorithm.upper()} · {size} · {seed}", fontsize=10)
        fig.suptitle(f"{title} | Embedding sensitivity · 156 pairs", weight="bold")
        save(fig,f"sensitivity-{p}")


def main():
    FIGURES.mkdir(exist_ok=True)
    manifest = read(WORK / "manifest.json")
    geometry = read(STATS / "geometry.json")
    with np.load(STATS / "representations.npz") as data:
        vectors, tokens = data["vectors"], data["tokens"]
    coords, info = embeddings(vectors)
    assert all(np.isfinite(c).all() for c in coords.values())
    np.savez_compressed(STATS / "embeddings.npz", tokens=tokens, **coords)
    write(STATS / "embedding-config.json",
          {"pca_explained_variance":info,"parameter_values":[15,30],"seeds":[20261128,20261129],
           "versions": {p: version(p) for p in ("numpy","scipy","scikit-learn","umap-learn","matplotlib")}})
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.titlesize":11,"svg.fonttype":"none"})
    geometry_figures(geometry)
    cohort_figures(manifest["groups"],tokens,coords,info,manifest["rows"])
    sensitivity(coords)


if __name__ == "__main__":
    main()
