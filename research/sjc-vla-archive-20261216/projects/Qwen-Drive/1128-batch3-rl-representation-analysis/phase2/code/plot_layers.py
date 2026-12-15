"""Plot the full statistical overview and selected layers' embedding panels."""
from importlib.metadata import version
import numpy as np
from sklearn.decomposition import PCA

from trends import GROUPS, METRICS, LAYERS, POSITIONS, OUTPUT, FIRST_WORK, read, write
import figures as first

plt = first.plt
PLOTS = OUTPUT / "figures"
TITLES = first.TITLES


def choose_layers(vectors, stats):
    matrices = [np.array(stats["correlations"][metric]["profile_matrix"], dtype=float)
                for metric in ("energy5","mean_cosine")]
    typicality = np.mean([np.nanmean(matrix,axis=1) for matrix in matrices],axis=0)
    detail = []
    for l, layer in enumerate(LAYERS):
        fractions = []
        for p in range(4):
            pair = vectors[:,:,l,p,:].astype(float)
            data = pair.reshape(-1,2560)
            pca = PCA(n_components=2,svd_solver="full").fit(data)
            differences = pair[:,1]-pair[:,0]
            fractions.append(float(np.sum((differences@pca.components_.T)**2)/np.sum(differences**2)))
        detail.append({"layer":layer,"profile_similarity":float(typicality[l]),"pca_pair_energy2":fractions,
                       "pca_pair_energy2_median":float(np.median(fractions))})
    remaining = [x for x in detail if x["layer"] != 31]
    representative = max(remaining,key=lambda x:x["profile_similarity"])
    remaining.remove(representative)
    departing = min(remaining,key=lambda x:x["profile_similarity"])
    remaining.remove(departing)
    visible = max(remaining,key=lambda x:x["pca_pair_energy2_median"])
    chosen = [(representative,"最接近多数层的统计排序"),(departing,"与整体统计排序差异最大"),
              (visible,"PCA 前两轴保留的配对位移最多")]
    return {str(item["layer"]):item | {"selection":reason} for item,reason in chosen}, detail


def overview(values, trends):
    fig, axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for row,metric in enumerate((1,4)):
        for col,group in enumerate((100,156)):
            ax=axes[row,col]
            for p,(title,color) in enumerate(zip(TITLES,first.COLORS)):
                raw=values[:,GROUPS.index(group),p,metric]
                ax.plot(LAYERS,100*raw if metric==1 else raw,"o-",ms=3,color=color,label=title)
            if row==0:
                ax.set_title(f"{group} paired scenes",fontweight="bold")
            ax.set_xticks(LAYERS[::2]+[31])
            ax.set_xlabel("Language block")
            first.style(ax)
    axes[0,0].set_ylabel("Energy in first 5 axes (%)")
    axes[1,0].set_ylabel("Mean cosine")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False)
    first.save(fig,"depth-trajectories")
    for indexes,name in (((0,1,2),"all-layer-energy"),((3,4),"all-layer-direction")):
        fig, axes = plt.subplots(len(indexes),4,figsize=(15,3.6*len(indexes)),layout="constrained",squeeze=False)
        for row,metric in enumerate(indexes):
            block=values[...,metric]
            lo, hi = float(block.min()),float(block.max())
            for p,title in enumerate(TITLES):
                ax=axes[row,p]
                im=ax.imshow(block[:,:,p].T,aspect="auto",vmin=lo,vmax=hi,cmap="cividis")
                ax.set_xticks(np.arange(16)[::2],LAYERS[::2],fontsize=8)
                ax.set_yticks(np.arange(8),GROUPS,fontsize=8)
                ax.set_title(title,fontsize=10)
                ax.set_xlabel("Language block")
            axes[row,0].set_ylabel(f"{METRICS[metric]} / pairs",fontweight="bold")
            fig.colorbar(im,ax=axes[row,:],shrink=.75).ax.tick_params(labelsize=8)
        first.save(fig,name)
    fig, axes=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
    for ax,metric in zip(axes,("energy5","mean_cosine","same_way")):
        rho=np.array(trends["correlations"][metric]["profile_matrix"],dtype=float)
        im=ax.imshow(rho,vmin=-1,vmax=1,cmap="RdBu_r")
        ax.set_xticks(np.arange(0,16,3),LAYERS[::3])
        ax.set_yticks(np.arange(0,16,3),LAYERS[::3])
        ax.set_title(metric)
        ax.set_xlabel("Language block")
    axes[0].set_ylabel("Language block")
    fig.colorbar(im,ax=axes,shrink=.8)
    first.save(fig,"layer-rank-correlations")


def main():
    PLOTS.mkdir(exist_ok=True)
    first.FIGURES=PLOTS
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none"})
    stats=read(OUTPUT/"trends.json")
    with np.load(OUTPUT/"trends.npz") as z:
        overview(z["values"],stats)
    with np.load(OUTPUT/"representations.npz") as z:
        vectors,tokens=z["vectors"],z["tokens"]
    chosen,criteria=choose_layers(vectors,stats)
    write(OUTPUT/"visual-layer-selection.json",{"selected":chosen,"all_layers":criteria})
    print("Selected",list(chosen),flush=True)
    manifest=read(FIRST_WORK/"manifest.json")
    for name in chosen:
        layer=int(name)
        gallery=PLOTS/f"layer-{layer}"
        gallery.mkdir(exist_ok=True)
        first.FIGURES=gallery
        coord,info=first.embeddings(vectors[:,:,layer-16])
        assert all(np.isfinite(c).all() for c in coord.values())
        np.savez_compressed(gallery/"embeddings.npz",tokens=tokens,**coord)
        write(gallery/"embedding-config.json",{"layer":layer,"PCA_variance":info,
              "sizes":[15,30],"seeds":[20261128,20261129],
              "versions":{p:version(p) for p in ("numpy","scipy","scikit-learn","umap-learn","matplotlib")}})
        first.cohort_figures(manifest["groups"],tokens,coord,info,manifest["rows"])
        first.sensitivity(coord)
        print("Plotted",layer,flush=True)


if __name__ == "__main__":
    main()
