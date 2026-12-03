"""Regenerate the held-out curves from frozen, measured trajectories."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .stream import CONFIRM,SOURCES

NAMES={"dt":"Dreaming Transformer","replay":"All-history replay","osft":"OSFT","retrieval":"Causal retrieval"}
COLORS={"dt":"#2b519b","replay":"#c86823","osft":"#26745c","retrieval":"#7b518d"}


def matched_exposure_plot(out,points):
    """Compare full-panel scores after an equal number of examples from the active source."""
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),sharey=True,layout="constrained")
    for ax,seed in zip(axes,CONFIRM):
        for f,name in NAMES.items():
            rows=[p for p in points if p["seed"]==seed and p["family"]==f and p["intervening_tokens"] is not None]
            ax.scatter([p["intervening_tokens"]/1000 for p in rows],[p["mixed_minus_source_only"] for p in rows],
                       label=name,color=COLORS[f],s=15,alpha=.68)
        ax.axhline(0,color="#444444",lw=.8);ax.grid(alpha=.18)
        ax.set_xlabel("Intervening tokens (thousands)")
        ax.set_title(f"Confirmation seed {seed}",loc="left",fontsize=10,fontweight="bold")
    axes[0].set_ylabel("Mixed minus source-only score (points)")
    axes[0].legend(fontsize=6.5,frameon=False)
    fig.savefig(out/"matched-exposure.png",dpi=170)
    plt.close(fig)


def figures(out,rows):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#b5b9bf","axes.labelcolor":"#313746","figure.facecolor":"white"})
    for axis in ("arrivals","tokens"):
        fig,axes=plt.subplots(1,2,figsize=(9.2,3.65),sharey=True,layout="constrained")
        for ax,seed in zip(axes,CONFIRM):
            for r in rows:
                if r["seed"]!=seed:
                    continue
                f=r["family"]; d=r["details"]
                xs=[v["arrival"] if axis=="arrivals" else v["incoming_tokens"]/1000 for v in d]
                ax.plot(xs,[v["inclusive_fpe"]/1e6 for v in d],color=COLORS[f],label=NAMES[f],lw=1.9)
                miss=r["first_bound_miss"]
                gap=r["first_measurement_gap"]
                if miss:
                    idx=miss["arrival"]-1
                    ax.scatter(xs[idx],d[idx]["inclusive_fpe"]/1e6,marker="X",color=COLORS[f],edgecolor="white",
                               linewidth=.4,s=45,zorder=4)
                if gap:
                    idx=gap["arrival"]-1
                    ax.scatter(xs[idx],d[idx]["inclusive_fpe"]/1e6,marker="s",facecolors="none",edgecolors=COLORS[f],
                               linewidth=1.1,s=63,zorder=5)
            ax.set_title(f"Confirmation seed {seed}",loc="left",fontweight="bold",fontsize=10)
            ax.set_xlabel("Arrivals" if axis=="arrivals" else "Incoming tokens (thousands)")
            ax.grid(axis="y",alpha=.2);ax.set_ylim(bottom=0)
            if axis=="arrivals":
                ax.set_xlim(0,51);ax.axvline(48,color="#999999",lw=.7,ls=":")
        axes[0].set_ylabel("Cumulative deployment cost (million FPE)")
        handles,labels=axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=8) if \
                tuple(map(int,matplotlib.__version__.split(".")[:2]))>=(3,7) else axes[0].legend(frameon=False,fontsize=7,loc="upper left")
        fig.savefig(out/f"cost-by-{axis}.png",dpi=180)
        plt.close(fig)
    for seed in CONFIRM:
        fig,grid=plt.subplots(4,2,figsize=(9,8.2),sharex=True,layout="constrained")
        for ax,s in zip(grid.flat,SOURCES):
            for r in rows:
                if r["seed"]!=seed:
                    continue
                d=r["details"]; f=r["family"]
                first=next((row for row in d if row["source"]==s and row.get("transfer")),None)
                if not first: continue
                base=first["transfer"]["pre"]-first["transfer"]["forward_delta"]
                xs=[0]+[row["arrival"] for row in d if s in row["scores"]]
                ys=[base]+[row["scores"][s]["small"] for row in d if s in row["scores"]]
                ax.plot(xs,ys,color=COLORS[f],label=NAMES[f],lw=1.25,alpha=.93)
                for row in d:
                    if row["source"]==s:
                        ax.axvline(row["arrival"],color="#b6b6b6",lw=.45,zorder=0) if f=="dt" else None
            ax.set_title(s,loc="left",fontweight="bold",fontsize=10)
            ax.set_ylim(-2,102);ax.set_xlim(0,51);ax.set_yticks([0,25,50,75,100]);ax.grid(axis="y",alpha=.16)
        for ax in grid[-1]:
            ax.set_xlabel("Arrivals")
        for ax in grid[:,0]:
            ax.set_ylabel("Native score")
        grid[0,0].legend(frameon=False,fontsize=6,ncol=2,loc="upper right")
        fig.savefig(out/f"source-scores-{seed}.png",dpi=155)
        plt.close(fig)
