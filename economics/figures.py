"""Draw reproducible publication figures from the released CSV and manifest."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .protocol import CUTOFFS

COLORS = {"dt":"#006A73", "replay":"#C35B25", "osft":"#6950A5","retrieval":"#306DB1"}
NAMES = {"dt":"Dreaming Transformer", "replay":"All-history replay", "osft":"OSFT", "retrieval":"Causal retrieval"}
MODELS = {"gpt2":"GPT-2 124M", "qwen":"Qwen2.5-0.5B-Instruct"}
INK = "#243644"
MUTED = "#526671"


def publish(fig, out, name):
    for extension in ("svg", "png"):
        fig.savefig(out / f"{name}.{extension}", dpi=185, facecolor="white", bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def qualification_figure(meta, archive, out):
    """Display paired improvement with sampling intervals, cutoff by cutoff and world by world."""
    from matplotlib.patches import Patch
    with (archive/"qualification-cohorts.csv").open() as src:
        records = list(csv.DictReader(src))
    models = list(meta["qualification"])
    worlds = meta["dataset"]["splits"]["tuning"]
    fig, axes = plt.subplots(len(models),len(worlds),figsize=(8.6,2.7*len(models)),sharex=True,sharey=True,squeeze=False)
    style = [("answerable","#007780","o",-.27),("changed","#AE5221","s",.27)]
    for i, name in enumerate(models):
        recipe=meta["qualification"][name]["selected"]["recipe"]
        for j, world in enumerate(worlds):
            ax=axes[i,j]
            ax.axhline(0,c=MUTED,lw=.75)
            ax.axhline(10,c="#644368",ls=(0,(4,3)),lw=1.2)
            for probe,color,marker,offset in style:
                cell=[r for r in records if r["model"]==name and r["world"]==world and r["role"]=="prefix-reference"
                      and r["recipe"]==recipe and r["probe"]==probe]
                xs=np.array([int(r["cutoff"]) for r in cell])+offset
                ys=np.array([100*float(r["gain"]) for r in cell])
                ax.plot(xs,ys,color=color,lw=1.3)
                ax.vlines(xs,[100*float(r["gain_low"]) for r in cell],[100*float(r["gain_high"]) for r in cell],
                          color=color,alpha=.6,lw=1)
                for x,y,r in zip(xs,ys,cell):
                    ax.plot(x,y,marker=marker,ms=5.5,mec=color,mfc=color if r["status"]=="qualified" else "white")
            ax.set_title(f"{MODELS[name]}  /  {world}",loc="left",fontsize=10.5,fontweight="bold")
            ax.set_xticks(CUTOFFS)
            if j==0:
                ax.set_ylabel("Gain over control (pp)")
            if i==len(models)-1:
                ax.set_xlabel("Arrivals observed")
    handles=[Line2D([],[],color=c,marker=m,label=l) for l,c,m in (("All answerable",style[0][1],"o"),
                                                                    ("New or changed",style[1][1],"s"))]
    handles.append(Line2D([],[],color="#644368",ls="--",label="Required gain (+10 pp)"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,-.01),ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.065,1,1),h_pad=1.4)
    publish(fig,out,"qualification-gains")


def pilot_figures(meta, out):
    """Plot complete preparation workloads, deployed components, and native QA behavior."""
    pilots=meta["preparation_pilots"]
    if not pilots:
        return
    fig,axes=plt.subplots(2,2,figsize=(8.6,5.0),sharex=True)
    fields=(("inclusive_total_fpe","Deployment including shared warm-up"),("update_only_fpe","Updates and indexing only"),
            ("operational_query_fpe","Prescribed queries only"),("arithmetic_total_fpe","Counted arithmetic including warm-up"))
    for ax,(key,title) in zip(axes.flat,fields):
        for f,entry in pilots.items():
            rows=entry["curve"]
            ax.plot([r["arrival"] for r in rows],[r[key]/1000 for r in rows],lw=2,c=COLORS[f],label=NAMES[f])
        ax.set_title(title,loc="left",fontweight="bold",fontsize=10.5)
        ax.set_ylabel("Thousands of FPE")
        ax.set_ylim(bottom=0)
        ax.set_xticks([1,8,16,24,32])
    for ax in axes[-1]:
        ax.set_xlabel("Arrivals observed")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1),h_pad=1.5)
    publish(fig,out,"preparation-cost")
    families=list(COLORS)
    buckets=[("Shared warm-up","#B9C7CA",set()),("Initialization","#73848D",{"method_initialization"}),
             ("Current updates","#265375",{"current_training"}),("Replay","#C35B25",{"historical_replay"}),
             ("Dream writing + targets","#006A73",{"dream_writing","fresh_teacher_scoring"}),
             ("Dream training","#66A8A4",{"interleaved_dream_training","final_consolidation"}),
             ("Query service","#715AA3",{"query_overhead","archive_lookup","prompt_encoding","reader_inference"}),
             ("Index + update overhead","#D3AA53",{"archive_indexing","update_overhead"})]
    fig,ax=plt.subplots(figsize=(8.6,2.55))
    left=np.zeros(len(families))
    for title,color,keys in buckets:
        vals=np.array([sum(pilots[f]["curve"][-1]["components"].get(k,0) for k in keys)/1000
                       if keys else pilots[f]["curve"][-1]["warmup_fpe"]/1000 for f in families])
        ax.barh(range(len(families)),vals,left=left,height=.58,color=color,label=title)
        left+=vals
    expected=[pilots[f]["curve"][-1]["inclusive_total_fpe"]/1000 for f in families]
    if not np.allclose(left,expected):
        raise ValueError("An unclassified timing component would make the stacked costs misleading")
    ax.set_yticks(range(len(families)),[NAMES[f] for f in families])
    ax.invert_yaxis()
    ax.set_xlabel("Thousands of elapsed-time FPE through arrival 32")
    ax.grid(axis="y",visible=False)
    fig.legend(*ax.get_legend_handles_labels(),ncol=4,loc="lower center",frameon=False,fontsize=8.5)
    fig.tight_layout(rect=(0,.18,1,1))
    publish(fig,out,"preparation-components")
    fig,axes=plt.subplots(1,2,figsize=(8.6,2.7),sharey=True)
    for f in families:
        series=pilots[f]["current"]
        axes[0].plot([r["arrival"] for r in series],[100*r["accuracy"] for r in series],color=COLORS[f],lw=1.7,label=NAMES[f])
        subset=[r for r in series if r["changed_accuracy"] is not None]
        axes[1].plot([r["arrival"] for r in subset],[100*r["changed_accuracy"] for r in subset],
                     marker="o",ms=3,lw=1.5,color=COLORS[f])
    for ax,title in zip(axes,("All native questions, including Unknown","New or changed questions")):
        ax.set_title(title,loc="left",fontsize=10.3,fontweight="bold")
        ax.set_ylim(0,100)
        ax.set_xlabel("Arrivals observed")
        ax.set_xticks([4,8,16,24,32])
    axes[0].set_ylabel("Exact match (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.09,1,1))
    publish(fig,out,"preparation-native")


def confirmation_figure(meta, out):
    """Draw observed held-out policy paths, including their first failed or unresolved requirement."""
    if not meta["confirmed"]:
        return
    worlds=meta["dataset"]["splits"]["confirmation"]
    fig,axes=plt.subplots(3,len(worlds),figsize=(9,7),squeeze=False,sharex=True)
    for trial in meta["confirmed"].values():
        j=worlds.index(trial["world"])
        f=trial["family"]
        metrics=trial["curve"]
        costs={c["arrival"]:c for c in trial["cost_curve"]}
        issue=next((m["arrival"] for m in metrics if not m.get("pending") and not m["feasible"]),None)
        for i,key in enumerate(("inclusive_total_fpe","P","F")):
            ax=axes[i,j]
            values=[costs[m["arrival"]][key]/1000 if i==0 else m[key] for m in metrics]
            xs=[m["arrival"] for m in metrics]
            first=len(xs) if issue is None else xs.index(issue)
            ax.plot(xs[:first+1],values[:first+1],c=COLORS[f],label=NAMES[f])
            if issue is not None:
                ax.plot(xs[first:],values[first:],ls=":",c=COLORS[f])
                ax.axvline(issue,ls=":",lw=.7,c=COLORS[f])
                if values[first] is not None:
                    ax.scatter([issue],[values[first]],c=COLORS[f],marker="x")
            if i==0:
                ax.set_title(trial["world"])
            else:
                ax.axhline(.90 if i==1 else .05,color=MUTED,ls="--",lw=.8)
            if j==0:
                ax.set_ylabel(("Thousands of FPE","Worst acquisition ratio","Worst historical drop")[i])
            if i==2:
                ax.set_xlabel("Arrivals observed")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.045,1,1))
    publish(fig,out,"confirmation")


def figures(meta, archive):
    """Generate all the figures justified by the data present in the released manifest."""
    out=archive/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#9BAAB0","axes.labelcolor":INK,
                         "xtick.color":MUTED,"ytick.color":MUTED,"text.color":INK,"axes.grid":True,
                         "axes.axisbelow":True,"grid.color":"#E3EAEB","grid.linewidth":.65,
                         "svg.fonttype":"none","svg.hashsalt":"dt-oaks-economics"})
    qualification_figure(meta,archive,out)
    pilot_figures(meta,out)
    confirmation_figure(meta,out)
