"""Build the 38-night OLMo 2 report from the archived nightly records."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/olmo32-scale"
RUNS = ROOT / "runs"
SUBJECTS = ("code", "german", "dutch", "pubmed", "french")
GENERAL = ("web", "c4", "pile")
NAMES = ("Python", "German", "Dutch", "PubMed", "French", "WikiText", "C4", "Pile")
PALETTE = ("#075d68", "#b3532b", "#496aa1", "#675683")
INK, MUTED = "#172e38", "#475d65"


def read(path):
    return json.loads(path.read_text())


def study():
    """Read one trajectory per fit and derive transfer on consistent night boundaries."""
    base = RUNS / "phase0-evidence/colab"
    folders = {"124M full dream": base/"gpt2/finetune_free", "124M full text": base/"gpt2/finetune_nodream",
               "355M full dream": base/"gpt2-medium/finetune_free"}
    for rank in (8, 16, 32, 64):
        for arm, label in (("free", "dream"), ("nodream", "text")):
            folders[f"355M r{rank} {label}"] = RUNS/f"lora-r{rank}-355m/official/lora{rank}_{arm}"
    for seed in (0, 1):
        for arm, label in (("free", "dream"), ("nodream", "text")):
            folders[f"7B full {label} s{seed}"] = RUNS/f"experiment1/seed-{seed}/finetune_{arm}"
    folders["32B r32 dream"] = RUNS/"olmo2-32b-lora/seed-0/lora32_free"
    series = {name:read(folder/"records.json") for name,folder in folders.items()}
    rows = {}
    for name, records in series.items():
        assert [r["night"] for r in records] == list(range(39))
        v = lambda day, subject: records[day]["eval"][subject]["ce"]
        base_d, pre, end, final = [v(n,"dutch") for n in (0,14,20,38)]
        rows[name] = dict(base=base_d, pre=pre, end=end, final=final, forward=base_d-pre,
                          acquired=pre-end, forgotten=final-end, retained=base_d-final,
                          base_fraction=(base_d-final)/(base_d-end), lesson_fraction=(pre-final)/(pre-end),
                          mean5=mean(v(38,s) for s in SUBJECTS),
                          drift=mean(v(38,s)-v(0,s) for s in GENERAL))
    return series, rows


def figures(series, rows):
    """Draw the archived learning curves and rank comparison at publication resolution."""
    plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.labelcolor":INK, "text.color":INK, "axes.edgecolor":"#8da1a7",
                         "xtick.color":MUTED, "ytick.color":MUTED, "font.family":"DejaVu Sans"})
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.7),constrained_layout=True)
    for ax, names, title in zip(axes,[["32B r32 dream","7B full dream s0","7B full text s0"],
                                     ["355M full dream","355M r32 dream","355M r32 text","124M full dream"]],
                               ["OLMo 2", "GPT-2"]):
        ax.axvspan(14,20,color="#ddeae3"); ax.axhline(0,lw=.8,color="#a9b9b7")
        for color,name in zip(PALETTE,names):
            losses=[r["eval"]["dutch"]["ce"] for r in series[name]]
            ax.plot(range(39),[v-losses[20] for v in losses],label=name.replace(" s0",""),
                    color=color,lw=2,linestyle="--" if "text" in name else "-")
        ax.set(xlim=(0,38),xticks=(0,6,14,20,26,38),xlabel="Curriculum night",title=title)
        ax.grid(axis="y",alpha=.18); ax.legend(loc="upper right",fontsize=8,frameon=False)
    axes[0].set_ylabel("Dutch loss minus night 20 (nats/token)")
    fig.savefig(OUT/"dutch-trajectories.png",dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.6,3.25),constrained_layout=True)
    ranks=[8,16,32,64]; x=list(range(4))
    for arm,color,marker in [("dream",PALETTE[0],"o"),("text",PALETTE[1],"s")]:
        y=[rows[f"355M r{rank} {arm}"]["mean5"] for rank in ranks]
        ax.plot(x,y,marker=marker,lw=2.2,color=color,label="Nightly dreaming" if arm=="dream" else "Text only")
        for a,b in zip(x,y): ax.annotate(f"{b:.3f}",(a,b),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
    ax.axhline(rows["355M full dream"]["mean5"],color=PALETTE[2],ls="--",label="Full-weight nightly dreaming")
    ax.set(xticks=x,xticklabels=ranks,ylim=(2.865,3.32),xlabel="LoRA rank",ylabel="Final five-subject loss (nats/token)")
    ax.grid(axis="y",alpha=.2); ax.legend(loc="lower left",bbox_to_anchor=(0,.11),frameon=False,fontsize=9)
    fig.savefig(OUT/"adapter-rank.png",dpi=220); plt.close(fig)


class Report:
    def __init__(self):
        self.c=Canvas(str(OUT/"report.pdf"),pagesize=letter)
        self.c.setTitle("Nightly dreaming at 32 billion parameters")
        self.c.setAuthor("Dreaming Transformer research project")
        for name,file in (("Sans","LiberationSans-Regular"),("Bold","LiberationSans-Bold"),("Serif","LiberationSerif-Regular")):
            pdfmetrics.registerFont(TTFont(name,f"/usr/share/fonts/truetype/liberation2/{file}.ttf"))
        self.page=0

    def start(self,title):
        self.page+=1; self.y=721
        self.c.setFillColor(colors.HexColor(MUTED)); self.c.setFont("Bold",9)
        self.c.drawString(48,755,"DREAMING TRANSFORMER     /     CONTINUAL LEARNING")
        self.c.setStrokeColor(colors.HexColor("#b8cbcd")); self.c.line(48,743,564,743)
        self.c.setFillColor(colors.HexColor(INK)); self.c.setFont("Serif",26)
        self.c.drawString(48,self.y-15,title); self.y-=42

    def para(self,text,size=10.8,lead=15,face="Sans",space=9):
        p=Paragraph(text,ParagraphStyle("p",fontName=face,fontSize=size,leading=lead,textColor=colors.HexColor(INK)))
        _,height=p.wrap(516,760); self.y-=height; p.drawOn(self.c,48,self.y); self.y-=space

    def heading(self,text):
        self.para(text,14,17,"Bold",5)

    def table(self,headers,rows,widths):
        data=[headers,*rows]; t=Table(data,colWidths=widths,hAlign="LEFT")
        t.setStyle(TableStyle([("FONTNAME",(0,0),(-1,0),"Bold"),("FONTNAME",(0,1),(-1,-1),"Sans"),
                              ("FONTSIZE",(0,0),(-1,-1),9.1),("TEXTCOLOR",(0,0),(-1,-1),colors.HexColor(INK)),
                              ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#d9e9e7")),
                              ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f0f5f5")]),
                              ("ALIGN",(1,0),(-1,-1),"RIGHT"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                              ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]))
        _,h=t.wrap(516,760); self.y-=h; t.drawOn(self.c,48,self.y); self.y-=12

    def image(self,name):
        img=ImageReader(str(OUT/name)); w,h=img.getSize(); h=516*h/w
        self.y-=h; self.c.drawImage(img,48,self.y,width=516,height=h); self.y-=8

    def end(self):
        assert self.y>=46,(self.page,self.y)
        self.c.setFont("Sans",8.5); self.c.setFillColor(colors.HexColor(MUTED))
        self.c.drawString(48,26,"38-night curriculum   /   December 2026")
        self.c.drawRightString(564,26,f"{self.page}"); self.c.showPage()


def main():
    """Assemble the report with directly recomputable numbers and source pointers."""
    OUT.mkdir(parents=True,exist_ok=True)
    series, rows=study(); figures(series,rows)
    with (OUT/"comparisons.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["fit",*next(iter(rows.values()))]); w.writeheader()
        for name,row in rows.items(): w.writerow({"fit":name,**row})
    r=Report(); new=rows["32B r32 dream"]; rec=series["32B r32 dream"]; old=rows["7B full dream s0"]
    r.start("Nightly dreaming at 32 billion parameters")
    r.heading("Executive summary")
    r.para("Can a larger frozen language model learn from a stream of lessons and keep what it learned when only a low-rank adapter changes? We trained the base OLMo 2 32B model for 38 curriculum nights with a rank-32 adapter and nightly dreaming. The learner updated 268.4 million parameters. The training texts and their order matched the earlier OLMo 2 7B study. The 32B run used one seed and one dreaming arm.")
    r.para(f"The 32B learner finished at {new['mean5']:.3f} nats per token averaged over the five taught subjects, compared with {old['mean5']:.3f} for the seed-0 full-weight 7B dreamer. The larger model began with better Dutch predictions. During the six Dutch lessons its loss fell {new['acquired']:.3f} nats, then rose {new['forgotten']:.3f} over 18 nights without further Dutch text. The 7B dreamer learned more during its lessons ({old['acquired']:.3f}) and gave back less afterward ({old['forgotten']:.3f}). A better final score at 32B therefore coexisted with weaker retention of the newly acquired Dutch gain.")
    r.para("Within GPT-2 355M, every tested adapter rank from 8 through 64 benefited from dreaming against its own text-only control. At OLMo 2 7B both seeds benefited with full-weight updates. At 32B the observed trajectory combines a different pretrained model, a rank constraint and a transferred learning rate. A matched 32B text-only run would be needed to estimate the effect of dreaming at this scale.")
    base_mean=mean(rec[0]["eval"][k]["ce"] for k in SUBJECTS)
    r.para(f"Relative to its own pretrained baseline, the 32B learner finished better on Dutch alone. Its five-subject mean rose from {base_mean:.3f} to {new['mean5']:.3f}, and all three general-English losses rose. The lower absolute endpoint than 7B should be read in light of this starting advantage.")
    r.heading("The Dutch comparison on the same OLMo passages")
    labels=["32B rank 32, dreaming","7B full, dreaming","7B full, text only"]
    subjects=[new,old,rows["7B full text s0"]]
    r.table(["Model and training","Pretrained","Pre-lesson","Last lesson","Night 38"],[[l,*[f"{a[k]:.3f}" for k in ("base","pre","end","final")]] for l,a in zip(labels,subjects)],[178,80,86,86,86])
    r.para("Lower loss means the model assigned more probability to the next token on held-out text. Pre-lesson is night 14 and the last Dutch lesson is night 20. All three rows use seed 0. The 32B job took 8 h 53 min on eight L40S GPUs, or 71.04 GPU-hours. The seed-0 full-weight 7B dreamer took 121.54 GPU-hours on the same node.")
    r.end()
    r.start("What each learner saw")
    r.para("Each day brought 640 real windows. A seeded split withheld 32 and admitted 608 for practice. Three passes in batches of 16 yielded 114 real-text updates per night. Windows contain 256 next-token predictions. Evaluation used separate fixed passages and scored all eight sets at night 0 and after each night.")
    r.table(["Original nights","Real text or mixture","Curriculum role"],[
        ["1-6","Python code","First exposure"],["7-12","German","First exposure"],["13-14","Python code","Return"],
        ["15-17","German + Dutch","25%, 50%, 75% Dutch"],["18-20","Dutch","Last Dutch lessons"],
        ["21-26","Biomedical abstracts","Interference"],["27","French","One lesson"],
        ["28-29","Half code, half biomedical","Mixed return"],["30-35","Python code","Return"],["36-38","German","Return"]],[102,182,232])
    r.heading("One dreaming night")
    r.para("Before learning, freeze the current predictions as the bedtime teacher. Generate 2,048 training dreams and 64 held-out dreams. Each stored dream has 128 prediction positions after a 16-token burn-in. Alternate one real-text update with one dream update for 114 pairs, then take 160 additional dream updates. On dreams, match the teacher's top 32 token probabilities and distribute the residual probability according to the learner's detached tail. The held-out dreams supply a separate predictive-drift check.")
    r.para("At 32B, seven attention and feed-forward projections in each of 64 blocks carried persistent rank-32 factors. The base was frozen. The effective adapter scale was one and dropout was zero. Adam updated FP32 factors at 0.0001, the rate selected in the 355M rank-32 study. Four two-GPU replicas shared gradients. Sampling used FP16 and scoring used BF16. At 7B the full-weight rate was 0.000003. The 7B and 32B tokenizers and all 14 input tensor hashes matched.")
    r.para("GPT-2 uses its own tokenizer, the Run 31 protocol and an earlier Dutch corpus. Relative phase changes and within-family controls support comparison there. Raw losses across GPT-2 and OLMo have different token denominators and passage distributions.",size=10,lead=14)
    r.heading("How the fixed teacher supplies each target")
    top=r.y-12
    for xpos,width,label in [(48,115,"Bedtime weights"),(209,135,"Dreams + top-32 targets"),(393,171,"Learner updates on real + dream")]:
        r.c.setFillColor(colors.HexColor("#e2eeed")); r.c.roundRect(xpos,top-9,width,25,4,fill=1,stroke=0)
        r.c.setFillColor(colors.HexColor(INK)); r.c.setFont("Sans",9); r.c.drawCentredString(xpos+width/2,top,label)
    for a,b in [(166,205),(347,389)]:
        r.c.setStrokeColor(colors.HexColor(MUTED)); r.c.line(a,top+3,b,top+3)
        r.c.line(b-5,top+6,b,top+3); r.c.line(b-5,top,b,top+3)
    r.y=top-23
    r.para("The updated learner supplies the next night's bedtime weights. Its model-generated training passages and held-out dream passages are sampled independently.",9.6,13)
    r.end()
    r.start("Acquisition and forgetting across scales")
    r.image("dutch-trajectories.png")
    r.para("Figure 1. Each curve is centered at its own last Dutch lesson. Shading marks the Dutch lessons. A rise after night 20 measures worsening on the same held-out Dutch passages. The two panels have independent vertical scales.",9.6,13)
    names=["124M full dream","124M full text","355M full dream","355M r32 dream","355M r32 text","7B full dream s0","7B full dream s1","7B full text s0","7B full text s1","32B r32 dream"]
    r.table(["Fit","Forward","Lesson gain","Gap rise","Net gain","General drift"],[[name,*[f"{rows[name][k]:+.3f}" for k in ("forward","acquired","forgotten","retained","drift")]] for name in names],[143,67,78,70,73,85])
    r.para("Forward is pretrained Dutch loss minus night 14, before any Dutch training. Negative values indicate worse zero-shot predictions. Lesson gain is night 14 minus 20. Gap rise is night 38 minus 20. Net gain is night 0 minus 38. General drift is the mean rise across WikiText, C4 and the Pile. All entries are nats per token. Text denotes real-text-only training.",9.8,13.5)
    r.para(f"At 32B, {new['lesson_fraction']:.1%} of the gain measured from the start of the Dutch lessons survived. Measured from pretrained instead, {new['base_fraction']:.1%} survived, because Dutch had already deteriorated before the lessons. At 7B seed 0 these two fractions were {old['lesson_fraction']:.1%} and {old['base_fraction']:.1%}.",10,14)
    r.end()
    r.start("What increasing adapter rank changed")
    r.image("adapter-rank.png")
    r.para("Figure 2. All GPT-2 355M arms used the same 4,332 real minibatches. Each rank has a matched text-only arm. Lower five-subject held-out loss is better. The dashed reference updates every parameter.",9.6,13)
    resources=read(ROOT/"docs/lora-r8-355m/results.json")["resources"]
    rankrows=[]
    for rank in (8,16,32,64):
        a,b=rows[f"355M r{rank} dream"],rows[f"355M r{rank} text"]
        q=resources[f"Rank-{rank} dreams"]
        rankrows.append([str(rank),f"{q['trainable_parameters']/1e6:.2f}",f"{b['mean5']-a['mean5']:.3f}",f"{a['acquired']:.3f}",f"{a['forgotten']:.3f}",f"{q['gpu_minutes']:.1f}"])
    r.table(["Rank","Trainable M","Dream benefit","Dutch gain","Dutch rise","GPU-min"],rankrows,[57,87,102,96,94,80])
    r.para("Dream benefit is the text-only final five-subject mean minus the dreaming mean. Dutch gain and rise describe the dreamer. Larger ranks reduced final loss, but the absolute rise in Dutch loss also increased. Much of the rank advantage came from learning more during exposure. Full-weight 355M dreaming reached 2.903 in 60.7 GPU-minutes. Rank 64 reached 3.051 in 56.1 GPU-minutes.")
    r.para("Rank 32 corresponds to 12.58M trainable parameters at GPT-2 355M and 268.44M at OLMo 2 32B. These architectures use different projections. The 355M rates were selected per arm on development data. The 32B run used the transferred rate. Neither a 32B rank sweep nor a full-weight 32B comparison was run.",10,14)
    r.end()
    r.start("Subject outcomes and compute")
    first_ends=dict(zip(SUBJECTS,[6,12,20,26,27]))
    vals=lambda night,k:rec[night]["eval"][k]["ce"]
    r.table(["32B held-out set","Pretrained","First endpoint","Night 38","Final - base"],[
        [label,f"{vals(0,k):.3f}",f"{vals(first_ends[k],k):.3f}" if k in first_ends else "-",f"{vals(38,k):.3f}",f"{vals(38,k)-vals(0,k):+.3f}"]
        for k,label in zip((*SUBJECTS,*GENERAL),NAMES)],[150,88,97,85,96])
    r.para("First endpoint is the end of the first teaching phase for that subject. Later code, biomedical and German returns include further real examples. Dutch and French provide uninterrupted gaps after their last lessons. General corpora were used only for evaluation.")
    r.heading("Training resources per 38-night seed")
    usage=read(RUNS/"experiment1/usage.json")
    gpu=lambda arm:8*sum(x["seconds"] for x in usage if x["run"]==f"seed-0/{arm}")/3600
    peak=lambda key:max(x["peak_mem_gb"] for x in series[key][1:])
    r.table(["Model / training","GPUs","GPU-hours","Peak live GB / GPU"],[
        ["355M rank 32 dreaming","1",f"{resources['Rank-32 dreams']['gpu_minutes']/60:.2f}",f"{resources['Rank-32 dreams']['peak_allocated_gb']:.2f}"],
        ["355M full dreaming","1",f"{resources['Full-weight dreams']['gpu_minutes']/60:.2f}",f"{resources['Full-weight dreams']['peak_allocated_gb']:.2f}"],
        *[[f"7B full {label}","8",f"{gpu(arm):.2f}",f"{peak('7B full '+key+' s0'):.2f}"] for label,arm,key in [("dreaming","finetune_free","dream"),("text only","finetune_nodream","text")]],
        ["32B rank 32 dreaming","8","71.04",f"{peak('32B r32 dream'):.2f}"]],[212,58,98,148])
    r.para("GPU-hours charge every allocated card for elapsed worker time, including the recorded restart. Peak live memory is the maximum tensor allocation over nights and cards, in decimal GB. The 32B run verified all 14,744 update losses and gradients, the original real-batch order, and recovery of weights and Adam moments after the first night. LoRA, parallel layout and live versus cached target scoring all changed between 7B and 32B.")
    r.end()
    r.start("Interpretation and measurement notes")
    r.heading("What the available controls identify")
    r.para("In both 7B seeds, dreaming reduced forgetting during the Dutch-free interval and improved final subject losses over full-weight, text-only training. GPT-2 355M shows that dreaming can help within a fixed rank. The 32B result answers a narrower question: a 268M-parameter trainable adapter can carry a complete 38-night run on this node. The absolute final Dutch loss improved across the two OLMo backbones, while the smaller full-weight learner preserved more of its gain. The data do not isolate a scaling law for dreaming.")
    r.para("Each historical adapter-rank row and the 32B row represent one training seed. The two 7B seeds are listed separately. The archived 32B evaluations contain corpus averages rather than per-passage losses, so the comparisons are descriptive. A model can achieve stronger final predictions through pretraining even if adaptation on the stream is weaker.")
    r.heading("Glossary")
    for term,definition in [
        ("Window and night","A window is one contiguous training or evaluation passage. A night is one simulated lesson plus its associated optimization and evaluation."),
        ("Cross-entropy","Mean negative natural logarithm of the probability assigned to the observed next token, in nats per token. Lower is better."),
        ("Full-weight update and Adam","All model parameters are trainable. Adam keeps a moving first and second moment for each trainable parameter."),
        ("LoRA and rank","Low-rank adaptation adds a product of two trainable matrices to a frozen projection. Rank is their inner dimension."),
        ("Dream and bedtime teacher","A dream is a sampled continuation. A fixed copy of the pre-lesson predictor supplies next-token targets during that night's dream practice."),
        ("Forward transfer and forgetting","Forward transfer here is change on a future subject before real exposure. Forgetting is the loss increase over a later period without that subject."),
        ("Seed and GPU-hour","A seed selects the random streams. One GPU-hour is one accelerator occupied for an hour.")]:
        r.para(f"<b>{term}.</b> {definition}",9.7,13,space=4)
    r.heading("Evidence and reproduction")
    r.para("The accompanying comparisons.csv contains the unrounded metrics. The report builder reads nightly records under runs/olmo2-32b-lora, runs/experiment1, runs/phase0-evidence/colab and runs/lora-r*-355m. Resource denominators come from the 32B completion record, the 7B job ledger and docs/lora-r8-355m/results.json. Rebuild with scripts/report_olmo32_scale.py from this repository.",9.6,13)
    r.end(); r.c.save()


if __name__=="__main__":
    main()
