"""Build the final seven-day report and comparison tables from the verified archive."""

from datetime import datetime
import os
from statistics import mean
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from seven_comparison_data import (ARMS, BANKS, CONTRASTS, GENERAL, LANG, NAMES, OUT,
                                   ROOT, SCALES, UNITS, SevenDay, calibration_runs,
                                   instruction_controls, long_runs, osft_switch, pilot_runs, read, reference_means,
                                   schedule_probes, source_probes, switch_runs, write_csv)

DEST = ROOT / "output/pdf/seven-day-dreaming-comparison.pdf"
MODEL = {"7b":"OLMo 2 7B", "22b":"Codestral 22B"}
INK, FAINT, TEAL, RUST = "#17323b", "#52646b", "#006c61", "#b04f2b"
DOMAIN_COLORS = {"code":"#d5dbe6","german":"#b4d7c9","dutch":"#c4d8ef",
                 "pubmed":"#f0d8b4","french":"#dfcce7"}
DAYS = [7,8,18,19,21,22,36]
LESSONS = ["german","german","dutch","dutch","pubmed","pubmed","german"]


def f(v, places=3):
    return f"{v:.{places}f}"


def signed(v):
    return f"{v:+.3f}"


def interval(lo, hi):
    return f"[{signed(lo)}, {signed(hi)}]"


def rowof(rows, **required):
    return next(r for r in rows if all(r.get(k)==v for k,v in required.items()))


def legend_lines():
    return [Line2D([],[],color=TEAL,marker="o",label="Dreaming",lw=2,ms=4),
            Line2D([],[],color=RUST,marker="s",ls="--",label="Text only",lw=1.8,ms=4)]


def save_figure(fig, name, out):
    fig.savefig(out/name, dpi=220, bbox_inches="tight", pad_inches=.10, facecolor="white")
    plt.close(fig)


def figure_timeline(out):
    """Show each source lesson and how its real text enters the two experimental branches."""
    fig, (past, short) = plt.subplots(2,1,figsize=(9.2,3.15),gridspec_kw={"height_ratios":[.8,2.1]})
    fig.subplots_adjust(hspace=.26,left=.13,right=.99,bottom=.05,top=.93)
    original = ["code"]*6+["german"]*6+["code"]*2+["mix"]*3+["dutch"]*3+["pubmed"]*6+["french"]+["blend"]*2+["code"]*6+["german"]*3
    for day, domain in enumerate(original,1):
        fractions = [(domain,1.)]
        if domain=="mix":
            dutch = (day-14)/4
            fractions = [("german",1-dutch),("dutch",dutch)]
        elif domain=="blend":
            fractions = [("code",.5),("pubmed",.5)]
        left = day-.48
        for name,fraction in fractions:
            past.add_patch(Rectangle((left,.31),.96*fraction,.34,
                                     fc=DOMAIN_COLORS[name], ec="white",lw=.3))
            left += .96*fraction
        if day in DAYS:
            past.plot(day,.75, marker="v",ms=4.2,color=INK)
    past.set_xlim(.35,38.65); past.set_ylim(-.13,1.08); past.axis("off")
    past.text(-.012,.52,"38-day stream",transform=past.transAxes,ha="right",va="center",fontsize=9.6)
    for day in (1,6,12,18,22,27,32,38):
        past.text(day,.22,str(day),ha="center",va="top",fontsize=8,color=FAINT)
    for i,(orig,domain) in enumerate(zip(DAYS,LESSONS),1):
        short.text(i,1.83,f"Day {i}",ha="center",weight="bold",fontsize=9)
        short.text(i,1.54,f"source {orig}",ha="center",fontsize=8,color=FAINT)
        ys=(.66,) if i==1 else (1.0,.25)
        for y in ys:
            short.add_patch(Rectangle((i-.39,y-.20),.78,.40,fc=DOMAIN_COLORS[domain],ec="white"))
            short.text(i,y,NAMES[domain],ha="center",va="center",fontsize=8.5)
    for y in (1.,.25):
        short.add_patch(FancyArrowPatch((1.39,.66),(1.63,y),arrowstyle="-|>",mutation_scale=9,color=FAINT,lw=.8))
    for y,label in ((1.0,"Dreaming"),(.25,"Text only")):
        short.text(.047,y,label,ha="right",va="center",fontsize=9.2)
    short.text(1,-.07,"One checkpoint",ha="center",fontsize=8,color=FAINT)
    short.set_xlim(.1,7.47); short.set_ylim(-.2,2.05); short.axis("off")
    save_figure(fig,"curriculum.png",out)


def figures(study, comparisons, historical, out):
    """Plot paired effects, common-byte trajectories, the stream and the historical rank sweep."""
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#a4b4b5","text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":FAINT,"ytick.color":FAINT,"axes.titlecolor":INK})
    figure_timeline(out)
    fig,ax = plt.subplots(figsize=(8.8,1.92))
    fig.subplots_adjust(left=.32,right=.97,top=.95,bottom=.28)
    labels=[]
    for j,(scale,idx) in enumerate((("7b",2),("7b",3),("22b",2),("22b",3))):
        r=rowof(comparisons,scale=scale,metric=CONTRASTS[idx].name,unit=UNITS[1])
        labels.append(f"{MODEL[scale]}   ·   day 4 to {CONTRASTS[idx].end}")
        est,lo,hi = (r[k] for k in ("dream_advantage","low95","high95"))
        ax.errorbar(est,3-j,xerr=[[est-lo],[hi-est]],color=TEAL if scale=="7b" else "#42658b",
                    fmt="o" if scale=="7b" else "D",ms=5.5,lw=2,capsize=3)
    ax.axvline(0,color=FAINT,lw=1,ls="--")
    ax.set(yticks=[3,2,1,0],yticklabels=labels, xlabel="Reduction in Dutch forgetting with dreaming (bits per shared UTF-8 byte)")
    ax.set_ylim(-.5,3.5);ax.grid(axis="x",alpha=.15)
    save_figure(fig,"paired-retention.png",out)
    for names,filename,centered in [(LANG,"subject-trajectories.png",False),(GENERAL,"general-trajectories.png",True)]:
        fig,axs=plt.subplots(2,3,figsize=(9.25,4.50 if not centered else 3.85),sharex=True,sharey="all" if centered else "col")
        fig.subplots_adjust(hspace=.27,wspace=.26,left=.09,right=.985,top=.89,bottom=.17)
        for row,scale in enumerate(SCALES):
            for col,subject in enumerate(names):
                ax=axs[row,col]
                if not centered:
                    for day,domain in enumerate(LESSONS,1):
                        if domain==subject: ax.axvspan(day-.48,day+.48,alpha=.46,color=DOMAIN_COLORS[domain],lw=0)
                else:
                    ax.axhline(0,color="#abbdbd",lw=.8)
                for method,style,marker,color in zip(ARMS,("-","--"),("o","s"),(TEAL,RUST)):
                    v=study.scores[scale,method,subject,UNITS[1]]
                    ax.plot(range(8),v-v[0] if centered else v,color=color,ls=style,marker=marker,ms=3.4,lw=1.65)
                ax.set(xticks=range(8),xlim=(-.13,7.15));ax.grid(axis="y",alpha=.17)
                if row==0: ax.set_title(NAMES[subject],fontsize=11,weight="bold")
                if col==0: ax.set_ylabel(MODEL[scale],fontsize=9.3)
                ax.tick_params(labelsize=8)
        fig.legend(handles=legend_lines(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.52,-.005))
        fig.supxlabel("Short curriculum day",y=.085,fontsize=9.3)
        save_figure(fig,filename,out)
    fig,(a,b)=plt.subplots(1,2,figsize=(9.2,2.72))
    fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.25,wspace=.29)
    ranks=[8,16,32,64]
    for ax,measure,title in ((a,"five_final","Five-subject final loss"),(b,"dutch_acquired","Dutch gain during lessons")):
        for arm,key,marker,c,ls in (("Dreaming","dreams","o",TEAL,"-"),("Text only","text","s",RUST,"--")):
            y=[rowof(historical,model="355M",method=f"LoRA {r} {key}")[measure] for r in ranks]
            ax.plot(range(4),y,marker=marker,color=c,ls=ls,lw=2)
        full=rowof(historical,model="355M",method="Nightly dreams")[measure]
        ax.axhline(full,color=FAINT,ls=":",lw=1.4)
        ax.set(xticks=range(4),xticklabels=ranks,title=title,xlabel="Adapter rank");ax.grid(axis="y",alpha=.16)
    a.set_ylabel("Nats per token"); b.set_ylabel("Nats per token")
    fig.legend(handles=[*legend_lines(),Line2D([],[],color=FAINT,ls=":",label="Full-weight dreams")],
               loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.06))
    save_figure(fig,"adapter-ranks.png",out)


class Paper:
    """Lay out a bookmarked report with measured text heights and consistent table widths."""
    def __init__(self, path):
        rl_config.useA85 = False
        for name, filename in (("StudySans","lato/Lato-Regular.ttf"),("StudyBold","lato/Lato-Bold.ttf"),
                               ("StudySerif","dejavu/DejaVuSerif.ttf")):
            pdfmetrics.registerFont(TTFont(name,"/usr/share/fonts/truetype/"+filename))
        pdfmetrics.registerFontFamily("StudySans",normal="StudySans",bold="StudyBold")
        self.c=Canvas(str(path),pagesize=letter,pageCompression=1)
        self.c.setTitle("Dreaming and retention at 7B and 22B")
        self.c.setSubject("Seven-day full-weight transfer and retention compared with historical training schedules and LoRA ranks")
        self.c.setAuthor("Dreaming Transformer research project")
        self.number=0
        self.width=520
        self.left=46

    def p(self, text, size=11.4, lead=None, gap=9, face="StudySans", color=INK):
        """Wrap a paragraph to the content column and advance by its measured height."""
        style=ParagraphStyle("body",fontName=face,fontSize=size,leading=lead or size*1.34,
                             textColor=colors.HexColor(color),spaceAfter=0)
        body=Paragraph(text,style)
        _,h=body.wrap(self.width,800)
        self.y-=h
        body.drawOn(self.c,self.left,self.y)
        self.y-=gap

    def start(self, section, title):
        """Begin a numbered page with a bookmark, running header and main heading."""
        self.number+=1
        c=self.c
        c.bookmarkPage(f"p{self.number}")
        c.addOutlineEntry(title,f"p{self.number}",level=0)
        c.setFillColor(colors.HexColor(TEAL));c.setFont("StudyBold",9)
        c.drawString(self.left,753,"DREAMING TRANSFORMER     /     CONTINUAL LEARNING")
        c.setFillColor(colors.HexColor(FAINT));c.drawRightString(566,753,section.upper())
        c.setStrokeColor(colors.HexColor("#b5c9c7"));c.line(self.left,741,566,741)
        self.y=721
        self.p(title,25,30,10,"StudySerif")

    def head(self, text):
        self.p(text,14.5,17.5,5,"StudyBold")

    def cap(self, text):
        self.p(text,9.5,12.7,10,color=FAINT)

    def img(self, path, max_h=None):
        """Center a proportionally scaled figure within the available column."""
        im=ImageReader(str(path));w,h=im.getSize()
        width=self.width if not max_h else min(self.width,max_h*w/h)
        height=width*h/w;self.y-=height
        self.c.drawImage(im,self.left+(self.width-width)/2,self.y,width=width,height=height)
        self.y-=5

    def table(self, headers, rows, widths, size=9.7, left=(0,), pad=4, gap=10):
        """Wrap and align header and body cells within explicitly sized columns."""
        if abs(sum(widths)-self.width)>.05: raise ValueError((headers,widths))
        def cell(s,i,header):
            style=ParagraphStyle("cell",fontName="StudyBold" if header else "StudySans",fontSize=size,
                                 leading=size+2,alignment=TA_LEFT if i in left else TA_RIGHT,
                                 textColor=colors.HexColor(INK))
            return Paragraph(escape(str(s)).replace("\n","<br/>"),style)
        cells=[[cell(v,i,j==0) for i,v in enumerate(row)] for j,row in enumerate([headers,*rows])]
        table=Table(cells,colWidths=widths)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dcebe7")),
                                   ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f2f6f5")]),
                                   ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),5),
                                   ("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),pad),
                                   ("BOTTOMPADDING",(0,0),(-1,-1),pad)]))
        _,h=table.wrap(self.width,800);self.y-=h;table.drawOn(self.c,self.left,self.y);self.y-=gap

    def end(self, sources):
        """Check the content margin and close the page with its evidence references."""
        if self.y<46: raise ValueError(f"Page {self.number} exceeds its content area: {self.y:.1f}")
        c=self.c;c.setStrokeColor(colors.HexColor("#d4dfdd"));c.line(self.left,39,566,39)
        c.setFillColor(colors.HexColor(FAINT));c.setFont("StudySans",8.5)
        c.drawString(self.left,25,"December 2026    /    "+sources)
        c.drawRightString(566,25,str(self.number));c.showPage()


def introduction(p, study, comparisons, historical, out):
    """Compare both primary outcomes, their acquisition histories and the long-course controls."""
    def c(scale,key,unit=UNITS[0]):
        return rowof(comparisons,scale=scale,metric=CONTRASTS[key].name,unit=unit)
    primary={s:c(s,3) for s in SCALES}
    end=lambda s,m:study.scores[s,m,"dutch",UNITS[1]][7]
    better=lambda x:"reduced" if x>0 else "increased"
    p.start("Executive summary","Dreaming and retention at 7B and 22B")
    p.p("Can a model preserve what it just learned while its training data changes? We trained all weights of OLMo 2 7B and Codestral 22B on the same seven lessons. After one shared German lesson, each model split into nightly dreaming and text-only training. Two Dutch lessons were followed by two biomedical lessons and a return to German. The registered test measures how much held-out Dutch loss rose over those last three days.")
    p.p(f"At 7B, dreaming reduced the rise in Dutch loss by <b>{f(primary['7b']['dream_advantage'])} nats per token</b>. The two arms learned similar amounts during the Dutch lessons. At 22B, dreaming {better(primary['22b']['dream_advantage'])} the subsequent loss rise by <b>{f(abs(primary['22b']['dream_advantage']))} nats per token</b>. Codestral entered with stronger Dutch predictions. Its dreamer gained only {f(c('22b',1)['dream'])} nats during the lessons, and the text-only model’s loss rose {f(-c('22b',1)['text'])} nats during its own Dutch lessons.")
    p.table(["Model","Dutch gain during lessons\nDream / text","Dutch loss rise in gap\nDream / text","Reduction in gap rise\n95% paired interval"],
            [[MODEL[s],f"{signed(c(s,1)['dream'])} / {signed(c(s,1)['text'])}",
              f"{signed(primary[s]['dream'])} / {signed(primary[s]['text'])}",
              f"{signed(primary[s]['dream_advantage'])} {interval(primary[s]['low95'], primary[s]['high95'])}"] for s in SCALES],
            [95,121,123,181],size=10.2)
    p.cap("Native nats per token within each model. Positive acquisition means learning. A positive reduction in the gap rise favors dreaming. Intervals resample 128 paired Dutch passages at the observed training seed.")
    p.img(out/"paired-retention.png",123)
    p.cap("Figure 1. The same comparison in bits per shared byte. Day 6 precedes the return to German. Points are observed effects and bars are 95% paired passage-bootstrap intervals.")
    cross=c("22b minus 7b",3,UNITS[1])
    p.p(f"On the same predicted Dutch bytes, dreaming finished ahead of text at both sizes. Final loss was {f(end('7b','dream'))} versus {f(end('7b','text'))} bits/byte at 7B and {f(end('22b','dream'))} versus {f(end('22b','text'))} at 22B. The 22B dreamer entered the gap far enough ahead to keep an endpoint advantage despite losing more during the gap. The 22B-minus-7B difference in the forgetting benefit was {signed(cross['dream_advantage'])} bits/byte {interval(cross['low95'],cross['high95'])}. Architecture, pretraining, tokenizer and size changed together.")
    old=[rowof(historical,model="7B",method=label,seed=seed)["dutch_gap"] for seed in (0,1)
         for label in ("Text only","Nightly dreams")]
    p.p(f"Across the original 38 days, 7B dreaming cut 18-day Dutch forgetting from {f(old[0])} to {f(old[1])} nats in seed 0 and from {f(old[2])} to {f(old[3])} in seed 1. The short 7B screen reproduces that direction. At 355M, dreaming improved final five-subject loss at all four adapter ranks. The 32B rank-32 dreamer kept half its Dutch lesson gain through 18 days away. Its single trajectory has no text-only control.",size=10.8)
    p.end("Seven-day paired results and the original OLMo study  [1, 2]")


def protocol_page(p, study, out):
    """Describe how models share real data, score the same bytes and fork from a common day."""
    data=study.get("input-manifest.json")
    p.start("Study design","The seven-day curriculum")
    p.p("Both models started from released pretrained weights. The seven short days used original source days 7, 8, 18, 19, 21, 22 and 36 in order. Skipped days supplied zero training. One German day trained a common checkpoint for each model, including Adam’s first and second moments. Each branch then received identical real passages in identical minibatches.")
    p.img(out/"curriculum.png",175)
    p.cap("Figure 2. Each upper cell represents one original day. Triangles mark selected days. The mixed German/Dutch transition and the intervening unselected lessons are omitted from the short course. On the full timeline, grey-blue is code, green German, blue Dutch, gold PubMed and lilac French.")
    p.head("What enters an update")
    p.table(["Input or operation","Shared day and text-only days","Six experimental dreaming days"],
            [["Real data per day","640 original windows, 32 withheld, 608 trained","Same 608 passages and ordered real minibatches"],
             ["Real updates","Three passes, 114 updates of 16 passages","Same 114 updates. Each is followed by a dream update"],
             ["Generated data","64 independent held-out samples for measurement","2,048 training dreams plus 64 held-out samples"],
             ["Additional updates","0","114 interleaved and 160 final dream updates"],
             ["Targets","Next real token","Top 32 bedtime probabilities on 128 positions per dream"]],
            [108,198,214],size=9.7,left=(0,1,2),pad=4)
    p.p("A dream starts from a sampled token. The frozen bedtime model generates a continuation, drops a 16-token burn-in and stores 129 tokens. The learner matches the teacher’s top 32 probabilities. The remaining mass follows its own detached tail. Both models use full-precision Adam at 0.000003, gradient-norm clipping at 1 and BF16 training. The 22B learning rate was transferred from the 7B pilot.")
    p.p(f"Every one of the {data['train_passages']:,} training passages and {data['eval_passages']:,} test passages round-tripped to the same Unicode text. OLMo preserved its original 257-token windows. Codestral used {data['native_length_range']['22b'][0]} to {data['native_length_range']['22b'][1]} tokens per passage, without truncation. Each of eight fixed evaluation banks has 128 document-disjoint passages. Cross-model scores use the same suffix after the first shared nonempty token boundary.",size=10.5)
    p.end("Registered curriculum, input manifest and final verification  [1]")


def subjects_page(p, study, out):
    """Plot all three taught subjects and tabulate the Dutch endpoints across tokenizers."""
    p.start("Seven-day results","Acquisition and the next three lessons")
    p.p("Shading marks days when a subject appeared as real training text. The two curves share their pretrained and day-1 checkpoints. Each point scores the same held-out passages. Within a column, both model panels use the same vertical scale.")
    p.img(out/"subject-trajectories.png",251)
    p.cap("Figure 3. Held-out next-token loss in bits per shared byte. Lower is better. The Dutch peak-learning comparison uses day 4, immediately after the two Dutch lessons. The German return is day 7.")
    p.head("Dutch checkpoints in bits per shared byte")
    rows=[]
    for scale in SCALES:
        for method,label in zip(ARMS,("Dream","Text only")):
            values=study.scores[scale,method,"dutch",UNITS[1]]
            rows.append([MODEL[scale]+" / "+label,*[f(values[d]) for d in (0,2,4,6,7)]])
    p.table(["Model and branch","Pretrained","Before Dutch\nday 2","Last Dutch\nday 4","After PubMed\nday 6","After German\nday 7"],
            rows,[154,66,74,71,82,73],size=9.7)
    gap = lambda s,m: study.scores[s,m,"dutch",UNITS[0]][6]-study.scores[s,m,"dutch",UNITS[0]][4]
    change = lambda m: study.scores["22b",m,"dutch",UNITS[0]][7]-study.scores["22b",m,"dutch",UNITS[0]][6]
    p.p(f"Through the two PubMed days, 7B Dutch loss rose {f(gap('7b','dream'))} nats with dreaming and {f(gap('7b','text'))} with text only. At 22B the rises were almost equal at {f(gap('22b','dream'))} and {f(gap('22b','text'))}. During the German return alone, 22B Dutch loss changed by {signed(change('dream'))} nats with dreams and {signed(change('text'))} with text only. A percentage retained at 22B would divide by a small dreamer gain or by a negative control gain.")
    p.end("Seven-day per-passage measurements  [1]")


def transfer_page(p, comparisons):
    """Present the registered transfer contrasts with their passage-level uncertainty."""
    p.start("Seven-day results","Acquisition, transfer and forgetting")
    p.p("All entries are native nats per token. Transfer is the gain since pretraining before the subject arrives. Acquisition and reacquisition use loss before minus loss after. Gap rows and drift use loss after minus loss before. The last column consistently orients positive values toward dreaming.",size=10.9)
    for scale in SCALES:
        p.head(MODEL[scale])
        rows=[]
        for metric in CONTRASTS:
            r=rowof(comparisons,scale=scale,metric=metric.name,unit=UNITS[0])
            rows.append([metric.name,f"{metric.start} to {metric.end}",signed(r["dream"]),signed(r["text"]),
                         f"{signed(r['dream_advantage'])}  {interval(r['low95'],r['high95'])}"])
        p.table(["Measurement","Days","Dream","Text only","Dream advantage  [95% interval]"],rows,
                [159,47,60,65,189],size=9.35,pad=2.35,gap=10)
    p.cap("Bootstrap intervals resample passages jointly across both branches and both endpoints. General-English drift is an equal-weight mean across WikiText, C4 and Pile, with resampling inside each bank. The table reports single-seed, unadjusted intervals. Dutch forgetting from day 4 to day 7 was the registered primary comparison.")
    p.p("At 7B, dreaming saved 0.288 nats of German loss while German was absent. Its smaller gain on the German return followed that smaller loss. At both sizes the dreamers had lower Dutch loss before the first Dutch lesson than their text-only partners. Both dreamers still ended the two PubMed lessons with slightly worse held-out PubMed loss than when those lessons started.",size=10.8)
    p.end("Prespecified contrasts, seed 0 and 20,000 paired resamples  [1]")


def general_page(p, study, out):
    """Show general-English trajectories and the final absolute score on every bank."""
    p.start("Seven-day results","What happened outside the Dutch lessons?")
    p.p("The eight evaluation sets distinguish protection of general English from gains on recently taught text. Positive values in the figure mean worse predictions than the pretrained model on the same bytes.",size=10.9)
    p.img(out/"general-trajectories.png",206)
    p.cap("Figure 4. Change in bits per shared byte from day 0. The six panels share one vertical scale. Day 1 is the common German checkpoint.")
    p.head("Absolute day-7 loss on each evaluation bank")
    rows=[]
    for subject in (*LANG,"code","french",*GENERAL):
        v=lambda s,m,d:study.scores[s,m,subject,UNITS[1]][d]
        rows.append([NAMES[subject],*[f(x) for s in SCALES for x in (v(s,"dream",0),v(s,"dream",7),v(s,"text",7))]])
    p.table(["Held-out text","7B base","7B dream","7B text","22B base","22B dream","22B text"],
            rows,[104,65,70,63,71,76,71],size=9.8,pad=3)
    p.cap("Lower bits per shared byte are better. German, Dutch and PubMed were taught in the short course. Python and French supply additional out-of-stream probes. All plotted days and native-token denominators are in daily-losses.csv.")
    wins={s:sum(study.scores[s,"dream",k,UNITS[1]][7] < study.scores[s,"text",k,UNITS[1]][7] for k in BANKS) for s in SCALES}
    p.p(f"At day 7, dreaming had lower loss than text-only training on {wins['7b']} of the eight banks at 7B and {wins['22b']} at 22B. Across the three general-English sets, mean loss rose 0.015 versus 0.092 native nats at 7B and 0.094 versus 0.222 at 22B. Dreaming thus preserved more general English in both pairs even though the Dutch retention result differed between them.")
    p.end("Fixed shared-byte evaluation panels  [1]")


def resources_page(p, study, comparisons, long):
    """Relate divergence on generated text to actual four-GPU costs and observed nightly pace."""
    hours=study.times
    p.start("Mechanism and cost","Dream fidelity and GPU time")
    p.p("The bedtime-to-morning test asks how much the learner’s predictions changed on 64 freshly generated passages withheld from training. KL is averaged over predicted positions. Pool entropy and the fraction flagged as degenerate describe the 2,048 training dreams generated each experimental night.")
    rows=[]
    for scale in SCALES:
        for method,label in zip(ARMS,("Dream","Text only")):
            nights=study.days[scale,method][1:]
            vals=[n["bedtime_kl"] for n in nights]
            health=[n["bedtime"]["pool"] for n in nights] if method=="dream" else []
            rows.append([MODEL[scale]+" / "+label,f(mean(vals)),f(min(vals))+" to "+f(max(vals)),
                         f(mean([x["entropy"] for x in health]),2) if health else "–",
                         f"{100*mean(x['degenerate'] for x in health):.2f}%" if health else "–",
                         f(nights[-1]["base_kl"])])
    p.table(["Model and branch","Bedtime KL\nmean","Six-night range","Pool\nentropy","Flagged\ndreams","Base KL\nday 7"],
            rows,[151,66,106,63,66,68],size=9.6)
    p.cap("KL and entropy are in nats per predicted token. A dream is flagged when its distinct-token fraction is below 0.30 or mean entropy exceeds 6. Final base KL uses a separate frozen pretrained reference. At 22B, dreaming lowered mean bedtime KL from 0.219 to 0.062 while final divergence from the pretrained model was slightly higher, 0.402 versus 0.389.")
    p.head("Cost to obtain both trajectories")
    rows=[]
    for scale in SCALES:
        h=hours[scale]; total=sum(h.values())
        rows.append([MODEL[scale],f(h["shared"],2),f(h["dream"],2),f(h["text"],2),f(total,2),f(total/4,2)])
    p.table(["Model","Shared start\nGPU-h","Dream branch\nGPU-h","Text branch\nGPU-h","Pair total\nGPU-h","Occupied\nwall-h"],
            rows,[108,81,88,83,80,80],size=10.)
    old=rowof(long,model="7B",method="Nightly dreams",seed=0)["gpu_hours"]
    s7=sum(hours["7b"].values());s22=sum(hours["22b"].values())
    p.p(f"Four L40S GPUs were allocated per model. The 22B pair occupied {s22/s7:.2f} times the GPU-hours of the 7B pair. Host-sharded FP32 Adam made the 22B job fit on four cards. At 7B, Adam updates ran on GPU and idle moments moved to the host during inference. Each model’s total charges the shared day once and includes worker startup, sampling, evaluation, checkpoint I/O and recovery. Stopped intervals are excluded.")
    p.p(f"The original eight-card, 38-night 7B dreamer cost {old:.2f} GPU-hours. The seven-day 7B pair used {100*s7/old:.1f}% of that compute and {100*(s7/4)/(old/8):.1f}% of its occupied wall time. The new pair includes a full text-only control. The historical 38-night 32B adapter used 71.04 GPU-hours.")
    delta={s:hours[s]["dream"]-hours[s]["text"] for s in SCALES}
    effects={s:rowof(comparisons,scale=s,metric=CONTRASTS[3].name,unit=UNITS[1])["dream_advantage"] for s in SCALES}
    p.p(f"The extra dreaming-branch cost was {delta['7b']:.2f} GPU-hours at 7B and {delta['22b']:.2f} at 22B. Dividing the paired Dutch gap benefit by that extra cost gives {effects['7b']/delta['7b']:+.4f} and {effects['22b']/delta['22b']:+.4f} bits/byte per additional GPU-hour respectively. These ratios describe the delivered runs. The text-only controls received fewer optimizer updates.",size=10.7)
    ends=[datetime.fromisoformat(r["checkpoint_published_utc"]) for r in study.training_rows()
          if r["model"]=="22b" and r["branch"]=="dream"]
    minutes=[(b-a).total_seconds()/60 for a,b in zip(ends,ends[1:])]
    estimate=38*mean(minutes)/60
    p.p(f"<b>38-night 22B estimate.</b> Five successive full dreaming nights took {min(minutes):.0f}–{max(minutes):.0f} minutes apiece, checkpoint to checkpoint. At their mean pace a single 38-night dreamer would take about {estimate:.0f} wall-hours on four L40S GPUs ({estimate*4:.0f} GPU-hours), plus initial setup. This extrapolates the short course to the unmeasured subjects and their token lengths.",size=10.7)
    p.end("Nightly diagnostics, Docker allocation intervals and prior compute ledgers  [1, 2, 6]")


def olmo_history(p, historical, comparisons):
    """Compare the two PubMed days and all complete 7B and 32B long-stream runs."""
    p.start("Historical comparisons","Seven lessons and the 38-night study")
    p.p("The original 7B study used the same tokenizer and evaluation sources. Its German/Dutch transition began on night 15. After the last Dutch lesson on night 20, the next 18 nights included PubMed, French, mixed text, Python and German. The 32B adapter followed this long stream and matched the archived real-data hashes.")
    schedules=("Nightly dreams","Text only","Evening review","Close daytime repeats","Moving teacher, close repeats","Uniform replay")
    rows=[]
    for method in schedules:
        for r in (x for x in historical if x["model"]=="7B" and x["method"]==method):
            label={"Moving teacher, close repeats":"Moving teacher","Close daytime repeats":"Close repeats"}.get(method,method)
            rows.append([f"7B / {label}",r["seed"],signed(r["dutch_acquired"]),signed(r["dutch_gap2"]),
                         signed(r["dutch_gap"]),f(r["dutch_final"]),f(r["five_final"]),f(r["gpu_hours"],1)])
    r=rowof(historical,model="32B")
    rows.append(["32B / LoRA 32 dreams",0,signed(r["dutch_acquired"]),signed(r["dutch_gap2"]),
                 signed(r["dutch_gap"]),f(r["dutch_final"]),f(r["five_final"]),f(r["gpu_hours"],1)])
    p.table(["38-day condition","Seed","Dutch\ngain","2-day\nrise","18-day\nrise","Dutch\nfinal","Five-set\nfinal","GPU-h"],
            rows,[128,33,58,55,58,62,68,58],size=9.25,pad=2.65)
    p.cap("Nats per native token. Dutch gain is night 14 minus 20. Gap rises are nights 22 and 38 minus night 20. Five-set final is the equal-weight mean for Python, German, Dutch, PubMed and French. Only three of these subjects are taught on the short stream. Rows identify individual seeds.")
    p.head("The two PubMed lessons provide the closest bridge")
    short=rowof(comparisons,scale="7b",metric=CONTRASTS[2].name,unit=UNITS[0])
    seed0_d=rowof(historical,model="7B",method="Nightly dreams",seed=0)
    seed0_t=rowof(historical,model="7B",method="Text only",seed=0)
    seed1_d=rowof(historical,model="7B",method="Nightly dreams",seed=1)
    seed1_t=rowof(historical,model="7B",method="Text only",seed=1)
    p.p(f"The reduced 7B course saved {f(short['dream_advantage'])} nats of Dutch loss rise through the two PubMed lessons. In the long course, the corresponding savings were {f(seed0_t['dutch_gap2']-seed0_d['dutch_gap2'])} and {f(seed1_t['dutch_gap2']-seed1_d['dutch_gap2'])}. The seed-0 short pair replays the original dreamer’s ordered real minibatches for those days. Earlier exposure, checkpoint state and the historical control’s minibatch schedule differ.")
    p.p("Evening review preserved long-course 7B acquisition and retention close to nightly dreaming. The moving teacher’s negative gap rises followed negative Dutch acquisition in both seeds. Uniform replay spent virtually the same GPU-hours as nightly dreaming and gave back substantially more Dutch skill. That comparison changes the new-text practice schedule as well as the rehearsal material.")
    p.p("The 32B adapter ended with better absolute Dutch loss than the 7B full-weight dreamer. It kept 50.0% of its lesson gain through the gap, compared with 89.7% and 91.9% for 7B. The single 32B dreaming seed has no corresponding text-only trajectory.",size=10.5)
    p.end("38-day OLMo trajectories and matched replay ledger  [2, 6]")


def gpt_history(p, historical):
    """Compare full-weight GPT-2 schedules, equal-budget policies and rolling teachers."""
    p.start("Historical comparisons","Full-weight GPT-2 and equal-budget alternatives")
    p.p("These 38-day GPT-2 runs use the earlier Dutch corpus and GPT-2 tokens. Within each group the same held-out texts are scored throughout. Absolute per-token losses across GPT-2 and OLMo have different denominators. The 355M methods include experiments that changed the replay policy or the geometry of the updates.")
    orders={"124M":["Nightly dreams","Text only","Close daytime repeats","Moving teacher, close repeats"],
            "355M":["Nightly dreams","Evening review","Uniform replay","Streaming RoD","Fixed-rank OSFT",
                    "Rolling teacher 776","Rolling teacher 1552"]}
    rows=[]
    for model,methods in orders.items():
        for method in methods:
            group=[r for r in historical if r["model"]==model and r["method"]==method]
            for r in group:
                label=method.replace("Moving teacher, close repeats","Moving teacher").replace("Rolling teacher ","Rolling ")
                rows.append([f"{model} / {label}",r["seed"],signed(r["dutch_acquired"]),signed(r["dutch_gap"]),
                             signed(r["dutch_clean_gap_after22"]),f(r["five_final"]),f(r["gpu_hours"],2)])
    p.table(["Condition","Seed","Dutch\ngain","Rise\n20 to 38","Rise\n22 to 38","Five-set\nfinal","GPU-h"],
            rows,[155,34,66,67,69,72,57],size=9.35,pad=2.9)
    p.cap("Dutch gain is night 14 minus 20. Rolling variants reread old Dutch on days 21 and 22. Their clean no-Dutch interval starts at night 22. For the four 124M validation rows and the 355M evening-review replication, GPU-hours sum nightly elapsed time. Other rows use worker or published budget ledgers.")
    p.head("What the matched 355M budget bought")
    p.p("Nightly dreaming, streaming Replay on Demand (RoD), fixed-rank orthogonal subspace fine-tuning (OSFT), and uniform replay each occupied about 61 L40S minutes. Their final means were 2.903, 3.129, 3.157 and 4.111 nats/token respectively. RoD learned strongly on arrival and selected only 53 old-text slots out of 102,816. OSFT refreshed half of each projection’s singular directions daily and used its budget for new text. Closely matched time allowed very different amounts and kinds of practice.")
    p.p("The rolling schedules revisited real data on later days. Both teacher time constants preserved the post-rereading Dutch level well in both seeds. In a separate three-day OSFT development switch, seven German passes instead of three improved final German loss by 0.053 and worsened Dutch by 0.054 nats after identical follow-up training. That probe used 32 held-out passages per language.",size=10.6)
    p.end("GPT-2 replications, rolling teachers and replay / OSFT controls  [3, 4]")


def lora_page(p, historical, out):
    """Compare official adapter pairs at all four ranks with their full-weight reference."""
    p.start("Historical comparisons","How adapter rank changed the result")
    p.p("At GPT-2 355M, each rank had a dreaming and a text-only run on the same official passages. Each arm’s rate was selected on a separate development bank. The full-weight dreaming run supplies a reference on the same stream.")
    p.img(out/"adapter-ranks.png",175)
    p.cap("Figure 5. At left, lower final loss is better. At right, larger gain means more learning before Dutch disappeared. Dotted lines give the full-weight dreaming reference on both panels.")
    res=read("docs/lora-r8-355m/results.json")
    rows=[]
    for rank in (8,16,32,64):
        d,t=[rowof(historical,model="355M",method=f"LoRA {rank} {key}") for key in ("dreams","text")]
        rates=[res["selection"][f"lora{rank}_{arm}"]["rate"] for arm in ("free","nodream")]
        rows.append([str(rank),f(res["resources"][f"Rank-{rank} dreams"]["trainable_parameters"]/1e6,2),
                     " / ".join(f"{r:.0e}" for r in rates),f(d["five_final"])+" / "+f(t["five_final"]),
                     signed(t["five_final"]-d["five_final"]),signed(d["dutch_gap"])+" / "+signed(t["dutch_gap"]),
                     f(d["gpu_hours"],2)+" / "+f(t["gpu_hours"],2)])
    p.table(["Rank","Trainable\nmillions","LR\nD / T","Five-set final\nD / T","Final\nbenefit","Dutch gap rise\nD / T","GPU-h\nD / T"],rows,[36,59,90,101,62,97,75],size=9.15)
    p.cap("D is dreaming and T is text only. Benefit is T minus D on final five-subject mean loss. Rows are seed 0. The calibration register includes all 34 development fits separately from the official comparisons.")
    p.p("Dreaming improved the final five-subject score at each rank. At ranks 8 and 16, the dreaming model gave back more Dutch loss in absolute terms than its text-only partner after learning substantially more Dutch. At ranks 32 and 64, dreaming both learned at least as much and gave back less. Endpoint advantage and protection of an equal-sized gain answer different questions.")
    p.p("The long OLMo 2 32B run updated 268.4 million LoRA parameters at rank 32 and a transferred rate of 0.0001. GPT-2 355M rank 32 updated 12.58 million. At 32B both the stronger base and seven projection targets per block change the comparison. There is no within-32B rank sweep, and the new 22B study updates a different pretrained model in full.",size=10.7)
    p.end("GPT-2 adapter development and official runs, OLMo 32B adapter  [5, 6]")


def pilot_page(p, switch, pilot):
    """Compare the earlier paired switch, learning-rate sweep and Dutch source screens."""
    p.start("Historical comparisons","Two shorter OLMo controls")
    p.head("One Dutch lesson followed by two German lessons")
    p.p("The earlier switch gave all four branches the same Dutch checkpoint within a seed. Both replay schedules spent the dreamer’s training-time budget on stored real text. The table averages two seeds. Negative Dutch loss rise means that predictions improved during German training.",size=10.9)
    rows=[]
    for name in ("Nightly dreams","Text only","Replay, interleaved","Replay, final block"):
        group=[r for r in switch if r["method"]==name]
        v=lambda k:mean(r[k] for r in group)
        rows.append([name,signed(v("dutch_gap")),signed(v("german_acquired")),f(v("dutch_final")),
                     f(v("german_final")),f(v("training_gpu_hours"),2)])
    p.table(["After the switch","Dutch loss\nrise","German\ngain","Dutch\nfinal","German\nfinal","Training\nGPU-h"],rows,
            [143,83,74,72,72,76],size=9.7)
    p.cap("Costs cover the two German lessons, excluding common acquisition, setup and evaluation. Replay drew repeatedly from a small archive. This design tests a different two-day gap from the seven-day study’s PubMed interference.")
    p.head("Six Python days followed by three German days")
    p.p("The full-weight rate pilot compared the same pretrained 7B model at three update sizes. It used an earlier Dutch evaluation set. The table uses code, German and general English, the direct outcomes of this course.",size=10.9)
    rows=[]
    for rate in (3e-6,1e-5,3e-5):
        for method in ("Nightly dreams","Text only"):
            r=rowof(pilot,rate=rate,method=method)
            rows.append([f"{rate:.0e}",method,signed(r["code_change"]),signed(r["german_acquired"]),
                         signed(r["wiki_drift"]),f(r["gpu_hours"],1)])
    p.table(["Rate","Method","Python rise\n0 to 6","German gain\n6 to 9","WikiText rise\n0 to 9","GPU-h"],
            rows,[55,115,96,103,98,53],size=9.55,left=(0,1),pad=3)
    p.p("At the rate later used for both short full-weight models, dreaming reduced English drift and improved German acquisition in the pilot. At 0.00003 the dreaming model’s WikiText loss rose more than the control’s. The rate was tested on OLMo and transferred to Codestral.")
    p.p("On the original Dutch source, one-day 7B gains were only 0.010 and 0.012 nats. The newer Dutch corpus cleared the 0.05-nat learning threshold in both seeds. Julia cleared it in one seed, and the biomedical and French candidates cleared it in neither. Selecting Dutch for measurable 7B learning limits inference about general size trends. The condition register includes both source screens and all six one-day schedule timings.",size=10.6)
    p.end("Two-seed retention switch, nine-day rate pilot and source probes  [7]")


def original_page(p, originals):
    """Present the 13 aggregate schedules preserved in the original specification."""
    p.start("Historical comparisons","The original GPT-2 schedule series")
    p.p("The original project specification preserves multi-seed averages for several schedules that have no complete local seed-level Dutch curves. The table uses the measures actually preserved. The local replications on page 8 provide individual trajectories for a subset. Seed-level repeats of an earlier reference should not be counted as extra independent comparisons.")
    label={"at night, with dreams":"Nightly dreams","at night, no dreams":"Text only",
           "by day, microsleeps, morning anchor":"Microsleeps, morning teacher",
           "by day, evening block (bunched)":"Closely spaced repeats + evening",
           "by day, moving average, 2 days":"Moving teacher, 2 days",
           "by day, moving average, 4 days":"Moving teacher, 4 days",
           "the same, shuffled repeats":"Evening block, shuffled repeats",
           "once by day, evening passes":"Single pass + evening review"}
    rows=[]
    for r in originals:
        rows.append([r["model"],label[r["method"]],f(r["five_first_endpoint"]),signed(r["five_endpoint_rise"]),
                     f(r["general_web_end"]),f(r["base_dream_kl"]),f(r["mean_same_day_gain"])])
    p.table(["Size","Schedule","First five\nendpoints","Later\nrise","WikiText\nfinal","Base\nKL","First-day\ngain"],rows,
            [41,179,72,57,62,49,60],size=9.4,left=(0,1),pad=3.3)
    p.cap("Source precision is three decimals. The original reference averaged three seeds at 124M and two at 355M. First five endpoints is the mean loss at each subject’s first teaching endpoint. Later rise is the final five-subject mean minus that mean. Base KL measures predictive divergence on pretrained dreams.")
    p.p("At 355M, plain text-only training and nightly dreaming reached first-phase mean losses of 2.949 and 2.870. Their later rises were 0.207 and 0.041. The two-day moving teacher had a negative later rise after reaching a much weaker first-phase score of 3.171. The same acquisition/retention distinction matters in the new 22B results.")
    p.p("The GPT-2 replications rebuilt the Run 31 data. They reproduced the reference means within the project’s numerical tolerance. The legacy GPT-2 stream had no identical held-out windows and did contain shared 32-token fragments. The newer OLMo source build used stricter overlap screening.",size=10.6)
    p.end("Original 124M and 355M reference means, Appendix A Table 6  [8]")


def scope_page(p, instruction):
    """Compare the independent answer-generation studies on their own scoring scale."""
    p.start("Scope of the evidence","When the outcome is an answer")
    p.p("The instruction-learning studies asked whether GPT-2 124M could still answer tasks after later tasks arrived. They score generated answers by ROUGE-L, the overlap of the longest common subsequence with a reference answer. Higher scores mean better answers. Each column averages two held-out task orders on the expanded evaluation panel.")
    policies = (("sequential","Sequential text"),("dream-quarter","Dreaming, quarter dose"),
                ("dream-full","Dreaming, full dose"),("replay-quarter","Real replay, lower budget"),
                ("replay-full","Real replay, higher budget"),("extra-current","Extra current-task passes"))
    rows = []
    for policy, name in policies:
        values = [rowof(instruction, method=policy, training_examples_cap=cap,
                        benchmark=f"{length} instruction tasks, expanded panel")["final_answer_score"]
                  for length,cap in ((19,100),(38,100),(38,500))]
        rows.append([name, *[f(v,2) for v in values]])
    p.table(["Policy","19 tasks\nUp to 100 examples","38 tasks\nUp to 100 examples",
             "38 tasks\nUp to 500 examples"],rows,[169,117,117,117],size=10.)
    p.cap("Units are final answer-score points out of 100. The 19-task and 38-task studies use different task streams. The 38-task studies share prompts and order across example caps. The replay and dream doses use study-specific budgets.")
    p.p("Real replay led dreaming on both instruction-stream lengths. On the 38-task stream both dream doses beat sequential learning at both example caps. The 19-task optimizer control raised the pooled final dreaming score from 37.28 to 40.77 by resetting Adam’s first moment before final consolidation. The two longer instruction studies used that reset. The seven-day language models use continuous Adam state.")
    p.head("How far the seven-day comparison reaches")
    p.p("The paired branches isolate the effect of adding the registered dreaming schedule to the same real updates within each base model. They also change training time and the number of updates. Equal-time replay has been measured at 355M and 7B in other streams. Its ranking on a seven-day Codestral run remains open.")
    p.p("Both short model pairs use seed 0. Their confidence intervals cover passage variability at those trained weights. The Dutch source was originally selected for measurable learning at 7B. Codestral has different pretraining, a different tokenizer and a transferred learning rate. A size-only scaling law would require more controls.")
    p.p("Two other project campaigns use distinct scoring rules. TRACE used 50 recurring task arrivals and all four policies missed a registered competence bound on both confirmation schedules. OAKS-BABI scored acquisition of dated facts and answer states. Their native results and the instruction source tables are indexed on page 14.",size=10.6)
    p.end("Instruction streams, optimizer control and separate competence campaigns  [9]")


def glossary_page(p):
    """Define the terms in the order needed to read the experimental tables."""
    p.start("Reading guide","Glossary")
    entries = [
        ("Passage, native token and suffix", "A passage is a fixed piece of source text. A tokenizer splits it into model-specific tokens. The shared suffix begins after a nonempty prefix whose text ends on a token boundary for both models. Every scored suffix then contains identical bytes."),
        ("Evaluation bank and loss", "A bank is a fixed set of held-out passages from one corpus. Cross-entropy adds the negative natural logs of the probabilities assigned to observed next tokens and divides by their count. For bits per shared byte, sum suffix loss and divide by its UTF-8 byte count and ln(2). Lower is better."),
        ("Curriculum day, seed and fork", "A day is a block of training updates on the named source. A seed selects random draws. A fork gives the two branches exactly the same model, optimizer and completed first day. The pretrained checkpoint is day 0."),
        ("Full-weight updates, Adam and LoRA", "Full-weight training can change every parameter. Adam maintains an estimate of the gradient and its squared magnitude for each trainable parameter. LoRA freezes the base and learns two smaller matrices per target projection. Their inner dimension is the adapter rank."),
        ("Checkpoint and resumption", "Four rank files per checkpoint preserve model weights and both Adam moments. A cursor records the next update. Both models were paused, restarted from disk and verified to advance. The cluster retains the common fork and both final branch checkpoints for each model."),
        ("Bedtime teacher, dream and KL", "The bedtime teacher freezes the predictor before a lesson. A dream is text sampled from it. Dream updates train the learner to match the teacher’s probabilities. KL divergence measures how far the learner’s distribution moves from the teacher’s distribution on held-out draws. Zero means identical predictions."),
        ("Nightly, daytime, evening and rolling schedules", "Nightly dreaming interleaves generated practice with real updates and finishes with a dream block. Microsleeps divide dreaming into short blocks during the day. Evening review revisits real text at day’s end. Close repeats group real passes together. A moving teacher averages successive weights. The rolling schedules combine a moving teacher with later rereading."),
        ("Real replay, RoD and OSFT", "Real replay draws previous training text. Uniform replay draws from an archive. Replay on Demand decides when to use old text. Orthogonal subspace fine-tuning restricts some parameter directions when fitting new text. The historical fixed-rank variant refreshed those subspaces daily."),
        ("Transfer, acquisition and forgetting", "Forward transfer measures change before a subject is taught. Acquisition is the loss drop during its own lessons. Backward transfer is later change on a previously taught subject. Gap rise is a signed measure of forgetting. A negative rise means the subject improved while away."),
        ("Paired interval and GPU-hour", "The paired bootstrap redraws held-out passages and keeps the same drawn passages across checkpoints and methods. The middle 95% of resampled contrasts gives the stated interval. One occupied GPU-hour is one accelerator allocated for one hour. Four GPUs for an hour cost four GPU-hours."),
    ]
    for term, definition in entries:
        p.p(f"<b>{term}.</b> {definition}",size=10.7,lead=14.0,gap=9)
    p.end("Definitions and units for the short and historical studies")


def sources_page(p):
    """Point to the preserved primary evidence and specify how to reproduce the report."""
    p.start("Sources and reproducibility","Where the measurements come from")
    entries = [
      ("[1] Seven-day full-weight pairs", "The registered outcomes and stream are in docs/short-dreaming-benchmark.md. The runtime is documented in docs/seven-day-fullrank.md. The new measurements.tar.gz contains the native-input hashes, model revisions, 26 nightly records, baseline panels, checkpoint receipts, lifecycle events, restart tests and allocation intervals."),
      ("[2] All 38-day OLMo 2 7B schedules", "runs/experiment1 contains both seeds and the original ordered real minibatches. The uniform-replay seed and its timing ledger are in runs/experiment1-uniform-replay. The final OLMo report is docs/experiment1-final-report.pdf."),
      ("[3] GPT-2 replication and rolling teachers", "runs/phase0-evidence/colab contains the 124M and 355M replications. runs/experiment2-355m contains both rolling-teacher time constants and both seeds. The rolling study is summarized in docs/experiment2-355m-report.pdf."),
      ("[4] Equal-budget GPT-2 medium policies", "runs/experiment1-355m contains uniform replay, streaming RoD and fixed-rank OSFT. docs/experiment1-355m/results.json records their budgets alongside the reused nightly dreaming run."),
      ("[5] Adapter ranks", "runs/lora-r8-355m, runs/lora-r16-355m, runs/lora-r32-355m and runs/lora-r64-355m contain development and official fits. docs/lora-r8-355m/results.json records rate selection, trainable parameters and occupied GPU times."),
      ("[6] OLMo 2 32B adapter", "runs/olmo2-32b-lora/seed-0/lora32_free contains the 39 checkpoint evaluations, completion receipt and exact model/input manifest. docs/olmo32-scale/report.pdf describes the comparison with the long OLMo study."),
      ("[7] Short switch, rate pilot and source selection", "The switch outcomes are in runs/retention-switch/summary_with_interleaved.json. runs/phase1-evidence/fp16 contains the rate pilots, original source screen and one-day timings. runs/novelty-candidate-evidence contains the eight candidate source probes."),
      ("[8] Original multi-seed reference", "Appendix A, Table 6 of docs/Dreaming_Transformers_8B_Specification.pdf gives the 13 historical means reproduced on page 11. The registration and replication notes are in docs/phase0_validation.md."),
      ("[9] Answer-generation benchmarks", "See docs/citb-124m/milestone-transfer.csv, docs/citb-124m-500/paired-training-caps.csv and docs/citb-124m-extension/optimizer-selection.json. economics/README.md indexes native TRACE and OAKS-BABI campaign reports."),
    ]
    for title, detail in entries:
        p.p(f"<b>{title}.</b> {detail}",size=10.15,lead=13.55,gap=6.8)
    p.head("Reproduce the tables and figures")
    p.p("From the repository root, run <b>OPENBLAS_NUM_THREADS=1 python scripts/report_seven_comparison.py</b>. It checks the evidence hashes, recomputes every loss and interval, and writes the tables and figures to docs/seven-day-comparison. Each historical row in conditions.csv identifies its primary source. Empty cells indicate an outcome outside that study’s measurements.",size=10.2)
    p.end("Experiment repository and measurement registry")


def build_report():
    """Verify both completed runs, regenerate all quantitative tables and render the paper."""
    study = SevenDay(OUT/"measurements.tar.gz")
    comparisons, historical = list(study.all_contrasts()), long_runs()
    originals, switch, pilot, instruction = reference_means(), switch_runs(), pilot_runs(), instruction_controls()
    conditions = [*study.condition_rows(), *historical, *originals, *switch, *pilot,
                  *calibration_runs(), *schedule_probes(), *source_probes(), *osft_switch(), *instruction]
    write_csv("conditions.csv",conditions)
    write_csv("short-contrasts.csv",comparisons)
    write_csv("daily-losses.csv",study.daily_rows())
    write_csv("nightly-training.csv",study.training_rows())
    figures(study,comparisons,historical,OUT)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    # Bind the release's PDF timestamp and document ID to the last verified scientific result.
    finished = max(datetime.fromisoformat(s["last_event"]["time"]) for s in study.status.values())
    os.environ["SOURCE_DATE_EPOCH"] = str(int(finished.timestamp()))
    paper = Paper(DEST)
    introduction(paper,study,comparisons,historical,OUT)
    protocol_page(paper,study,OUT)
    subjects_page(paper,study,OUT)
    transfer_page(paper,comparisons)
    general_page(paper,study,OUT)
    resources_page(paper,study,comparisons,historical)
    olmo_history(paper,historical,comparisons)
    gpt_history(paper,historical)
    lora_page(paper,historical,OUT)
    pilot_page(paper,switch,pilot)
    original_page(paper,originals)
    scope_page(paper,instruction)
    glossary_page(paper)
    sources_page(paper)
    paper.c.save()
    print(f"Saved {paper.number} pages, {len(conditions)} condition rows and {len(comparisons)} paired contrasts.")


if __name__ == "__main__":
    build_report()
