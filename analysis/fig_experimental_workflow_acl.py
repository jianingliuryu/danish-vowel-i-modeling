"""Generate the study overview as a vector PDF; no experimental data are modified."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def draw(out):
    fig, ax = plt.subplots(figsize=(7.1, 4.35))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 710), ylim=(0, 435))
    ax.axis("off")
    dark = "#000000"
    def box(x,y,w,h,body,size=8.5,frame=False):
        if frame:
            ax.add_patch(Rectangle((x,y),w,h,facecolor="white",edgecolor=dark,linewidth=.65,zorder=2))
        ax.text(x+w/2,y+h/2,body,ha="center",va="center",fontsize=size,
                color=dark,linespacing=1.28,zorder=3)
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",
                      mutation_scale=8,linewidth=.75,color=dark,shrinkA=0,
                      shrinkB=0,zorder=1))
    def line(x1,y1,x2,y2):
        ax.plot([x1,x2],[y1,y2],color=dark,lw=.75,zorder=1)

    # Common lexical resource; each experiment uses its own task/scoring protocol.
    box(83,380,544,44,
        "Danish pronunciation lexicon  |  Orthographic $i$\n39,478 target occurrences · 29,891 word forms · 25 original labels",
        frame=True,size=9.4)
    cols=[14,250,486]
    w=210
    centers=[x+w/2 for x in cols]
    line(355,380,355,369)
    line(centers[0],369,centers[2],369)
    for c in centers: arrow(c,369,c,358)
    heads = ["Experiment 1 · Lexical classifiers",
             "Experiment 2 · Prompted LLMs",
             "Experiment 3 · Generated speech"]
    for x,s in zip(cols,heads):
        box(x,332,w,26,s,size=9.2)
        line(x+6,334,x+w-6,334)
    # Titles describe branches, not extra processing stages.
    # Exp. 1 + 2 share folds, but prompts do not use stress.
    box(cols[0],271,w,52,"Marked word / local spelling context\nStress features (where used)\nWord-grouped five-fold CV")
    box(cols[1],271,w,52,"Marked word + prompt\nTraining-fold examples (when used)\nCharCNN folds; no stress input")
    box(cols[2],271,w,52,"Word in carrier sentence\nFour TTS models\nShared reference voice")
    for c in centers[:2]: arrow(c,271,c,261)
    box(cols[0],217,w,44,"SVM · CharCNN · XLM-R\nOut-of-fold predictions",frame=True,size=9)
    box(cols[1],217,w,44,"Five LLMs · four prompt conditions\nMultiple-choice label scoring",frame=True,size=8.7)
    # Human data are passed through recognizers, not TTS.
    box(cols[2],217,100,44,"Generated audio",frame=True)
    box(cols[2]+110,217,100,44,"NST / DDO\nhuman audio",frame=True)
    arrow(cols[2]+50,271,cols[2]+50,261)
    # Branch 3 merges recordings for the same recognizer and alignment protocol.
    for cx in [cols[2]+50,cols[2]+160]: line(cx,217,cx,207)
    line(cols[2]+50,207,cols[2]+160,207)
    arrow(centers[2],207,centers[2],198)
    arrow(centers[0],217,centers[0],198)
    arrow(centers[1],217,centers[1],198)
    box(cols[0],144,w,54,"25 narrow phonetic labels\nCharCNN: variant re-evaluation")
    box(cols[1],144,w,54,"Nine-label predictions\nCharCNN re-scored to nine labels")
    box(cols[2],144,w,54,"Four DanPASS recognizers\nTarget alignment; vowel scoring\nCharCNN re-scored to vowel quality",frame=True)
    for c in centers: arrow(c,144,c,132)
    box(cols[0],90,w,42,"Context consistency\nFrom training folds")
    box(cols[1],90,w,42,"Context consistency\nFrom training folds")
    box(cols[2],90,w,42,"Leave-one-out consistency\nConfusion and DDO baselines")
    for c in centers: arrow(c,90,c,75)
    box(14,17,682,58,"Shared analysis of pronunciation errors\nAccuracy · Context-conditioned consistency · Major/minor error rates\nDirection of minor errors toward the contextual dominant value",
        frame=True,size=9.2)
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/"fig_experimental_workflow_acl.pdf",facecolor="white",bbox_inches="tight",pad_inches=.05)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="figures")
    draw(Path(p.parse_args().out))
