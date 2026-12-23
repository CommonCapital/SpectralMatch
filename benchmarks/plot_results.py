"""Regenerate README figures from the synthetic corpus and saved benchmark.
Run from the repository root: python -m benchmarks.plot_results
Requires matplotlib in addition to the project dependencies.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from spectral_match.fingerprint import FFT, HOP, RATE, SCALE, fingerprint
from benchmarks.run import synth

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/images"
OUT.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GRID = "#ffffff", "#13233a", "#47566b", "#dce4ee"
BLUE, TEAL, ORANGE = "#4064af", "#007c83", "#de783a"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "figure.facecolor":BG,
                     "axes.facecolor":BG, "text.color":INK, "axes.labelcolor":INK,
                     "xtick.color":MUTED, "ytick.color":MUTED,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":GRID, "savefig.facecolor":BG})

def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)

def architecture():
    fig, ax = plt.subplots(figsize=(11.7,5.5))
    ax.set_xlim(0,12); ax.set_ylim(0,6); ax.axis("off")
    ax.text(.1,5.75,"From sound to song identity",fontsize=23,weight="bold")
    ax.text(.1,5.32,"Deterministic signal processing • no model training", fontsize=12, color=MUTED)
    def block(x,y,w,h,title,sub,color=BLUE):
        rect=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.05,rounding_size=.12",
                            facecolor="#f3f7fc" if color==BLUE else "#e8f6f5",
                            edgecolor=color,linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x+w/2,y+h*.67,title,ha="center",va="center",fontsize=12,weight="bold",color=color)
        ax.text(x+w/2,y+h*.29,sub,ha="center",va="center",fontsize=9.5,color=INK)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=17,lw=1.6,color=MUTED))
    for x,title,sub in [(0.1,"Decode audio","11.025 kHz mono"),(3.1,"STFT","Hann window · FFT"),
                        (6.1,"Spectral peaks","Local maxima"),(9.1,"Landmark pairs","f₁ · f₂ · Δt")]:
        block(x,3.65,2.65,1.05,title,sub)
    for x in [2.75,5.75,8.75]: arrow((x,4.17),(x+.35,4.17))
    ax.text(.1,3.17,"Shared feature extraction for reference tracks and query clips",color=MUTED,fontsize=10)
    block(9.1,1.75,2.65,1.05,"Qdrant","Store reference vectors",TEAL)
    block(6.1,1.75,2.65,1.05,"Fuzzy retrieval","Neighbor distance",TEAL)
    block(3.1,1.75,2.65,1.05,"Offset voting","Aligned landmark pairs",TEAL)
    block(.1,1.75,2.65,1.05,"Song or no match","ID · start offset",TEAL)
    arrow((10.4,3.65),(10.4,2.80))
    for x in [9.1,6.1,3.1]: arrow((x,2.27),(x-.35,2.27))
    ax.text(7.42,1.12,"Query vectors",color=MUTED,fontsize=10,ha="center")
    arrow((7.42,1.36),(7.42,1.73))
    ax.text(.1,.55,"Reference track metadata and anchor timestamps travel with each vector.",fontsize=11,color=MUTED)
    save(fig,"architecture.png")

def spectrogram():
    x=synth(2,seconds=5)
    lm=fingerprint(x)
    raw=np.rint(lm.vectors*SCALE).astype(int)
    points=set()
    for t,(f1,f2,dt) in zip(lm.frames,raw):
        points.add((int(t),f1)); points.add((int(t+dt),f2))
    points=np.array(sorted(points))
    windows=np.lib.stride_tricks.sliding_window_view(x,FFT)[::HOP]
    db=20*np.log10(np.maximum(np.abs(np.fft.rfft(windows*np.hanning(FFT),axis=1)),1e-8))
    db-=db.max()
    fig,axs=plt.subplots(2,1,figsize=(11,6.5),sharex=True,layout="constrained")
    fig.suptitle("From Fourier spectrum to landmark constellation",fontsize=19,weight="bold",x=.05,ha="left")
    im=axs[0].pcolormesh(np.arange(len(db))*HOP/RATE,np.arange(db.shape[1])*RATE/FFT,db.T,
                        shading="auto",vmin=-65,vmax=0,cmap="magma")
    axs[0].set_ylim(0,4500); axs[0].set_title("STFT · synthetic track 2",loc="left",weight="bold")
    axs[0].set_ylabel("Frequency (Hz)")
    cb=fig.colorbar(im,ax=axs,pad=.012,shrink=.83); cb.set_label("Relative magnitude (dB)")
    axs[1].scatter(points[:,0]*HOP/RATE,points[:,1]*RATE/FFT,s=13,c=BLUE,alpha=.75,label="Paired spectral peak")
    idx=np.flatnonzero((lm.frames*HOP/RATE>.8)&(lm.frames*HOP/RATE<1.2))[0]
    t=lm.frames[idx]; f=raw[idx,0]
    same=np.flatnonzero((lm.frames==t)&(raw[:,0]==f))[:4]
    for j in same:
        a,b,dt=raw[j]
        axs[1].plot([t*HOP/RATE,(t+dt)*HOP/RATE],[a*RATE/FFT,b*RATE/FFT],c=ORANGE,lw=1.6)
        axs[1].scatter((t+dt)*HOP/RATE,b*RATE/FFT,c=ORANGE,s=32,zorder=4)
    axs[1].scatter(t*HOP/RATE,f*RATE/FFT,c=TEAL,s=70,zorder=5,marker="D",label="Example anchor")
    axs[1].set_ylim(0,4500); axs[1].set_xlim(0,5)
    axs[1].set_title("Extracted fingerprint endpoints · one anchor with example targets",loc="left",weight="bold")
    axs[1].set_xlabel("Time (seconds)"); axs[1].set_ylabel("Frequency (Hz)")
    axs[1].grid(alpha=.22); axs[1].legend(loc="upper right",ncol=2,frameon=False,fontsize=9)
    save(fig,"spectral_landmarks.png")

def benchmark():
    r=json.loads((ROOT/"benchmarks/results.json").read_text())
    keys=["clean","gain_change","white_noise_8dB","pitch_shift_0.4pct","slight_speed_change"]
    labels=["Clean","Gain ×0.17","Noise · 8 dB SNR","Pitch · +0.4%","Speed · +0.3%"]
    exact=np.array([r["exact_cases"][k]["votes"] for k in keys])
    fuzzy=np.array([r["cases"][k]["votes"] for k in keys])
    y=np.arange(len(keys))
    fig,ax=plt.subplots(figsize=(10.8,5.0))
    fig.subplots_adjust(left=.22,right=.92,top=.81,bottom=.28)
    fig.text(.07,.94,"More aligned fingerprints under distortion",fontsize=21,weight="bold")
    fig.text(.07,.875,"Controlled benchmark · same features and temporal voting",color=MUTED,fontsize=12)
    ax.barh(y-.18,exact,.30,color="#8da1bb",label="Exact hash baseline")
    ax.barh(y+.18,fuzzy,.30,color=TEAL,label="SpectralMatch")
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,1220)
    ax.set_xlabel("Aligned fingerprint votes"); ax.grid(axis="x",color=GRID); ax.set_axisbelow(True)
    for i,(a,b) in enumerate(zip(exact,fuzzy)):
        ax.text(a+15,i-.18,str(a),va="center",fontsize=10,color=MUTED)
        ax.text(b+15,i+.18,f"{b}  ·  {b/a:.2f}×",va="center",fontsize=10,weight="bold",color=TEAL)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,frameon=False)
    fig.text(.07,.035,"Four synthetic reference tracks. Both methods recognized every known query. Not a commercial Shazam test.",fontsize=9.5,color=MUTED)
    save(fig,"benchmark_comparison.png")

if __name__=="__main__":
    architecture()
    spectrogram()
    benchmark()
