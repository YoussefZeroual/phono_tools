import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import (AutoFeatureExtractor, AutoImageProcessor, AutoModel,
                          AutoModelForAudioClassification,
                          AutoModelForImageClassification, ClapModel)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 32
MIN_LEN = 400  # hard floor for wav2vec2/HuBERT/WavLM: conv stack needs >= 400 samples (25 ms at 16 kHz)


PRESETS = [
    "facebook/convnext-tiny-224",
    "facebook/dinov2-base",
    "openai/whisper-small",
    "facebook/wav2vec2-xls-r-300m",
    "facebook/hubert-base-ls960",
    "microsoft/wavlm-base-plus",
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    "laion/clap-htsat-unfused",
]


def kind_of(name):
    n = name.lower()
    if "dinov2" in n:
        return "dino"
    if "whisper" in n:
        return "whisper"
    if "clap" in n:
        return "clap"
    if "/ast" in n or "audio-spectrogram" in n:
        return "ast"
    if any(k in n for k in ("wav2vec2", "hubert", "wavlm")):
        return "ssl"
    return "image"


def load_wav(path, sr):
    x, s = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if int(s) != int(sr):
        g = int(np.gcd(int(s), int(sr)))
        x = resample_poly(x, int(sr) // g, int(s) // g).astype("float32")
    return x


# Pixel boxes (left, top, right, bottom) of the waveform / spectrogram panels in the PNGs
# (height 776, frames at x=131..1527). Words / phones / speaker tiers and axes are cut away.
WAVE_BOX = (134, 17, 1525, 115)
SPEC_BOX = (134, 124, 1525, 427)
CROPS = ["both", "spectrogram", "waveform"]


def crop_img(img, mode):
    img = img.convert("RGB")
    if img.height != 776 or img.width < 1528:
        raise ValueError(f"Unexpected PNG size {img.size} (expected height 776): adjust WAVE_BOX / SPEC_BOX")
    if mode == "both":
        a, b = img.crop(WAVE_BOX), img.crop(SPEC_BOX)
        out = Image.new("RGB", (a.width, a.height + b.height), "white")
        out.paste(a, (0, 0))
        out.paste(b, (0, a.height))
    else:
        out = img.crop(WAVE_BOX if mode == "waveform" else SPEC_BOX)
    return out.resize((224, 224))  # squash: a centre-crop would drop most of the wide strip


def pooled(out, layer, pool, final=None):
    """Pooled hidden state of one layer (int; -1 uses `final` if given) or, for layer == "all",
    a list with every layer."""
    hs = out.hidden_states
    if layer == "all":
        res = [pool(h) for h in hs]
        if final is not None:
            res[-1] = pool(final)
        return res
    return pool(final if layer == -1 and final is not None else hs[layer])


def to_np(h):
    return [t.cpu().numpy() for t in h] if isinstance(h, list) else h.cpu().numpy()


def stack(feats):  # list of per-batch arrays -> array; list of per-batch lists -> one array per layer
    if isinstance(feats[0], list):
        return [np.vstack([f[i] for f in feats]) for i in range(len(feats[0]))]
    return np.vstack(feats)


def extract(folder, model_name, progress, layer=-1, crop="both", min_ms=25, pad_ms=25):
    files = sorted(Path(folder).glob("*.png"))
    if not files:
        raise ValueError("No PNG found in folder")
    kind = kind_of(model_name)
    labels, confs, feats = [""] * len(files), [0.0] * len(files), []

    if kind in ("image", "dino"):  # works on the PNGs
        proc = AutoImageProcessor.from_pretrained(model_name)
        cls = AutoModel if kind == "dino" else AutoModelForImageClassification
        model = cls.from_pretrained(model_name).to(DEVICE).eval()
        for i in range(0, len(files), BATCH):
            imgs = [crop_img(Image.open(f), crop) for f in files[i:i + BATCH]]
            inp = proc(imgs, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                if kind == "dino":
                    out = model(**inp, output_hidden_states=True)
                    h = pooled(out, layer, lambda t: t[:, 0], out.last_hidden_state)
                else:
                    out = model(**inp, output_hidden_states=True)
                    h = pooled(out, layer, lambda t: t.mean(dim=(2, 3)) if t.dim() == 4 else t[:, 0])  # CNN: GAP, ViT: CLS
                    conf, idx = out.logits.softmax(-1).max(-1)
                    for j, (c, k) in enumerate(zip(conf.tolist(), idx.tolist())):
                        labels[i + j] = model.config.id2label[k]
                        confs[i + j] = c
            feats.append(to_np(h))
            progress(min(i + BATCH, len(files)), len(files))
        return files, stack(feats), labels, confs

    # audio models: use the wavs matching the PNG names
    wavs = [f.with_suffix(".wav") for f in files]
    miss = [w.name for w in wavs if not w.exists()]
    if miss:
        raise ValueError(f"Missing wav: {miss[0]} (+{len(miss) - 1} more)")
    fe = AutoFeatureExtractor.from_pretrained(model_name)
    sr = fe.sampling_rate
    if kind == "ast":
        model = AutoModelForAudioClassification.from_pretrained(model_name)
    elif kind == "clap":
        model = ClapModel.from_pretrained(model_name)
    else:
        model = AutoModel.from_pretrained(model_name)
    if kind == "whisper":
        model = model.encoder
    model = model.to(DEVICE).eval()
    for i, w in enumerate(wavs):
        x = load_wav(w, sr)
        floor = MIN_LEN if kind == "ssl" else 0
        lo = max(int(min_ms * sr / 1000), floor)  # clips shorter than this ...
        hi = max(int(pad_ms * sr / 1000), floor, lo)  # ... are zero-padded up to this
        if len(x) < lo:
            x = np.pad(x, (0, hi - len(x)))
        with torch.no_grad():
            if kind == "whisper":  # 30 s window, pool only over real audio frames (50 Hz)
                inp = fe(x, sampling_rate=sr, return_tensors="pt").input_features.to(DEVICE)
                n = min(1500, max(1, int(len(x) / sr * 50)))
                out = model(inp, output_hidden_states=True)
                h = pooled(out, layer, lambda t: t[:, :n].mean(1), out.last_hidden_state)
            else:
                inp = fe(x, sampling_rate=sr, return_tensors="pt").to(DEVICE)
                if kind == "ast":
                    out = model(**inp, output_hidden_states=True)
                    h = pooled(out, layer, lambda t: t[:, :2].mean(1))
                    c, k = out.logits.softmax(-1).max(-1)
                    labels[i] = model.config.id2label[int(k)]
                    confs[i] = float(c)
                elif kind == "clap":
                    h = model.get_audio_features(**inp)
                    h = getattr(h, "pooler_output", h)
                    if layer == "all":
                        h = [h]  # no layer structure
                else:
                    out = model(**inp, output_hidden_states=True)
                    h = pooled(out, layer, lambda t: t.mean(1), out.last_hidden_state)
        feats.append(to_np(h))
        progress(i + 1, len(wavs))
    return files, stack(feats), labels, confs


FEATS = ["f0", "F1", "F2", "F3", "CoG", "SD", "skew", "kurt"]
F0_RANGE = (75, 500)  # Hz, pitch search range
FORMANT_MAX = 5500    # Hz, Praat "maximum formant" (about 5500 female / 5000 male)


def acoustic_features(wav, burst=None, win_ms=20, vow_ms=50):
    """Mean f0, mean F1-F3 (Praat) and spectral CoG / SD / skewness / kurtosis.
    burst=None: whole clip. burst=t (s): spectral moments on [t, t+win_ms] (Hamming),
    f0/formants on [t, t+vow_ms]. A feature that cannot be computed is NaN."""
    import parselmouth
    from parselmouth.praat import call
    snd = parselmouth.Sound(str(wav)).convert_to_mono()
    r = dict.fromkeys(FEATS, np.nan)
    if burst is None:
        spec_snd = vow_snd = snd
    else:
        t0 = min(max(burst, 0.0), snd.xmax - 1e-3)
        try:
            spec_snd = snd.extract_part(t0, min(t0 + win_ms / 1000, snd.xmax),
                                        parselmouth.WindowShape.HAMMING, 1.0, False)
            vow_snd = snd.extract_part(t0, min(t0 + vow_ms / 1000, snd.xmax),
                                       parselmouth.WindowShape.RECTANGULAR, 1.0, False)
        except Exception:
            return r
    try:
        pitch = vow_snd.to_pitch(pitch_floor=F0_RANGE[0], pitch_ceiling=F0_RANGE[1])
        r["f0"] = call(pitch, "Get mean", 0, 0, "Hertz")
    except Exception:
        pass
    try:
        fm = vow_snd.to_formant_burg(maximum_formant=FORMANT_MAX)
        for n in (1, 2, 3):
            r[f"F{n}"] = call(fm, "Get mean", n, 0, 0, "Hertz")
    except Exception:
        pass
    try:
        sp = spec_snd.to_spectrum()
        r["CoG"] = call(sp, "Get centre of gravity", 2)
        r["SD"] = call(sp, "Get standard deviation", 2)
        r["skew"] = call(sp, "Get skewness", 2)
        r["kurt"] = call(sp, "Get kurtosis", 2)
    except Exception:
        pass
    return r


def detect_burst(x, sr, hp_hz=1500, frame_ms=3.0, thr_db=8.0):
    """Burst onset in s from the clip start, or None. High-pass the signal, take the short-time
    energy in dB (hop 1 ms) and pick the largest frame-to-frame rise; None if the rise < thr_db."""
    y = sosfiltfilt(butter(4, hp_hz, btype="highpass", fs=sr, output="sos"), x)
    n = max(2, int(frame_ms / 1000 * sr))
    hop = max(1, int(0.001 * sr))
    if len(y) < n + 2 * hop:
        return None
    starts = np.arange(0, len(y) - n + 1, hop)
    cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    db = 10 * np.log10(cs[starts + n] - cs[starts] + 1e-12)
    d = np.diff(db)
    i = int(np.argmax(d))
    if d[i] < thr_db:
        return None
    return (starts[i + 1] + n - hop) / sr  # the new samples of the jumping frame hold the burst


def clip_row(wav, params, manual_ms=None):
    """burst_ms + features of one clip; burst-aligned if params['align'] (NaN if no burst found)."""
    r = {"burst_ms": np.nan}
    if not params["align"]:
        r.update(acoustic_features(wav))
        return r
    if manual_ms is not None:
        t = manual_ms / 1000
    else:
        try:
            x, sr = sf.read(str(wav), dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            t = detect_burst(x, sr, params["hp"], params["frame"], params["thr"])
        except Exception:
            t = None
    if t is None:
        r.update(dict.fromkeys(FEATS, np.nan))
        return r
    r["burst_ms"] = t * 1000
    r.update(acoustic_features(wav, t, params["win"], params["vow"]))
    return r


LR_C = 0.1  # strong L2: few clips, many dimensions


def clip_label(name):
    return "non_pal" if "_non_pal" in name else "pal" if "_pal" in name else None


def wav_props(w):
    """Duration (ms), sample rate, channels, RMS and peak level (dB): what a 'cheating' classifier could use."""
    x, sr = sf.read(str(w), dtype="float32")
    ch = 1 if x.ndim == 1 else x.shape[1]
    x = x if x.ndim == 1 else x.mean(1)
    return [len(x) / sr * 1000, sr, ch, 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12),
            20 * np.log10(np.abs(x).max() + 1e-12)]


def evaluate(X, y, groups):
    """Out-of-fold (balanced accuracy, confusion matrix, scheme) of a logistic regression probe.
    Leave-one-speaker-out if there are >= 2 speakers, else stratified k-fold (optimistic)."""
    X = np.asarray(X, dtype=float)
    clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(C=LR_C, class_weight="balanced", max_iter=2000))
    if len(set(groups)) >= 2:
        pred = cross_val_predict(clf, X, y, groups=groups, cv=LeaveOneGroupOut())
        scheme = "leave-one-speaker-out"
    else:
        k = min(5, int(min(np.unique(y, return_counts=True)[1])))
        if k < 2:
            raise ValueError("Need at least 2 clips per class")
        pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=0))
        scheme = f"{k}-fold, single speaker (optimistic)"
    return balanced_accuracy_score(y, pred), confusion_matrix(y, pred, labels=sorted(set(y))), scheme


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Spectrogram clustering")
        self.geometry("1400x700")
        self.df = None
        self.manual = {}  # file -> manual burst (ms from clip start)
        self.manual_folder = None
        self.folder = tk.StringVar()
        self.model = tk.StringVar(value="facebook/convnext-tiny-224")
        self.k = tk.IntVar(value=5)
        self.layer = tk.IntVar(value=-1)
        self.crop = tk.StringVar(value="both")

        top = ttk.Frame(self)
        top.pack(fill="x", padx=6, pady=6)
        ttk.Button(top, text="Folder…", command=self.pick).pack(side="left")
        ttk.Entry(top, textvariable=self.folder, width=40).pack(side="left", padx=4)
        ttk.Label(top, text="Model").pack(side="left")
        ttk.Combobox(top, textvariable=self.model, values=PRESETS, width=38).pack(side="left", padx=4)
        ttk.Label(top, text="layer (-1=last)").pack(side="left")
        ttk.Spinbox(top, from_=-1, to=48, textvariable=self.layer, width=4).pack(side="left", padx=4)
        ttk.Label(top, text="crop (PNG models)").pack(side="left")
        self.crop_cb = ttk.Combobox(top, textvariable=self.crop, values=CROPS, state="readonly", width=11)
        self.crop_cb.pack(side="left", padx=4)
        self.model.trace_add("write", self.on_model)
        ttk.Label(top, text="n clusters").pack(side="left")
        ttk.Spinbox(top, from_=2, to=100, textvariable=self.k, width=4).pack(side="left", padx=4)
        self.run_btn = ttk.Button(top, text="Run", command=self.run)
        self.run_btn.pack(side="left", padx=4)
        ttk.Button(top, text="Save PNG", command=self.save_png).pack(side="right", padx=2)
        ttk.Button(top, text="Save CSV", command=self.save_csv).pack(side="right", padx=2)

        top2 = ttk.Frame(self)
        top2.pack(fill="x", padx=6)
        self.min_ms = tk.IntVar(value=25)
        self.pad_ms = tk.IntVar(value=25)
        ttk.Label(top2, text="Audio models: zero-pad clips shorter than").pack(side="left")
        self.min_sp = ttk.Spinbox(top2, from_=0, to=5000, textvariable=self.min_ms, width=6)
        self.min_sp.pack(side="left", padx=4)
        ttk.Label(top2, text="ms, up to").pack(side="left")
        self.pad_sp = ttk.Spinbox(top2, from_=0, to=5000, textvariable=self.pad_ms, width=6)
        self.pad_sp.pack(side="left", padx=4)
        ttk.Label(top2, text="ms (wav2vec2/HuBERT/WavLM never go below 25)").pack(side="left")
        self.feat_btn = ttk.Button(top2, text="Acoustic features", command=self.open_features)
        self.feat_btn.pack(side="right")
        self.on_model()

        top3 = ttk.Frame(self)
        top3.pack(fill="x", padx=6)
        self.align = tk.BooleanVar(value=False)
        self.hp_hz = tk.IntVar(value=1500)
        self.frame_ms = tk.DoubleVar(value=3.0)
        self.thr_db = tk.DoubleVar(value=8.0)
        self.win_ms = tk.IntVar(value=20)
        self.vow_ms = tk.IntVar(value=50)
        ttk.Checkbutton(top3, text="Features aligned on burst", variable=self.align).pack(side="left")
        for label, var, lo, hi, inc in [("high-pass Hz", self.hp_hz, 200, 8000, 100),
                                        ("frame ms", self.frame_ms, 0.5, 20, 0.5),
                                        ("threshold dB", self.thr_db, 1, 30, 1),
                                        ("moments window ms", self.win_ms, 5, 200, 5),
                                        ("f0/formants window ms", self.vow_ms, 10, 500, 10)]:
            ttk.Label(top3, text=label).pack(side="left", padx=(10, 0))
            ttk.Spinbox(top3, from_=lo, to=hi, increment=inc, textvariable=var, width=6).pack(side="left", padx=2)

        top4 = ttk.Frame(self)
        top4.pack(fill="x", padx=6)
        self.spk_rx = tk.StringVar(value=r"^(.*?)_\d+_\d+_")
        ttk.Label(top4, text="pal vs non_pal classifier (labels from the file names). Speaker regex, group 1:").pack(side="left")
        ttk.Entry(top4, textvariable=self.spk_rx, width=24).pack(side="left", padx=4)
        self.clf_btn = ttk.Button(top4, text="Classify", command=self.classify)
        self.clf_btn.pack(side="left", padx=4)

        self.status = tk.StringVar()
        ttk.Label(self, textvariable=self.status).pack(fill="x", padx=6)

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=6, pady=6)

        left = ttk.Frame(body)
        cols = ("cluster", "file", "label", "conf")
        self.tree = ttk.Treeview(left, columns=cols, show="headings")
        for c, w in zip(cols, (60, 220, 120, 60)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w)
        sb = ttk.Scrollbar(left, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<<TreeviewSelect>>", self.play)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        body.add(left, weight=1)

        self.fig = Figure(figsize=(6, 5))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.sc = self.annot = None
        self.canvas.mpl_connect("motion_notify_event", self.hover)
        self.canvas.mpl_connect("button_press_event", self.click)
        body.add(self.canvas.get_tk_widget(), weight=2)

        self.spec = ttk.Label(body, anchor="n")
        body.add(self.spec, weight=1)

    def pick(self):
        d = filedialog.askdirectory()
        if d:
            self.folder.set(d)

    def run(self):
        if not self.folder.get():
            return messagebox.showwarning("Missing", "Pick a folder")
        self.run_folder = self.folder.get()
        self.run_btn.state(["disabled"])
        threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        try:
            prog = lambda a, b: self.after(0, self.status.set, f"Classifying {a}/{b}…")
            files, X, labels, confs = extract(self.folder.get(), self.model.get(), prog, self.layer.get(), self.crop.get(),
                                       self.min_ms.get(), self.pad_ms.get())
            k = self.k.get()
            if k > len(files):
                raise ValueError(f"n clusters ({k}) > number of images ({len(files)})")
            self.after(0, self.status.set, "KMeans…")
            km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
            # relabel clusters by size (0 = largest)
            order = pd.Series(km.labels_).value_counts().index.tolist()
            remap = {old: new for new, old in enumerate(order)}
            cl = np.array([remap[c] for c in km.labels_])
            dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
            xy = PCA(n_components=2).fit_transform(X)
            df = pd.DataFrame({
                "cluster": cl, "file": [f.name for f in files], "label": labels,
                "conf": np.round(confs, 4), "dist_to_centroid": np.round(dist, 4),
                "pc1": xy[:, 0], "pc2": xy[:, 1],
            }).sort_values(["cluster", "dist_to_centroid"]).reset_index(drop=True)
            self.after(0, self.show, df)
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
            self.after(0, self.status.set, "Error")
        finally:
            self.after(0, self.run_btn.state, ["!disabled"])

    def show(self, df):
        self.df = df
        self.tree.delete(*self.tree.get_children())
        for r in df.itertuples():
            self.tree.insert("", "end", values=(r.cluster, r.file, r.label, f"{r.conf:.2f}" if r.label else ""))
        self.ax.clear()
        sc = self.ax.scatter(df.pc1, df.pc2, c=df.cluster, cmap="tab10", s=18)
        self.sc = sc
        self.annot = self.ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                                      bbox=dict(boxstyle="round", fc="w"), visible=False)
        self.ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=8)
        self.ax.set_xlabel("PC1")
        self.ax.set_ylabel("PC2")
        self.ax.set_title(f"{len(df)} images, {df.cluster.nunique()} clusters")
        self.fig.tight_layout()
        self.canvas.draw()
        self.status.set("Done")

    def open_features(self):
        if not self.folder.get():
            return messagebox.showwarning("Missing", "Pick a folder")
        self.run_folder = self.folder.get()
        self.fparams = dict(align=self.align.get(), hp=self.hp_hz.get(), frame=self.frame_ms.get(),
                            thr=self.thr_db.get(), win=self.win_ms.get(), vow=self.vow_ms.get())
        if self.run_folder != self.manual_folder:  # manual bursts belong to one folder
            self.manual, self.manual_folder = {}, self.run_folder
        self.feat_btn.state(["disabled"])
        threading.Thread(target=self.feat_work, daemon=True).start()

    def feat_work(self):
        try:
            try:
                import parselmouth  # noqa: F401
            except ImportError:
                raise ValueError("Missing package: pip install praat-parselmouth")
            files = sorted(Path(self.run_folder).glob("*.png"))
            if not files:
                raise ValueError("No PNG found in folder")
            rows = []
            for i, f in enumerate(files):
                w = f.with_suffix(".wav")
                if not w.exists():
                    raise ValueError(f"Missing wav: {w.name}")
                rows.append({"file": f.name, **clip_row(w, self.fparams, self.manual.get(f.name))})
                self.after(0, self.status.set, f"Features {i + 1}/{len(files)}…")
            df = pd.DataFrame(rows)
            df["cluster"] = np.nan
            df["dist"] = np.nan
            self.after(0, self.show_features, df)
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
            self.after(0, self.status.set, "Error")
        finally:
            self.after(0, self.feat_btn.state, ["!disabled"])

    def show_features(self, df):
        if getattr(self, "fwin", None) is not None and self.fwin.winfo_exists():
            self.fwin.destroy()
        win = self.fwin = tk.Toplevel(self)
        win.title("Acoustic features")
        win.geometry("950x600")
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=6, pady=6)
        ttk.Label(bar, text="Use:").pack(side="left")
        self.fvars = {}
        for c in FEATS:
            v = self.fvars[c] = tk.BooleanVar(value=True)
            ttk.Checkbutton(bar, text=c, variable=v).pack(side="left", padx=2)
        self.fk = tk.IntVar(value=3)
        ttk.Label(bar, text="n clusters").pack(side="left", padx=(12, 0))
        ttk.Spinbox(bar, from_=2, to=50, textvariable=self.fk, width=4).pack(side="left", padx=4)
        ttk.Button(bar, text="Cluster", command=self.f_cluster).pack(side="left", padx=4)
        ttk.Button(bar, text="Sort by checked", command=self.f_sort_checked).pack(side="left", padx=4)

        frame = ttk.Frame(win)
        frame.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        cols = ["file", "cluster", "burst_ms"] + FEATS
        self.ftree = ttk.Treeview(frame, columns=cols, show="headings")
        for c in cols:
            self.ftree.heading(c, text=c, command=lambda c=c: self.f_sort(c))
            self.ftree.column(c, width=250 if c == "file" else 70, anchor="w" if c == "file" else "e")
        self.ftree.bind("<Double-1>", self.f_edit_burst)
        sb = ttk.Scrollbar(frame, command=self.ftree.yview)
        self.ftree.configure(yscrollcommand=sb.set)
        self.ftree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.fsort = None
        self.f_fill(df)
        self.status.set(f"Features computed for {len(df)} clips")

    def f_fill(self, df):
        self.fdf = df.reset_index(drop=True)
        self.ftree.delete(*self.ftree.get_children())
        for _, r in self.fdf.iterrows():
            vals = [r["file"], "" if pd.isna(r["cluster"]) else int(r["cluster"]),
                    "" if pd.isna(r["burst_ms"]) else f"{r['burst_ms']:.1f}" + ("*" if r["file"] in self.manual else "")]
            vals += ["" if pd.isna(r[c]) else f"{r[c]:.2f}" for c in FEATS]
            self.ftree.insert("", "end", values=vals)

    def f_edit_burst(self, event):  # double-click a burst_ms cell to set it by hand (* = manual)
        if self.ftree.identify_column(event.x) != "#3":
            return
        if not self.fparams["align"]:
            return messagebox.showinfo("Burst", "Tick 'Features aligned on burst' and recompute first")
        item = self.ftree.identify_row(event.y)
        if not item:
            return
        name = str(self.ftree.item(item, "values")[0])
        cur = self.manual.get(name)
        s = simpledialog.askstring(
            "Burst", f"{name}\nBurst time in ms from the start of the wav (empty = automatic):",
            initialvalue="" if cur is None else f"{cur:g}", parent=self.fwin)
        if s is None:
            return
        try:
            if s.strip():
                self.manual[name] = float(s)
            else:
                self.manual.pop(name, None)
        except ValueError:
            return messagebox.showerror("Burst", "Not a number")
        i = self.fdf.index[self.fdf.file == name][0]
        row = clip_row(Path(self.run_folder) / (Path(name).stem + ".wav"), self.fparams, self.manual.get(name))
        for k, v in row.items():
            self.fdf.at[i, k] = v
        self.fdf.loc[i, ["cluster", "dist"]] = np.nan  # re-run Cluster after editing
        self.f_fill(self.fdf)

    def f_sel(self):
        return [c for c in FEATS if self.fvars[c].get()]

    def f_sort(self, col):  # click a header: sort by that column, click again to reverse
        asc = self.fsort != (col, True)
        self.fsort = (col, asc)
        self.f_fill(self.fdf.sort_values(col, ascending=asc, na_position="last"))

    def f_sort_checked(self):  # lexicographic sort on the checked features, in column order
        cols = self.f_sel()
        if cols:
            self.f_fill(self.fdf.sort_values(cols, na_position="last"))

    def f_cluster(self):
        cols = self.f_sel()
        if not cols:
            return messagebox.showwarning("Features", "Check at least one feature")
        d = self.fdf.dropna(subset=cols)  # clips with a missing checked feature are not clustered
        k = self.fk.get()
        if k > len(d):
            return messagebox.showerror(
                "Features", f"n clusters ({k}) > usable clips ({len(d)}; {len(self.fdf) - len(d)} have missing values)")
        X = StandardScaler().fit_transform(d[cols].values)
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        order = pd.Series(km.labels_).value_counts().index.tolist()  # 0 = largest
        remap = {old: new for new, old in enumerate(order)}
        df = self.fdf.copy()
        df["cluster"] = np.nan
        df["dist"] = np.nan
        df.loc[d.index, "cluster"] = [remap[c] for c in km.labels_]
        df.loc[d.index, "dist"] = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
        self.f_fill(df.sort_values(["cluster", "dist"], na_position="last"))

    def classify(self):
        if not self.folder.get():
            return messagebox.showwarning("Missing", "Pick a folder")
        cfg = dict(folder=self.folder.get(), model=self.model.get(), layer=self.layer.get(),
                   crop=self.crop.get(), min_ms=self.min_ms.get(), pad_ms=self.pad_ms.get(), rx=self.spk_rx.get(),
                   params=dict(align=self.align.get(), hp=self.hp_hz.get(), frame=self.frame_ms.get(),
                               thr=self.thr_db.get(), win=self.win_ms.get(), vow=self.vow_ms.get()))
        manual = self.manual if self.manual_folder == cfg["folder"] else {}
        self.clf_btn.state(["disabled"])
        threading.Thread(target=self.clf_work, args=(cfg, manual), daemon=True).start()

    def clf_work(self, cfg, manual):
        try:
            prog = lambda a, b: self.after(0, self.status.set, f"Embedding {a}/{b}…")
            files, Xs, _, _ = extract(cfg["folder"], cfg["model"], prog, "all", cfg["crop"],
                                      cfg["min_ms"], cfg["pad_ms"])
            Xs = Xs if isinstance(Xs, list) else [Xs]
            names = [f.name for f in files]
            lab = [clip_label(n) for n in names]
            keep = np.array([l is not None for l in lab])
            y = np.array([l for l in lab if l is not None])
            if len(set(y)) < 2:
                raise ValueError("Need clips of both classes ('_pal' and '_non_pal' in the file names)")

            def speaker(n):
                m = re.search(cfg["rx"], n)
                return m.group(1) if m and m.groups() else "?"
            nm = [n for n, k in zip(names, keep) if k]
            groups = np.array([speaker(n) for n in nm])

            L = len(Xs)
            sel = 0 if L == 1 else cfg["layer"]
            if not -L <= sel < L:
                raise ValueError(f"Layer {sel} out of range for this model (0..{L - 1})")
            sel %= L
            res = []
            for l, X in enumerate(Xs):
                self.after(0, self.status.set, f"Probing layer {l + 1}/{L}…")
                res.append(evaluate(X[keep], y, groups))

            def safe(f):
                try:
                    return f()
                except Exception as e:
                    return f"failed: {e}"
            wavs = [Path(cfg["folder"]) / (Path(n).stem + ".wav") for n in nm]
            base = []
            if all(w.exists() for w in wavs):
                base.append(("duration / sample rate / channels / level only",
                             safe(lambda: evaluate(np.array([wav_props(w) for w in wavs]), y, groups))))
                try:
                    import parselmouth  # noqa: F401
                    self.after(0, self.status.set, "Acoustic features…")
                    rows = [clip_row(w, cfg["params"], manual.get(n)) for w, n in zip(wavs, nm)]
                    mode = "burst-aligned" if cfg["params"]["align"] else "whole clip"
                    base.append((f"acoustic features ({mode})",
                                 safe(lambda: evaluate(np.array([[r[c] for c in FEATS] for r in rows]), y, groups))))
                except ImportError:
                    base.append(("acoustic features: skipped (pip install praat-parselmouth)", None))
            else:
                base.append(("baselines skipped: some wav files are missing", None))

            classes = [str(c) for c in sorted(set(y))]
            lines = [
                "Clips: %d (%s)" % (len(y), ", ".join(f"{c} {int((y == c).sum())}" for c in classes))
                + (f", skipped {int((~keep).sum())} without _pal/_non_pal" if (~keep).any() else "")
                + f" | speakers: {len(set(groups))} | validation: {res[0][2]}",
            ]
            if "?" in groups:
                lines.append(f"{int((groups == '?').sum())} clips did not match the speaker regex (grouped as '?')")
            lines += [f"Model: {cfg['model']} | logistic regression (C={LR_C}, balanced) | chance = 0.50", "",
                      f"Selected layer {cfg['layer']} (index {sel}): balanced accuracy {res[sel][0]:.2f}",
                      f"confusion (rows = true, cols = predicted; order {classes}):",
                      np.array2string(res[sel][1], separator=" "), "", "Layer sweep (balanced accuracy):"]
            lines += [f"  {l:>3}  {r[0]:.2f}  {'#' * int(r[0] * 30)}" for l, r in enumerate(res)]
            b = max(range(L), key=lambda l: res[l][0])
            lines += [f"best: layer {b} ({res[b][0]:.2f}); picked on the same folds, so optimistic", "",
                      "Baselines (same validation):"]
            for name, r in base:
                lines.append(f"  {name}" + (f": {r[0]:.2f}" if isinstance(r, tuple) else f": {r}" if r else ""))
            self.after(0, self.show_report, "\n".join(lines))
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
            self.after(0, self.status.set, "Error")
        finally:
            self.after(0, self.clf_btn.state, ["!disabled"])

    def show_report(self, text):
        win = tk.Toplevel(self)
        win.title("Classification")
        win.geometry("780x560")
        t = tk.Text(win, font="TkFixedFont", wrap="none")
        t.insert("1.0", text)
        t.pack(fill="both", expand=True)
        self.status.set("Classification done")

    def on_model(self, *_):
        img = kind_of(self.model.get()) in ("image", "dino")
        self.crop_cb.configure(state="readonly" if img else "disabled")
        for sp in (self.min_sp, self.pad_sp):
            sp.configure(state="disabled" if img else "normal")

    def hover(self, event):
        if self.sc is None or event.inaxes != self.ax:
            return
        hit, ind = self.sc.contains(event)
        if hit:
            i = ind["ind"][0]
            self.annot.xy = self.sc.get_offsets()[i]
            self.annot.set_text(self.df.file.iloc[i])
            self.annot.set_visible(True)
        elif self.annot.get_visible():
            self.annot.set_visible(False)
        else:
            return
        self.canvas.draw_idle()

    def click(self, event):
        if self.sc is None or event.inaxes != self.ax or event.button != 1:
            return
        hit, ind = self.sc.contains(event)
        if not hit:
            return
        item = self.tree.get_children()[ind["ind"][0]]
        if self.tree.selection() == (item,):
            self.play()  # already selected: no select event, so replay manually
        else:
            self.tree.selection_set(item)  # triggers play + spectrogram
        self.tree.see(item)
        self.tree.focus(item)

    def show_spec(self, name):
        img = Image.open(Path(self.run_folder) / name).convert("RGB")
        img.thumbnail((450, 450))
        self.tkimg = ImageTk.PhotoImage(img)  # keep a reference
        self.spec.configure(image=self.tkimg)

    def play(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        name = self.tree.item(sel[0], "values")[1]
        self.show_spec(name)
        wav = Path(self.run_folder) / (Path(name).stem + ".wav")
        sd.stop()
        if not wav.exists():
            return self.status.set(f"Missing: {wav.name}")
        data, sr = sf.read(wav)
        sd.play(data, sr)
        self.status.set(f"Playing {wav.name}")

    def save_png(self):
        if self.df is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if p:
            self.fig.savefig(p, dpi=200)

    def save_csv(self):
        if self.df is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p:
            self.df.to_csv(p, index=False)


if __name__ == "__main__":
    App().mainloop()
