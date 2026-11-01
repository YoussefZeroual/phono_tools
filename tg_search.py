#!/usr/bin/env python3
"""Search a word (or part of a word) in a TextGrid tier and play occurrences.
Usage: python tg_search.py [file.TextGrid] [file.wav]   (both optional, openable in the GUI)
Needs: pip install sounddevice soundfile matplotlib praat-parselmouth"""
from bisect import bisect_left
import os
import re
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import sounddevice as sd
import soundfile as sf


def parse(path):
    raw = open(path, "rb").read()
    txt = None
    for enc in ("utf-8", "utf-16"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeError:
            continue
    if txt is None:
        raise ValueError("cannot decode file")
    tiers = {}
    for block in re.split(r"\n\s*item \[\d+\]:", txt)[1:]:
        name = re.search(r'name = "(.*)"', block).group(1)
        ivs = re.findall(
            r'xmin = ([\d.eE+-]+)\s*\n\s*xmax = ([\d.eE+-]+)\s*\n\s*text = "((?:[^"]|"")*)"', block)
        words = [(float(a), float(b), t.replace('""', '"')) for a, b, t in ivs if t.strip()]
        if words:
            tiers[name] = words
    return tiers


def search(words, query, ctx=4):
    q = query.lower()
    res = []
    for i, (s, e, w) in enumerate(words):
        if q and q in w.lower():
            left = " ".join(x[2] for x in words[max(0, i - ctx):i])
            right = " ".join(x[2] for x in words[i + 1:i + 1 + ctx])
            ls = words[max(0, i - ctx)][0]  # start of the left context
            re_ = words[min(len(words) - 1, i + ctx)][1]  # end of the right context
            res.append((s, e, w, left, right, ls, re_))
    return res


def search_phone(words, phones, query, pquery, ctx=4):
    """Words matching query, then phones (exact label) starting inside each matching word.
    The hit interval is the phone's; the context is the word's."""
    starts = [p[0] for p in phones]
    res = []
    for s, e, w, left, right, ls, re_ in search(words, query, ctx):
        k = bisect_left(starts, s - 1e-6)
        while k < len(phones) and phones[k][0] < e - 1e-6:
            ps, pe, p = phones[k]
            if p == pquery:
                res.append((ps, pe, w, left, right, ls, re_))
            k += 1
    return res


def write_textgrid(path, tiers, t0, t1):
    """Long-format TextGrid of the window t0-t1 (times shifted to start at 0); gaps become empty intervals."""
    q = lambda t: t.replace('"', '""')
    dur = t1 - t0
    out = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "",
           "xmin = 0", f"xmax = {dur}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for n, (name, words) in enumerate(tiers.items(), 1):
        ivs, pos = [], 0.0
        for a, b, txt in words:
            a, b = max(a, t0) - t0, min(b, t1) - t0
            if b <= a:
                continue
            if a > pos:
                ivs.append((pos, a, ""))
            ivs.append((a, b, txt))
            pos = b
        if pos < dur:
            ivs.append((pos, dur, ""))
        out += [f"    item [{n}]:", '        class = "IntervalTier"', f'        name = "{q(name)}"',
                "        xmin = 0", f"        xmax = {dur}", f"        intervals: size = {len(ivs)}"]
        for k, (a, b, txt) in enumerate(ivs, 1):
            out += [f"        intervals [{k}]:", f"            xmin = {a}", f"            xmax = {b}",
                    f'            text = "{q(txt)}"']
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def draw_segment(png, x, sr, t0, tiers, hl_tier, hl, fmax=5000):
    """Waveform + spectrogram + all tiers of the window starting at t0, saved to png."""
    import numpy as np
    from matplotlib import mlab
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    if x.ndim > 1:
        x = x.mean(axis=1)
    t1 = t0 + len(x) / sr
    names = list(tiers)
    fig = Figure(figsize=(12, 4.5 + 0.35 * len(names)), dpi=150)
    gs = fig.add_gridspec(2 + len(names), 1, height_ratios=[1, 3] + [0.6] * len(names), hspace=0.05)
    axes = [fig.add_subplot(gs[i]) for i in range(2 + len(names))]

    axes[0].plot(t0 + np.arange(len(x)) / sr, x, lw=0.5, color="k")
    axes[0].set_yticks([])

    nfft = max(16, int(0.005 * sr))  # ~5 ms window (wideband)
    hop = max(1, int(0.001 * sr))
    if len(x) > nfft:
        spec, f, t = mlab.specgram(x, NFFT=nfft, Fs=sr, noverlap=nfft - hop,
                                   pad_to=max(nfft, 2048))  # zero-padding = finer frequency grid
        keep = f <= fmax
        db = 10 * np.log10(spec[keep] + 1e-12)
        axes[1].imshow(db, origin="lower", aspect="auto", interpolation="bilinear", cmap="Greys",
                       extent=[t0 + t[0], t0 + t[-1], f[keep][0], f[keep][-1]],
                       vmin=db.max() - 70, vmax=db.max())
    axes[1].set_ylabel("Hz")

    for ax, name in zip(axes[2:], names):
        for a, b, txt in tiers[name]:
            if b <= t0 or a >= t1:
                continue
            a2, b2 = max(a, t0), min(b, t1)
            on = name == hl_tier and abs(a - hl[0]) < 1e-6 and abs(b - hl[1]) < 1e-6
            ax.add_patch(Rectangle((a2, 0), b2 - a2, 1, facecolor="#ffd54f" if on else "none",
                                   edgecolor="k", lw=0.6))
            ax.text((a2 + b2) / 2, 0.5, txt, ha="center", va="center", fontsize=8, clip_on=True)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    for ax in axes:
        ax.set_xlim(t0, t1)
        ax.tick_params(labelbottom=False)
    axes[-1].tick_params(labelbottom=True)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(png, bbox_inches="tight")


COLS = ("word", "start", "f0_Hz", "F1_Hz", "F2_Hz", "F3_Hz", "CoG_Hz", "SD_Hz", "skewness", "kurtosis",
        "VOT_ms", "f0_burst_Hz", "int_burst_dB")


def acoustics(data, sr, s, e, fmax=5500, f0min=75, f0max=500, ctx=0.2, burst=False, win=0.010):
    """Return [f0, F1, F2, F3, CoG, SD, skewness, kurtosis, VOT_ms, f0_burst, int_burst_dB] for s-e.
    f0_burst and int_burst_dB are measured on the same window as the burst moments (burst to burst+win);
    int_burst_dB is the RMS level in dB relative to full scale (relative values only).
    Pitch/formants are computed on a padded window (ctx) and averaged over s-e;
    the spectral moments are computed on s-e only, or, with burst=True, on a win-long
    window starting at the estimated burst (Hanning window + 1 kHz Hann high-pass).
    VOT (and the burst position) is a rough estimate."""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    x = data.mean(axis=1) if data.ndim > 1 else data
    w0 = max(0.0, s - ctx)
    w1 = min(len(x) / sr, e + ctx)
    seg = x[int(w0 * sr):int(w1 * sr)].astype("float64")
    rs, re_ = s - w0, e - w0
    snd = parselmouth.Sound(seg, sr)
    pitch = snd.to_pitch(pitch_floor=f0min, pitch_ceiling=f0max)
    form = snd.to_formant_burg(maximum_formant=fmax)
    f0 = call(pitch, "Get mean", rs, re_, "Hertz")
    f1 = call(form, "Get mean", 1, rs, re_, "hertz")
    f2 = call(form, "Get mean", 2, rs, re_, "hertz")
    f3 = call(form, "Get mean", 3, rs, re_, "hertz")

    # VOT (estimate): burst = steepest rise of the smoothed |dx| envelope,
    # voicing onset = first voiced pitch frame after the burst
    vot = float("nan")
    tb = None
    y = seg[int(rs * sr):int(re_ * sr)]
    if len(y) > 8:
        n = max(1, int(0.002 * sr))
        env = np.convolve(np.abs(np.diff(y)), np.ones(n) / n, mode="same")
        tb = rs + int(np.argmax(np.diff(env))) / sr
        t = pitch.xs()
        f = pitch.selected_array["frequency"]
        v = t[(t > tb) & (t <= re_) & (f > 0)]
        if len(v):
            vot = (v[0] - tb) * 1000
    f0b = ib = float("nan")
    if tb is not None:  # same window as the burst moments: burst to burst + win
        tw = min(tb + win, snd.xmax)
        pb = snd.to_pitch(time_step=0.002, pitch_floor=f0min, pitch_ceiling=f0max)
        f0b = call(pb, "Get mean", tb, tw, "Hertz")
        yw = seg[int(tb * sr):int(tw * sr)]
        if len(yw):
            ib = 10 * np.log10(np.mean(yw ** 2) + 1e-20)

    spec = None
    if burst:
        if tb is not None:  # tmin = burst, tmax = burst + win
            part = snd.extract_part(from_time=tb, to_time=min(tb + win, snd.xmax),
                                    window_shape=parselmouth.WindowShape.HANNING)
            spec = call(part, "Filter (pass Hann band)", 1000, 0, 100).to_spectrum()
    else:
        spec = snd.extract_part(from_time=rs, to_time=re_).to_spectrum()
    nan = float("nan")
    m = ([spec.get_center_of_gravity(), spec.get_standard_deviation(),
          spec.get_skewness(), spec.get_kurtosis()] if spec is not None else [nan] * 4)
    return [f0, f1, f2, f3] + m + [vot, f0b, ib]


class App:
    def __init__(self, root):
        self.root = root
        self.tiers = {}
        self.data = None
        self.sr = None
        self.hits = []
        self.tg_path = None
        self.wav_path = None
        self.out_dir = None

        bar = ttk.Frame(root, padding=(6, 6, 6, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="Open TextGrid…", command=self.open_tg).pack(side="left")
        ttk.Button(bar, text="Open WAV…", command=self.open_wav).pack(side="left", padx=4)
        self.files = ttk.Label(bar, text="no files loaded")
        self.files.pack(side="left", padx=8)

        top = ttk.Frame(root, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="Tier").pack(side="left")
        self.tier = ttk.Combobox(top, values=[], state="readonly", width=24)
        self.tier.pack(side="left", padx=4)
        ttk.Label(top, text="Search").pack(side="left")
        self.q = ttk.Entry(top, width=20)
        self.q.pack(side="left", padx=4)
        self.q.bind("<Return>", lambda _: self.run())
        ttk.Button(top, text="Search", command=self.run).pack(side="left")
        ttk.Label(top, text="Pad (s)").pack(side="left", padx=(10, 2))
        self.pad = ttk.Spinbox(top, from_=0, to=5, increment=0.1, width=4)
        self.pad.set("0.3")
        self.pad.pack(side="left")
        ttk.Button(top, text="Play", command=self.play).pack(side="left", padx=(10, 2))
        ttk.Button(top, text="Stop", command=sd.stop).pack(side="left")
        ttk.Button(top, text="Open in Praat", command=self.praat).pack(side="left", padx=(10, 0))

        ph = ttk.Frame(root, padding=(6, 0, 6, 6))
        ph.pack(fill="x")
        ttk.Label(ph, text="Phone tier").pack(side="left")
        self.ptier = ttk.Combobox(ph, values=[], state="readonly", width=24)
        self.ptier.pack(side="left", padx=4)
        ttk.Label(ph, text="Phone").pack(side="left")
        self.pq = ttk.Entry(ph, width=8)
        self.pq.pack(side="left", padx=4)
        self.pq.bind("<Return>", lambda _: self.run())

        exp = ttk.Frame(root, padding=(6, 0, 6, 6))
        exp.pack(fill="x")
        ttk.Label(exp, text="Export").pack(side="left")
        self.ctx = ttk.Combobox(exp, values=["word", "word + left", "word + right", "word + both"],
                                state="readonly", width=14)
        self.ctx.current(0)
        self.ctx.pack(side="left", padx=4)
        ttk.Label(exp, text="Pad (s)").pack(side="left", padx=(10, 2))
        self.xpad = ttk.Spinbox(exp, from_=0, to=5, increment=0.05, width=4)
        self.xpad.set("0.0")
        self.xpad.pack(side="left")
        ttk.Label(exp, text="Suffix").pack(side="left", padx=(10, 2))
        self.suffix = ttk.Entry(exp, width=12)
        self.suffix.pack(side="left")
        self.xtg = tk.BooleanVar(value=False)
        ttk.Checkbutton(exp, text="TextGrid", variable=self.xtg).pack(side="left", padx=(10, 0))
        ttk.Button(exp, text="Export wav + picture…", command=self.export).pack(side="left", padx=(10, 0))
        ttk.Button(exp, text="Select all", command=lambda: self.set_all(True)).pack(side="left", padx=(10, 2))
        ttk.Button(exp, text="Deselect all", command=lambda: self.set_all(False)).pack(side="left")
        ttk.Button(exp, text="Acoustic properties", command=self.props).pack(side="left", padx=(10, 0))
        self.burst = tk.BooleanVar(value=False)
        ttk.Checkbutton(exp, text="Burst moments (Hann + HP 1 kHz)", variable=self.burst).pack(side="left", padx=(6, 2))
        ttk.Label(exp, text="Win (s, rec. 0.010)").pack(side="left")
        self.win = ttk.Entry(exp, width=6)
        self.win.insert(0, "0.010")
        self.win.pack(side="left", padx=2)

        cols = ("chk", "time", "left", "word", "right")
        self.tree = ttk.Treeview(root, columns=cols, show="headings", height=20)
        for c, w in zip(cols, (30, 80, 300, 120, 300)):
            self.tree.heading(c, text="" if c == "chk" else c)
            self.tree.column(c, width=w, anchor="center" if c == "chk" else ("e" if c == "left" else "w"),
                             stretch=c != "chk")
        self.tree.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.checked = set()
        self.tree.bind("<Button-1>", self.on_click)
        self.tree.bind("<Double-1>", lambda _: self.play())
        self.tree.bind("<Return>", lambda _: self.play())

        self.status = ttk.Label(root, text="")
        self.status.pack(fill="x", padx=6, pady=(0, 6))

    def update_files_label(self):
        tg = getattr(self, "tg_name", None) or "no TextGrid"
        wav = getattr(self, "wav_name", None) or "no WAV"
        self.files.config(text=f"{tg}  |  {wav}")

    def open_tg(self):
        path = filedialog.askopenfilename(
            title="Open TextGrid", filetypes=[("TextGrid", "*.TextGrid *.textgrid"), ("All", "*")])
        if path:
            self.load_tg(path)

    def open_wav(self):
        path = filedialog.askopenfilename(
            title="Open audio", filetypes=[("Audio", "*.wav *.WAV *.flac *.ogg"), ("All", "*")])
        if path:
            self.load_wav(path)

    def load_tg(self, path):
        try:
            tiers = parse(path)
        except Exception as ex:
            messagebox.showerror("TextGrid", f"Cannot read file:\n{ex}")
            return
        if not tiers:
            messagebox.showerror("TextGrid", "No tiers with text found (long format only).")
            return
        self.tiers = tiers
        self.tier.config(values=list(tiers))
        self.tier.current(0)
        self.ptier.config(values=list(tiers))
        self.ptier.set("")
        self.tg_name = os.path.basename(path)
        self.tg_path = os.path.abspath(path)
        self.hits = []
        self.tree.delete(*self.tree.get_children())
        self.status.config(text=f"{len(tiers)} tier(s) loaded")
        self.update_files_label()
        if self.data is None:  # try the wav with the same name
            base = path.rsplit(".", 1)[0]
            for ext in (".wav", ".WAV"):
                if os.path.exists(base + ext):
                    self.load_wav(base + ext)
                    break

    def load_wav(self, path):
        try:
            self.data, self.sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception as ex:
            messagebox.showerror("Audio", f"Cannot read file:\n{ex}")
            return
        self.wav_name = os.path.basename(path)
        self.wav_path = os.path.abspath(path)
        self.update_files_label()

    def on_click(self, ev):
        if self.tree.identify_region(ev.x, ev.y) != "cell" or self.tree.identify_column(ev.x) != "#1":
            return
        iid = self.tree.identify_row(ev.y)
        if not iid:
            return
        i = int(iid)
        if i in self.checked:
            self.checked.discard(i)
        else:
            self.checked.add(i)
        self.tree.set(iid, "chk", "☑" if i in self.checked else "☐")
        return "break"

    def set_all(self, state):
        self.checked = set(range(len(self.hits))) if state else set()
        for iid in self.tree.get_children():
            self.tree.set(iid, "chk", "☑" if state else "☐")

    def props(self):
        if self.data is None:
            messagebox.showinfo("Acoustics", "Open a WAV file first.")
            return
        idx = sorted(self.checked) or [int(i) for i in self.tree.selection()[:1]]
        if not idx:
            messagebox.showinfo("Acoustics", "Check or select an occurrence first.")
            return
        rows = []
        try:
            win = float(self.win.get())
            for i in idx:
                s, e, w, *_ = self.hits[i]
                rows.append([w, f"{s:.3f}"] + [f"{v:.2f}" for v in acoustics(
                    self.data, self.sr, s, e, burst=self.burst.get(), win=win)])
        except Exception as ex:
            messagebox.showerror("Acoustics", str(ex))
            return
        win = tk.Toplevel(self.root)
        win.title("Acoustic properties")
        tv = ttk.Treeview(win, columns=COLS, show="headings", height=min(20, len(rows)))
        for c in COLS:
            tv.heading(c, text=c)
            tv.column(c, width=140 if c == "word" else 85, anchor="w")
        for r in rows:
            tv.insert("", "end", values=r)
        tv.pack(fill="both", expand=True, padx=6, pady=6)
        ttk.Button(win, text="Save as text…", command=lambda: self.save_props(rows)).pack(pady=(0, 6))

    def save_props(self, rows):
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")],
                                            initialdir=self.out_dir or os.getcwd())
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write("\t".join(COLS) + "\n")
            for r in rows:
                f.write("\t".join(r) + "\n")
        self.status.config(text=f"saved {path}")

    def run(self):
        if not self.tiers:
            messagebox.showinfo("Search", "Open a TextGrid first.")
            return
        pq = self.pq.get().strip()
        if pq:
            if not self.ptier.get():
                messagebox.showinfo("Search", "Choose a phone tier.")
                return
            self.hits = search_phone(self.tiers[self.tier.get()], self.tiers[self.ptier.get()],
                                     self.q.get(), pq)
            self.hl_tier = self.ptier.get()
        else:
            self.hits = search(self.tiers[self.tier.get()], self.q.get())
            self.hl_tier = self.tier.get()
        self.checked.clear()
        self.tree.delete(*self.tree.get_children())
        for i, (s, e, w, l, r, *_) in enumerate(self.hits):
            self.tree.insert("", "end", iid=str(i),
                             values=("☐", f"{s:.2f}", l, w + (f"  [{pq}]" if pq else ""), r))
        self.status.config(text=f"{len(self.hits)} occurrence(s)")

    def play(self):
        if self.data is None:
            messagebox.showinfo("Play", "Open a WAV file first.")
            return
        sel = self.tree.selection()
        if not sel:
            return
        s, e, *_ = self.hits[int(sel[0])]
        pad = float(self.pad.get())
        i0 = max(0, int((s - pad) * self.sr))
        i1 = min(len(self.data), int((e + pad) * self.sr))
        sd.stop()
        sd.play(self.data[i0:i1], self.sr)

    def export(self):
        if self.data is None:
            messagebox.showinfo("Export", "Open a WAV file first.")
            return
        idx = sorted(self.checked) or [int(i) for i in self.tree.selection()[:1]]
        if not idx:
            messagebox.showinfo("Export", "Check or select an occurrence first.")
            return
        folder = filedialog.askdirectory(title="Export to folder", initialdir=self.out_dir or os.getcwd())
        if not folder:
            return
        self.out_dir = folder
        mode = self.ctx.get()
        pad = float(self.xpad.get())
        suffix = re.sub(r"\W+", "_", self.suffix.get().strip()).strip("_")
        stem = os.path.splitext(getattr(self, "wav_name", "audio"))[0]
        try:
            for i in idx:
                s, e, w, _, _, ls, re_ = self.hits[i]
                a = ls if mode in ("word + left", "word + both") else s
                b = re_ if mode in ("word + right", "word + both") else e
                t0 = max(0.0, a - pad)
                t1 = min(len(self.data) / self.sr, b + pad)
                safe = re.sub(r"\W+", "_", w)[:30]
                base = os.path.join(folder, f"{stem}_{t0:.2f}_{safe}" + (f"_{suffix}" if suffix else ""))
                seg = self.data[int(t0 * self.sr):int(t1 * self.sr)]
                sf.write(base + ".wav", seg, self.sr)
                draw_segment(base + ".png", seg, self.sr, t0, self.tiers, self.hl_tier, (s, e))
                if self.xtg.get():
                    write_textgrid(base + ".TextGrid", self.tiers, t0, t0 + len(seg) / self.sr)
        except Exception as ex:
            messagebox.showerror("Export", str(ex))
            return
        self.status.config(text=f"exported {len(idx)} occurrence(s) to {folder}")

    def praat(self):
        sel = self.tree.selection()
        if not sel:
            return
        if not (self.tg_path and self.wav_path):
            messagebox.showinfo("Praat", "Open both a TextGrid and a WAV first.")
            return
        s, e, *_ = self.hits[int(sel[0])]
        pad = float(self.pad.get())
        q = lambda p: p.replace('"', '""')
        script = (
            f'snd = Read from file: "{q(self.wav_path)}"\n'
            f'grid = Read from file: "{q(self.tg_path)}"\n'
            "selectObject: snd, grid\n"
            "View & Edit\n"
            "editor: grid\n"
            f"  Zoom: {max(0.0, s - pad)}, {e + pad}\n"
            f"  Select: {s}, {e}\n"
            "endeditor\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".praat", delete=False, encoding="utf-8") as f:
            f.write(script)
        try:
            proc = subprocess.Popen(["praat", "--send", f.name], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                    text=True, start_new_session=True)
        except FileNotFoundError:
            messagebox.showerror("Praat", "'praat' not found in PATH.")
            return
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return  # still running: leave it alone, never kill it
        if proc.returncode != 0:
            messagebox.showerror("Praat", proc.stderr.read() or "praat --send failed")

def main():
    if len(sys.argv) > 3 or any(a in ("-h", "--help") for a in sys.argv[1:]):
        sys.exit(__doc__)
    root = tk.Tk()
    root.title("TextGrid search")
    app = App(root)
    for a in sys.argv[1:]:
        if a.lower().endswith(".textgrid"):
            app.load_tg(a)
        else:
            app.load_wav(a)
    root.mainloop()


if __name__ == "__main__":
    main()
