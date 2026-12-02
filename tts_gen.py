#!/usr/bin/env python3
"""GUI synthetic clip generator with cached voice cloning (qwentts.cpp).

Phase 1: pick one reference clip per job (random, seeded or fresh), dedupe, and
precompute <clip>.spk + <clip>.rvq once per clip with `qwen-codec --talker`.
Phase 2: run qwen-tts with --ref-spk / --ref-rvq / --ref-text, no per-job encode.

"Recut only" skips generation and re-applies the burst cut to every file in
<out>/full/, rewriting <out>/<name>.wav. No model, no ffmpeg, no precompute.

Seed: empty = fresh randomness each run. Integer = reproducible picks.
"""
import csv
import json
import random
import re
import shlex
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import butter, sosfiltfilt

CFG = Path.home() / ".tts_gen_gui.json"
PNG_SIZE = (1542, 776)
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus")


# ---------------------------------------------------------------- dsp

def detect_burst(x, sr, hp_hz, frame_ms, thr_db, lo_s=0.0, hi_s=None):
    y = sosfiltfilt(butter(4, hp_hz, btype="highpass", fs=sr, output="sos"), x)
    n, hop = max(2, int(frame_ms / 1000 * sr)), max(1, int(0.001 * sr))
    if len(y) < n + 2 * hop:
        return None
    st = np.arange(0, len(y) - n + 1, hop)
    cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    d = np.diff(10 * np.log10(cs[st + n] - cs[st] + 1e-12))
    t = (st[1:] + n - hop) / sr
    d = np.where((t >= lo_s) & (t <= (len(x) / sr if hi_s is None else hi_s)), d, -np.inf)
    i = int(np.argmax(d))
    return t[i] if d[i] >= thr_db else None


def cut_last_burst(x, sr, pre_ms, post_ms, tail_ms, hp, frame_ms, thr_db):
    nz = np.where(np.abs(x) > np.abs(x).max() * 0.01)[0]
    if len(nz) == 0:
        return None
    x = x[: nz[-1] + 1]
    end_s = len(x) / sr
    t = detect_burst(x, sr, hp, frame_ms, thr_db, lo_s=end_s - tail_ms / 1000, hi_s=end_s - 0.010)
    if t is None:
        return None
    b = int(t * sr)
    return x[max(0, b - int(pre_ms / 1000 * sr)): b + int(post_ms / 1000 * sr)]


def slug(text):
    return re.sub(r"[^0-9A-Za-zÀ-ÿ-]+", "-", text).strip("-")


def to_wav_24k_mono(src: Path, dst_dir: Path) -> Path:
    """Convert any ffmpeg-readable audio to 24 kHz mono WAV. Returns the WAV path."""
    dst = dst_dir / (src.stem + ".wav")
    cmd = ["ffmpeg", "-y", "-i", str(src), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='replace')[-300:]}")
    return dst


def load_transcripts(tsv: Path) -> dict:
    """Return {filename_without_ext: sentence} from a 2-column TSV (path, sentence)."""
    out = {}
    with open(tsv, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        next(r, None)  # header
        for row in r:
            if len(row) < 2:
                continue
            path, sentence = row[0].strip(), row[1].strip()
            if path:
                out[Path(path).stem] = sentence
    return out


def pick_reference(clips_dir: Path, transcripts_tsv: Path, rng: random.Random):
    """Pick a random clip that has a transcript. Returns (clip_path, sentence) or raises."""
    clips = sorted(p for p in clips_dir.iterdir() if p.suffix.lower() in AUDIO_EXT)
    if not clips:
        raise ValueError(f"No audio files in {clips_dir}")
    if not transcripts_tsv.exists():
        raise ValueError(f"Transcripts not found: {transcripts_tsv}")
    table = load_transcripts(transcripts_tsv)
    with_txt = [p for p in clips if p.stem in table and table[p.stem]]
    if not with_txt:
        raise ValueError(f"No clip in {clips_dir} has a transcript in {transcripts_tsv.name}")
    clip = rng.choice(with_txt)
    return clip, table[clip.stem]


def ensure_latents(clip: Path, codec_bin: Path, tokenizer: Path, talker: Path, cache_dir: Path, log):
    """Return (spk_path, rvq_path) for `clip`, generating them once with qwen-codec --talker."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = clip.stem
    spk = cache_dir / f"{stem}.spk"
    rvq = cache_dir / f"{stem}.rvq"
    if spk.exists() and rvq.exists():
        log(f"  cached latents: {stem}.spk/.rvq")
        return spk, rvq

    wav24 = to_wav_24k_mono(clip, cache_dir)
    cmd = [str(codec_bin), "--model", str(tokenizer), "--talker", str(talker), "-i", str(wav24)]
    log(f"  encoding reference: {clip.name}")
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise RuntimeError(
            f"qwen-codec failed on {clip.name}: "
            f"{r.stderr.decode(errors='replace')[-300:]}")

    if not (spk.exists() and rvq.exists()):
        produced = [wav24.with_suffix(".spk"), wav24.with_suffix(".rvq")]
        if produced[0].exists() and produced[1].exists():
            produced[0].replace(spk)
            produced[1].replace(rvq)
    if not (spk.exists() and rvq.exists()):
        raise RuntimeError(f"qwen-codec produced no .spk/.rvq for {clip.name}")

    wav24.unlink(missing_ok=True)
    return spk, rvq


def run_cmd(cmd, text, stop):
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    data = (text + "\n").encode()
    while True:
        try:
            out, err = p.communicate(data, timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            data = None
            if stop():
                p.kill()
                p.communicate()
                raise InterruptedError
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, cmd, out, err)


def read_phones(tg: Path):
    """[(xmin, xmax, label)] of the 'phones' tier; handles long & short TextGrid."""
    txt = tg.read_text(encoding="utf-8", errors="replace")
    for item in txt.split("item [")[1:]:
        m = re.search(r'name = "([^"]+)"', item)
        if not m:
            q = re.findall(r'(?m)^\s*"([^"]+)"\s*$', item)  # short format
            m = q[1] if len(q) >= 2 else None
            if m != "phones":
                continue
        elif m.group(1) != "phones":
            continue
        if "intervals:" in item:
            pat = re.compile(r'xmin = ([\d.eE+-]+)\s+xmax = ([\d.eE+-]+)\s+text = "([^"]*)"')
        else:
            pat = re.compile(r'(?m)^\s*([\d.eE+-]+)\s*\n\s*([\d.eE+-]+)\s*\n\s*"([^"]*)"')
        return [(float(a), float(b), s) for a, b, s in pat.findall(item)]
    return []


# ---------------------------------------------------------------------- GUI

FIELDS = [("lang", "Language", "French", 9),
          ("takes", "Takes", "1", 5),
          ("tail_ms", "search last ms", "250", 6),
          ("pre_ms", "pre ms", "20", 6),
          ("post_ms", "post ms", "50", 6),
          ("hp", "high-pass Hz", "1500", 6),
          ("frame_ms", "frame ms", "3.0", 6),
          ("thr_db", "threshold dB", "8.0", 6)]
FLOAT_KEYS = ("pre_ms", "post_ms", "tail_ms", "hp", "frame_ms", "thr_db")
INT_KEYS = ("takes",)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Synthetic clips (qwentts.cpp) — cached voice cloning")
        self.geometry("940x820")
        try:
            saved = json.loads(CFG.read_text(encoding="utf-8"))
        except Exception:
            saved = {}

        home = Path.home()
        defaults = {"lang": "French", "takes": "1",
                    "out": "synth",
                    "bin": str(home / "qwentts.cpp/build/qwen-tts"),
                    "codec_bin": str(home / "qwentts.cpp/build/qwen-codec"),
                    "model": str(home / "models/qwentts/qwen-talker-1.7b-base-Q8_0.gguf"),
                    "codec": str(home / "models/qwentts/qwen-tokenizer-12hz-Q8_0.gguf"),
                    "cache_dir": str(home / "Downloads/french_voices/latents"),
                    "clips_dir": "/home/joe/Downloads/french_voices/clips",
                    "transcripts_tsv": "/home/joe/Downloads/french_voices/transcripts.tsv",
                    "seed": "",
                    "extra": "",
                    "tail_ms": "250", "pre_ms": "20", "post_ms": "50",
                    "hp": "1500", "frame_ms": "3.0", "thr_db": "8.0",
                    "asr_bin": "audiocpp_cli",
                    "asr_model": str(home / "models/CrisperWhisper2.0-GGUF/crisperwhisper-2-large-q4_k.gguf"),
                    "asr_lang": "fr", "asr_backend": "cuda", "asr_extra": "",
                    "mfa_env": "aligner", "mfa_dict": "french_mfa", "mfa_model": "french_mfa",
                    "mfa_beam": "100", "phone": "a", "phone_pre": "30", "phone_post": "30", "phone_out": ""}
        self.v = {k: tk.StringVar(value=str(saved.get(k, defaults[k]))) for k in defaults}
        self.cut = tk.BooleanVar(value=saved.get("cut", True))
        self.full = tk.BooleanVar(value=saved.get("full", True))
        self.png = tk.BooleanVar(value=saved.get("png", True))
        self.stop_flag = False

        f = ttk.Frame(self, padding=8)
        f.pack(fill="x")
        f.columnconfigure(1, weight=1)

        r = 0
        for key, label in [("clips_dir", "Clips folder (MP3/WAV/…)"),
                           ("transcripts_tsv", "Transcripts TSV (path, sentence)"),
                           ("cache_dir", "Latent cache folder (.spk/.rvq)")]:
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(f, textvariable=self.v[key]).grid(row=r, column=1, columnspan=2, sticky="ew", pady=2)
            ttk.Button(f, text="…", width=3,
                       command=lambda k=key: self.browse(k)).grid(row=r, column=3)
            r += 1

        ttk.Label(f, text="Texts (pal, one per line)").grid(row=r, column=0, sticky="nw")
        self.txt_pal = tk.Text(f, height=3, width=50)
        self.txt_pal.insert("1.0", saved.get("texts_pal", "vendredi"))
        self.txt_pal.grid(row=r, column=1, columnspan=3, sticky="ew", pady=2)
        r += 1

        ttk.Label(f, text="Texts (non_pal, one per line)").grid(row=r, column=0, sticky="nw")
        self.txt_non_pal = tk.Text(f, height=3, width=50)
        self.txt_non_pal.insert("1.0", saved.get("texts_non_pal", "vendredi"))
        self.txt_non_pal.grid(row=r, column=1, columnspan=3, sticky="ew", pady=2)
        r += 1

        for key, label in [("out", "Output folder"), ("bin", "qwen-tts binary"),
                           ("codec_bin", "qwen-codec binary"),
                           ("model", "Talker GGUF (BASE)"),
                           ("codec", "Codec GGUF")]:
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(f, textvariable=self.v[key]).grid(row=r, column=1, columnspan=2, sticky="ew", pady=2)
            ttk.Button(f, text="…", width=3,
                       command=lambda k=key: self.browse(k)).grid(row=r, column=3)
            r += 1
        ttk.Label(f, text="Extra qwen-tts flags").grid(row=r, column=0, sticky="w")
        ttk.Entry(f, textvariable=self.v["extra"]).grid(row=r, column=1, columnspan=3, sticky="ew", pady=2)

        g = ttk.Frame(self, padding=(8, 0))
        g.pack(fill="x")
        for key, label, _d, width in FIELDS[:3]:
            ttk.Label(g, text=label).pack(side="left", padx=(0, 2))
            ttk.Entry(g, textvariable=self.v[key], width=width).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(g, text="Keep full takes", variable=self.full).pack(side="left", padx=10)
        ttk.Checkbutton(g, text="Placeholder PNGs", variable=self.png).pack(side="left", padx=10)

        c = ttk.Frame(self, padding=(8, 6))
        c.pack(fill="x")
        ttk.Checkbutton(c, text="Cut around the last burst:", variable=self.cut).pack(side="left")
        c2 = ttk.Frame(self, padding=(8, 0))
        c2.pack(fill="x")
        ttk.Label(c2, text="Burst detection:").pack(side="left")
        for i, (key, label, _d, width) in enumerate(FIELDS[3:]):
            row = c if i < 3 else c2
            ttk.Label(row, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(row, textvariable=self.v[key], width=width).pack(side="left")

        b = ttk.Frame(self, padding=8)
        b.pack(fill="x")
        self.go_btn = ttk.Button(b, text="Generate", command=self.go)
        self.go_btn.pack(side="left")
        ttk.Button(b, text="Recut only", command=self.recut).pack(side="left", padx=(6, 0))
        ttk.Button(b, text="Phone cut…", command=self.phone_dialog).pack(side="left", padx=(6, 0))
        ttk.Button(b, text="Stop", command=self.stop).pack(side="left", padx=6)
        self.bar = ttk.Progressbar(b, maximum=1)
        self.bar.pack(side="left", fill="x", expand=True, padx=8)

        lf = ttk.Frame(self, padding=(8, 0, 8, 8))
        lf.pack(fill="both", expand=True)
        self.logbox = tk.Text(lf, height=10, state="disabled", font="TkFixedFont")
        sb = ttk.Scrollbar(lf, command=self.logbox.yview)
        self.logbox.configure(yscrollcommand=sb.set)
        self.logbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # -- helpers

    def browse(self, key):
        p = filedialog.askdirectory() if key in ("out", "clips_dir", "cache_dir") else filedialog.askopenfilename()
        if p:
            self.v[key].set(p)

    def opts(self):
        o = {k: self.v[k].get().strip() for k in self.v}
        for k in INT_KEYS:
            o[k] = int(o[k])
        for k in FLOAT_KEYS:
            o[k] = float(o[k])
        o["text_pal"] = [l.strip() for l in self.txt_pal.get("1.0", "end").splitlines() if l.strip()]
        o["text_non_pal"] = [l.strip() for l in self.txt_non_pal.get("1.0", "end").splitlines() if l.strip()]
        o["cut"] = self.cut.get()
        o["full"] = self.full.get()
        o["no_png"] = not self.png.get()
        return o

    def save(self):
        d = {k: self.v[k].get() for k in self.v}
        d.update(cut=self.cut.get(), full=self.full.get(), png=self.png.get(),
                 texts_pal=self.txt_pal.get("1.0", "end").strip(),
                 texts_non_pal=self.txt_non_pal.get("1.0", "end").strip())
        try:
            CFG.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    def _begin(self):
        self.stop_flag = False
        self.go_btn.state(["disabled"])
        self.bar["value"] = 0
        self.logbox.configure(state="normal")
        self.logbox.delete("1.0", "end")
        self.logbox.configure(state="disabled")

    # -- run

    def go(self):
        try:
            o = self.opts()
        except ValueError:
            return messagebox.showerror("Error", "Check the numeric fields")
        for k in ("clips_dir", "transcripts_tsv", "cache_dir"):
            if not Path(o[k]).exists():
                return messagebox.showerror("Error", f"Not found: {o[k]}")
        if not Path(o["codec_bin"]).exists():
            return messagebox.showerror("Error", f"qwen-codec not found: {o['codec_bin']}")
        if not o["text_pal"] and not o["text_non_pal"]:
            return messagebox.showerror("Error", "Give at least one text (pal or non_pal)")
        self.save()
        self._begin()
        threading.Thread(target=self.work, args=(o,), daemon=True).start()

    def recut(self):
        try:
            o = self.opts()
        except ValueError:
            return messagebox.showerror("Error", "Check the numeric fields")
        full_dir = Path(o["out"]) / "full"
        if not full_dir.is_dir():
            return messagebox.showerror("Error", f"No full/ folder in {o['out']}")
        self.save()
        self._begin()
        threading.Thread(target=self.work_recut, args=(o,), daemon=True).start()

    def work(self, o):
        try:
            self.generate(o)
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
        finally:
            self.after(0, self.go_btn.state, ["!disabled"])

    def work_recut(self, o):
        try:
            self.recut_all(o)
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
        finally:
            self.after(0, self.go_btn.state, ["!disabled"])

    def stop(self):
        self.stop_flag = True

    def log(self, msg):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", msg + "\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def prog(self, n, total):
        self.bar["maximum"], self.bar["value"] = total, n

    # -- the actual work

    def recut_all(self, o):
        log = lambda m: self.after(0, self.log, m)
        out = Path(o["out"])
        full_dir = out / "full"
        wavs = sorted(full_dir.glob("*.wav"))
        if not wavs:
            log(f"nothing to recut in {full_dir}")
            return
        log(f"recutting {len(wavs)} file(s)…")
        ok = no = 0
        for n, src in enumerate(wavs, 1):
            if self.stop_flag:
                log("stopped")
                break
            dst = out / src.name
            try:
                x, sr = sf.read(str(src), dtype="float32")
                x = x if x.ndim == 1 else x.mean(1)
                c = cut_last_burst(x, sr, o["pre_ms"], o["post_ms"], o["tail_ms"],
                                   o["hp"], o["frame_ms"], o["thr_db"])
                if c is None:
                    dst.unlink(missing_ok=True)
                    no += 1
                    log(f"[{n}/{len(wavs)}] {src.name}  no_burst")
                else:
                    sf.write(str(dst), c, sr)
                    ok += 1
                    log(f"[{n}/{len(wavs)}] {src.name}  {round(len(c) / sr * 1000, 1)} ms")
            except Exception as e:
                no += 1
                log(f"[{n}/{len(wavs)}] {src.name}  ERROR {e}")
            self.after(0, self.prog, n, len(wavs))
        log(f"done: {ok} recut, {no} problems")

    def generate(self, o):
        log = lambda m: self.after(0, self.log, m)
        out = Path(o["out"])
        out.mkdir(parents=True, exist_ok=True)
        full_dir = out / "full"
        if o["full"]:
            full_dir.mkdir(exist_ok=True)
        cache_dir = Path(o["cache_dir"])

        rng = random.Random() if not o["seed"] else random.Random(int(o["seed"]))

        jobs = []
        for label in ("pal", "non_pal"):
            texts = o["text_pal"] if label == "pal" else o["text_non_pal"]
            for ti, t in enumerate(texts):
                for k in range(o["takes"]):
                    clip, ref_text = pick_reference(Path(o["clips_dir"]), Path(o["transcripts_tsv"]), rng)
                    jobs.append((label, ti, t, k, clip, ref_text))

        distinct = {}
        for _, _, _, _, clip, ref_text in jobs:
            distinct.setdefault(clip, ref_text)

        log(f"precomputing latents for {len(distinct)} distinct reference(s)…")
        latents = {}
        for i, (clip, ref_text) in enumerate(distinct.items(), 1):
            if self.stop_flag:
                log("stopped")
                return
            log(f"[{i}/{len(distinct)}] {clip.name}")
            try:
                latents[clip] = ensure_latents(
                    clip, Path(o["codec_bin"]), Path(o["codec"]), Path(o["model"]), cache_dir, log)
            except Exception as e:
                log(f"  SKIP {clip.name}: {e}")
                latents[clip] = None

        rows = []
        voices = []
        total = len(jobs)
        try:
            for n, (label, ti, text, take, clip, ref_text) in enumerate(jobs, 1):
                if self.stop_flag:
                    log("stopped")
                    break
                lat = latents.get(clip)
                if lat is None:
                    rows.append(dict(file="", label=label, text=text, take=take,
                                     status="no_latents", dur_ms="",
                                     ref_clip=clip.name, ref_text=ref_text))
                    continue
                spk, rvq = lat
                voices.append({"ref_clip": str(clip), "ref_text": ref_text,
                               "spk": str(spk), "rvq": str(rvq),
                               "model": o["model"], "label": label, "job": n})

                name = f"clone_{take}_{ti}_{slug(text)}_{label}"
                wav = out / f"{name}.wav"
                status = "exists" if wav.exists() else "ok"
                log(f"[{n}/{total}] {name}  ref={clip.name}")
                if status == "ok":
                    ref_txt = cache_dir / f"{clip.stem}.ref.txt"
                    if not ref_txt.exists():
                        ref_txt.write_text(ref_text, encoding="utf-8")
                    cmd = [o["bin"],
                           "--model", o["model"],
                           "--codec", o["codec"],
                           "--ref-spk", str(spk),
                           "--ref-rvq", str(rvq),
                           "--ref-text", str(ref_txt),
                           "--lang", o["lang"],
                           "-o", str(wav),
                           *shlex.split(o["extra"])]
                    try:
                        run_cmd(cmd, text, lambda: self.stop_flag)
                        if o["full"] or o["cut"]:
                            x, sr = sf.read(str(wav), dtype="float32")
                            x = x if x.ndim == 1 else x.mean(1)
                            if o["full"]:
                                sf.write(str(full_dir / wav.name), x, sr)
                        if o["cut"]:
                            c = cut_last_burst(x, sr, o["pre_ms"], o["post_ms"], o["tail_ms"],
                                               o["hp"], o["frame_ms"], o["thr_db"])
                            if c is None:
                                wav.unlink()
                                status = "no_burst"
                            else:
                                sf.write(str(wav), c, sr)
                    except InterruptedError:
                        wav.unlink(missing_ok=True)
                        log("stopped")
                        break
                    except subprocess.CalledProcessError as e:
                        status = "failed: " + e.stderr.decode(errors="replace")[-200:].replace("\n", " ")
                        wav.unlink(missing_ok=True)
                    except FileNotFoundError:
                        raise ValueError(f"Cannot run {o['bin']}")
                dur = round(sf.info(str(wav)).duration * 1000, 1) if wav.exists() else ""
                if wav.exists() and not o["no_png"] and not wav.with_suffix(".png").exists():
                    Image.new("RGB", PNG_SIZE, "white").save(wav.with_suffix(".png"))
                rows.append(dict(file=wav.name, label=label, text=text, take=take,
                                 status=status, dur_ms=dur,
                                 ref_clip=clip.name, ref_text=ref_text))
                self.after(0, self.prog, n, total)
        finally:
            if voices:
                (out / "voices_used.json").write_text(
                    json.dumps(voices, ensure_ascii=False, indent=1), encoding="utf-8")
            if rows:
                with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
        bad = [r for r in rows if r["status"] not in ("ok", "exists")]
        log(f"done: {len(rows) - len(bad)} clips, {len(bad)} problems (see {out / 'manifest.csv'})")

    # -- phone cut: transcribe (audiocpp_cli) -> MFA -> cut chosen phone

    def phone_dialog(self):
        d = tk.Toplevel(self)
        d.title("Cut one phone from every clip")
        d.transient(self)
        d.grab_set()
        if not self.v["phone_out"].get():
            self.v["phone_out"].set(str(Path(self.v["clips_dir"].get()) / "phone_cuts"))

        # Removed asr_bin, asr_model, asr_lang, asr_backend, and asr_extra
        rows = [("mfa_env", "Conda env (MFA)"),
                ("mfa_dict", "MFA dictionary"),
                ("mfa_model", "MFA acoustic model"),
                ("mfa_beam", "MFA beam"),
                ("phone", "Phone (regex, comma = several)"),
                ("phone_pre", "pre ms"),
                ("phone_post", "post ms"),
                ("phone_out", "Output folder")]

        f = ttk.Frame(d, padding=8)
        f.pack(fill="x")
        f.columnconfigure(1, weight=1)
        for r, (key, label) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w")
            ttk.Entry(f, textvariable=self.v[key], width=52).grid(row=r, column=1, sticky="ew", pady=1)
        bb = ttk.Frame(d, padding=8)
        bb.pack(fill="x")

        def run():
            try:
                float(self.v["phone_pre"].get())
                float(self.v["phone_post"].get())
            except ValueError:
                return messagebox.showerror("Error", "pre/post must be numbers", parent=d)
            if not Path(self.v["out"].get()).is_dir():
                return messagebox.showerror("Error", "Output folder not found", parent=d)
            if not self.v["phone"].get().strip():
                return messagebox.showerror("Error", "Give a phone (e.g. a or o.*)", parent=d)
            d.destroy()
            self.save()
            self._begin()
            threading.Thread(target=self.work_phone, daemon=True).start()

        ttk.Button(bb, text="Run", command=run).pack(side="left")
        ttk.Button(bb, text="Cancel", command=d.destroy).pack(side="left", padx=6)

    def work_phone(self):
        try:
            self.phone_cut()
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
        finally:
            self.after(0, self.go_btn.state, ["!disabled"])

    def phone_cut(self):
        log = lambda m: self.after(0, self.log, m)
        o = {k: self.v[k].get().strip() for k in
             ("clips_dir", "asr_bin", "asr_model", "asr_lang", "asr_backend",
              "asr_extra", "mfa_env", "mfa_dict", "mfa_model", "mfa_beam",
              "phone", "phone_pre", "phone_post", "phone_out")}
        pre, post = float(o["phone_pre"]), float(o["phone_post"])
        pats = [re.compile(p.strip()) for p in o["phone"].split(",") if p.strip()]

        # Load texts from the non_pal GUI text field
        texts_non_pal = [l.strip() for l in self.txt_non_pal.get("1.0", "end").splitlines() if l.strip()]

        out_base = Path(self.v["out"].get().strip())
        clips_dir = out_base / "full" if (out_base / "full").is_dir() else out_base

        work = clips_dir / ".phone_work"
        corpus, aligned = work / "corpus", work / "aligned"
        outdir = Path(o["phone_out"])
        outdir.mkdir(parents=True, exist_ok=True)
        corpus.mkdir(parents=True, exist_ok=True)

        clips = [p for p in sorted(clips_dir.iterdir()) if p.suffix.lower() in AUDIO_EXT]
        if not clips:
            raise ValueError(f"No audio files in {clips_dir}")

        log(f"preparing {len(clips)} clip(s) with non_pal prompt texts…")
        pattern = re.compile(r"^clone_\d+_(\d+)_.+?_(pal|non_pal)$")

        for c in clips:
            if self.stop_flag:
                log("stopped")
                return

            m = pattern.match(c.stem)
            if not m:
                log(f"  SKIP {c.name}: name doesn't match clone pattern")
                continue

            ti = int(m.group(1))
            if ti >= len(texts_non_pal):
                log(f"  SKIP {c.name}: index {ti} out of bounds for non_pal texts")
                continue

            sentence = texts_non_pal[ti]

            wav_dst = corpus / f"{c.stem}.wav"
            if not wav_dst.exists():
                try:
                    to_wav_24k_mono(c, corpus)
                except Exception as e:
                    log(f"  SKIP {c.name}: {e}")
                    continue

            lab_in_full = clips_dir / f"{c.stem}.lab"
            lab_in_corpus = corpus / f"{c.stem}.lab"

            lab_in_full.write_text(sentence, encoding="utf-8")
            lab_in_corpus.write_text(sentence, encoding="utf-8")

        wavs = sorted(corpus.glob("*.wav"))
        missing = [w for w in wavs if not w.with_suffix(".lab").exists()]
        if missing:
            sk = work / "skipped"
            sk.mkdir(exist_ok=True)
            for w in missing:
                w.replace(sk / w.name)
            wavs = [w for w in wavs if w not in missing]
            log(f"!! {len(missing)} clip(s) without transcript moved to {sk}")

        if not wavs:
            raise RuntimeError("nothing left to align")

        aligned.mkdir(parents=True, exist_ok=True)
        cmd = ["conda", "run", "--no-capture-output", "-n", o["mfa_env"], "mfa", "align",
               str(corpus), o["mfa_dict"], o["mfa_model"], str(aligned),
               "--clean", "--single_speaker", "--beam", o["mfa_beam"] or "100"]
        log("mfa: " + " ".join(shlex.quote(c) for c in cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("mfa align failed:\n" + (r.stderr or r.stdout)[-500:])
        log(f"aligned {len(list(aligned.glob('*.TextGrid')))} TextGrid(s)")

        n_cuts = 0
        for i, w in enumerate(wavs, 1):
            if self.stop_flag:
                log("stopped")
                return
            tg = aligned / (w.stem + ".TextGrid")
            if not tg.exists():
                log(f"  {w.stem}: no TextGrid")
                continue
            hits = [(a, b, s) for a, b, s in read_phones(tg)
                    if any(p.fullmatch(s) for p in pats)]
            if not hits:
                log(f"  {w.stem}: no '{o['phone']}'")
                continue
            x, sr = sf.read(str(w), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            for j, (a, b, s) in enumerate(hits, 1):
                s0 = max(0, int((a - pre / 1000) * sr))
                s1 = min(len(x), int((b + post / 1000) * sr))
                if s1 > s0:
                    sf.write(str(outdir / f"{w.stem}_{slug(s)}_{j}.wav"), x[s0:s1], sr)
                    n_cuts += 1
            log(f"  {w.stem}: {len(hits)} cut(s)")
            self.after(0, self.prog, i, len(wavs))
        log(f"done: {n_cuts} phone cut(s) -> {outdir}")


if __name__ == "__main__":
    App().mainloop()
