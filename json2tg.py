#!/usr/bin/env python3
"""Convert ASR word-timestamp JSON into a TextGrid (utterance tier) for MFA.

Input: JSON list of {"start_sample", "end_sample", "word", ...}
       (or an object with a "words" key). Truncated lists like a pasted
       fragment ending in "}," are tolerated.

Examples:
  json2tg.py words.json -o audio.TextGrid --wav audio.wav
  json2tg.py words.json --sr 16000 --gap 0.4 > audio.TextGrid
  cat words.json | json2tg.py - --sr 24000 -o out.TextGrid
"""
import argparse
import json
import os
import re
import subprocess
import sys
import wave


def load_words(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # tolerate truncated/pasted fragments: salvage every complete {...} object
        objs = re.findall(r"\{[^{}]*\}", text)
        if not objs:
            sys.exit("error: could not parse any word objects from input")
        data = [json.loads(o) for o in objs]
    if isinstance(data, dict):
        data = data.get("words", data.get("segments", []))
    return data


COMMON_SR = [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000]


def audio_duration(path):
    try:
        with wave.open(path) as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        pass
    try:  # non-wav (mp3, flac, ...) via ffprobe
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path], text=True)
        return float(out.strip())
    except Exception:
        return None


def detect_sr(words, dur):
    """Indices are samples at *some* rate. Last word must end before the audio
    does, so the true rate is >= last_end / duration. Pick the smallest common
    rate that satisfies that (closest fit)."""
    last = max(w["end_sample"] for w in words)
    need = last / dur
    for sr in COMMON_SR:
        if sr >= need * 0.98:
            return sr
    return COMMON_SR[-1]


def group(words, sr, gap):
    utts, cur = [], []
    for w in words:
        s, e = w["start_sample"] / sr, w["end_sample"] / sr
        tok = w["word"].replace("\u2019", "'").strip()
        if not tok:
            continue
        if cur and s - cur[-1][2] > gap:
            utts.append(cur)
            cur = []
        cur.append((tok, s, e))
    if cur:
        utts.append(cur)
    return utts


def esc(s):
    return s.replace('"', '""')


def build(utts, xmax, tier_name):
    ivs, t, dropped = [], 0.0, 0
    for u in utts:
        s, e = u[0][1], u[-1][2]
        txt = " ".join(x[0] for x in u)
        s = max(s, t)  # guard against overlaps
        if e <= s:  # zero-length or fully inside the previous utterance
            if ivs and ivs[-1][2] and ivs[-1][1] == t:
                a, b, prev = ivs[-1]
                ivs[-1] = (a, b, prev + " " + txt)  # keep the words, merge into previous
            else:
                dropped += 1
            continue
        if s > t:
            ivs.append((t, s, ""))
        ivs.append((s, e, txt))
        t = e
    if dropped:
        print(f"warning: dropped {dropped} zero-length utterance(s)", file=sys.stderr)
    if t < xmax:
        ivs.append((t, xmax, ""))
    out = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0",
        f"xmax = {xmax:.4f}",
        "tiers? <exists>",
        "size = 1",
        "item []:",
        "    item [1]:",
        '        class = "IntervalTier"',
        f'        name = "{esc(tier_name)}"',
        "        xmin = 0",
        f"        xmax = {xmax:.4f}",
        f"        intervals: size = {len(ivs)}",
    ]
    for i, (a, b, txt) in enumerate(ivs, 1):
        out += [
            f"        intervals [{i}]:",
            f"            xmin = {a:.4f}",
            f"            xmax = {b:.4f}",
            f'            text = "{esc(txt)}"',
        ]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="JSON file, or - for stdin")
    p.add_argument("-o", "--output", help="output TextGrid (default: stdout)")
    p.add_argument("--sr", type=int, help="sample rate of the sample indices (default: auto-detect from the audio, else 16000)")
    p.add_argument("--gap", type=float, default=0.5, help="silence (s) that splits utterances (default 0.5)")
    p.add_argument("--wav", help="audio file (default: same basename as the input, .wav); used for sr detection and TextGrid duration")
    p.add_argument("--duration", type=float, help="total duration in seconds (overrides --wav)")
    p.add_argument("--tier", default="utterances", help="tier name; use the speaker name for MFA multi-speaker")
    a = p.parse_args()

    text = sys.stdin.read() if a.input == "-" else open(a.input, encoding="utf-8").read()
    words = load_words(text)
    if not words:
        sys.exit("error: no words found")

    audio = a.wav
    if not audio and a.input != "-":
        guess = os.path.splitext(a.input)[0] + ".wav"
        if os.path.exists(guess):
            audio = guess
    adur = audio_duration(audio) if audio else None

    sr = a.sr
    if sr is None:
        if adur:
            sr = detect_sr(words, adur)
            tail = adur - max(w["end_sample"] for w in words) / sr
            print(f"auto sr = {sr} Hz (audio {adur:.2f}s, trailing gap {tail:.2f}s)", file=sys.stderr)
            if tail > 3:
                print("warning: large trailing gap, sr guess may be too low; pass --sr to override", file=sys.stderr)
        else:
            sr = 16000
            print("warning: no audio found to detect sr, assuming 16000 (use --wav or --sr)", file=sys.stderr)

    utts = group(words, sr, a.gap)
    if not utts:
        sys.exit("error: no words found")

    last = utts[-1][-1][2]
    if a.duration:
        xmax = a.duration
    elif adur:
        xmax = adur
    else:
        xmax = last + 0.1
    xmax = max(xmax, last)

    tg = build(utts, xmax, a.tier)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(tg)
        print(f"wrote {a.output}: {len(utts)} utterances", file=sys.stderr)
    else:
        sys.stdout.write(tg)


if __name__ == "__main__":
    main()
