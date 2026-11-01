#!/usr/bin/env python3
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import subprocess
import os
import json
import threading
import sys

# --- Configuration ---
QWEN_TTS_BIN = "/home/joe/qwentts.cpp/build/qwen-tts"  # CHANGE THIS if your binary is elsewhere
CONFIG_FILE = os.path.expanduser("~/.qwentts_gui_config.json")

# Default paths from your provided list
DEFAULT_MODELS = [
    "/home/joe/qwentts.cpp/models/qwen-talker-0.6b-base-Q8_0.gguf",
    "/home/joe/qwentts.cpp/models/qwen-talker-0.6b-customvoice-Q8_0.gguf",
    "/home/joe/qwentts.cpp/models/qwen-talker-1.7b-voicedesign-Q8_0.gguf",
    "/home/joe/qwentts.cpp/models/qwen-talker-1.7b-base-Q8_0.gguf",
    "/home/joe/qwentts.cpp/models/qwen-talker-0.6b-base-Q4_K_M.gguf",
    "/home/joe/qwentts.cpp/models/qwen-talker-0.6b-base-F32.gguf",
    "/home/joe/qwentts.cpp/models/qwen-talker-1.7b-base-Q4_K_M.gguf",
]
DEFAULT_CODECS = [
    "/home/joe/qwentts.cpp/models/qwen-tokenizer-12hz-Q8_0.gguf",
    "/home/joe/qwentts.cpp/models/qwen-tokenizer-12hz-F32.gguf",
    "/home/joe/qwentts.cpp/models/qwen-tokenizer-12hz-Q4_K_M.gguf",
]

class QwenTTSGui:
    def __init__(self, root):
        self.root = root
        self.root.title("Qwen TTS GUI (qwentts.cpp)")
        self.root.geometry("800x750")

        self.config = self.load_config()
        self.model_mode = "base"  # base, customvoice, voicedesign

        self.create_widgets()
        self.apply_config()
        self.update_ui_for_mode()

    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def save_config(self):
        cfg = {
            "model_path": self.model_var.get(),
            "codec_path": self.codec_var.get(),
            "ref_wav": self.ref_wav_var.get(),
            "last_output_dir": self.output_dir_var.get(),
        }
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(cfg, f, indent=2)
        except Exception as e:
            print(f"Could not save config: {e}")

    def create_widgets(self):
        # --- Model & Codec Selection ---
        frame_models = ttk.LabelFrame(self.root, text="Model & Codec", padding=10)
        frame_models.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame_models, text="Talker GGUF:").grid(row=0, column=0, sticky="w")
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(frame_models, textvariable=self.model_var, width=70)
        self.model_combo['values'] = DEFAULT_MODELS
        self.model_combo.grid(row=0, column=1, padx=5)
        self.model_combo.bind("<<ComboboxSelected>>", self.on_model_change)
        self.model_combo.bind("<KeyRelease>", self.on_model_change) # For manual typing
        ttk.Button(frame_models, text="Browse...", command=lambda: self.browse_file(self.model_var, "GGUF files", "*.gguf")).grid(row=0, column=2)

        ttk.Label(frame_models, text="Codec GGUF:").grid(row=1, column=0, sticky="w", pady=5)
        self.codec_var = tk.StringVar()
        self.codec_combo = ttk.Combobox(frame_models, textvariable=self.codec_var, width=70)
        self.codec_combo['values'] = DEFAULT_CODECS
        self.codec_combo.grid(row=1, column=1, padx=5)
        ttk.Button(frame_models, text="Browse...", command=lambda: self.browse_file(self.codec_var, "GGUF files", "*.gguf")).grid(row=1, column=2)

        # --- Mode & Parameters ---
        frame_params = ttk.LabelFrame(self.root, text="Mode & Parameters", padding=10)
        frame_params.pack(fill="x", padx=10, pady=5)

        self.mode_label = ttk.Label(frame_params, text="Detected Mode: base", font=("", 10, "bold"))
        self.mode_label.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))

        # Speaker (customvoice only)
        self.speaker_label = ttk.Label(frame_params, text="Speaker:")
        self.speaker_var = tk.StringVar(value="vivian")
        self.speaker_entry = ttk.Combobox(frame_params, textvariable=self.speaker_var,
                                          values=["serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan"])

        # Instruct (voicedesign or customvoice optional)
        self.instruct_label = ttk.Label(frame_params, text="Instruct (style):")
        self.instruct_var = tk.StringVar()
        self.instruct_entry = ttk.Entry(frame_params, textvariable=self.instruct_var, width=60)

        # Reference WAV (base only)
        self.ref_label = ttk.Label(frame_params, text="Reference WAV (for cloning):")
        self.ref_wav_var = tk.StringVar()
        self.ref_entry = ttk.Entry(frame_params, textvariable=self.ref_wav_var, width=50)
        self.ref_btn = ttk.Button(frame_params, text="Browse...", command=lambda: self.browse_file(self.ref_wav_var, "WAV files", "*.wav"))

        # Reference Text (optional, for ICL clone mode)
        self.ref_text_label = ttk.Label(frame_params, text="Ref Transcript (optional):")
        self.ref_text_var = tk.StringVar()
        self.ref_text_entry = ttk.Entry(frame_params, textvariable=self.ref_text_var, width=50)
        self.ref_text_btn = ttk.Button(frame_params, text="Browse...", command=lambda: self.browse_file(self.ref_text_var, "Text files", "*.txt"))

        # Language
        ttk.Label(frame_params, text="Language:").grid(row=10, column=0, sticky="w", pady=5)
        self.lang_var = tk.StringVar(value="English")
        ttk.Combobox(frame_params, textvariable=self.lang_var,
                     values=["English", "Chinese", "auto"]).grid(row=10, column=1, sticky="w", padx=5)

        # Grid layout for params (dynamic visibility handled later)
        self.speaker_label.grid(row=1, column=0, sticky="w")
        self.speaker_entry.grid(row=1, column=1, sticky="w", padx=5, pady=2)
        self.instruct_label.grid(row=2, column=0, sticky="w")
        self.instruct_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=5, pady=2)
        self.ref_label.grid(row=3, column=0, sticky="w")
        self.ref_entry.grid(row=3, column=1, sticky="ew", padx=5, pady=2)
        self.ref_btn.grid(row=3, column=2)
        self.ref_text_label.grid(row=4, column=0, sticky="w")
        self.ref_text_entry.grid(row=4, column=1, sticky="ew", padx=5, pady=2)
        self.ref_text_btn.grid(row=4, column=2)

        frame_params.columnconfigure(1, weight=1)

        # --- Input Text ---
        frame_input = ttk.LabelFrame(self.root, text="Input Text (comma-separated for multiple outputs)", padding=10)
        frame_input.pack(fill="both", expand=True, padx=10, pady=5)

        self.text_input = scrolledtext.ScrolledText(frame_input, height=8, wrap="word")
        self.text_input.pack(fill="both", expand=True)
        self.text_input.insert("1.0", "Hello, world, this is a test")

        # --- Output ---
        frame_output = ttk.LabelFrame(self.root, text="Output", padding=10)
        frame_output.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame_output, text="Output Directory:").grid(row=0, column=0, sticky="w")
        self.output_dir_var = tk.StringVar(value=os.path.expanduser("~/qwentts_output"))
        ttk.Entry(frame_output, textvariable=self.output_dir_var, width=60).grid(row=0, column=1, padx=5)
        ttk.Button(frame_output, text="Browse...", command=lambda: self.browse_dir(self.output_dir_var)).grid(row=0, column=2)

        # --- Actions ---
        frame_actions = ttk.Frame(self.root)
        frame_actions.pack(fill="x", padx=10, pady=10)

        self.btn_generate = ttk.Button(frame_actions, text="Generate", command=self.start_generation)
        self.btn_generate.pack(side="left", padx=5)

        self.btn_stop = ttk.Button(frame_actions, text="Stop", command=self.stop_generation, state="disabled")
        self.btn_stop.pack(side="left", padx=5)

        self.progress = ttk.Progressbar(frame_actions, mode='indeterminate')
        self.progress.pack(side="left", fill="x", expand=True, padx=10)

        # --- Log ---
        self.log_text = scrolledtext.ScrolledText(self.root, height=6, state="disabled")
        self.log_text.pack(fill="both", expand=False, padx=10, pady=(0, 10))

        self.process = None
        self.stop_flag = False

    def apply_config(self):
        self.model_var.set(self.config.get("model_path", DEFAULT_MODELS[0]))
        self.codec_var.set(self.config.get("codec_path", DEFAULT_CODECS[0]))
        self.ref_wav_var.set(self.config.get("ref_wav", ""))
        self.output_dir_var.set(self.config.get("last_output_dir", os.path.expanduser("~/qwentts_output")))
        self.on_model_change()

    def on_model_change(self, event=None):
        path = self.model_var.get()
        path_lower = path.lower()
        if "-customvoice-" in path_lower:
            self.model_mode = "customvoice"
        elif "-voicedesign-" in path_lower:
            self.model_mode = "voicedesign"
        elif "-base-" in path_lower:
            self.model_mode = "base"
        else:
            self.model_mode = "unknown"

        self.mode_label.config(text=f"Detected Mode: {self.model_mode}")
        self.update_ui_for_mode()

    def update_ui_for_mode(self):
        mode = self.model_mode

        # Reset visibility
        for w in [self.speaker_label, self.speaker_entry, self.instruct_label, self.instruct_entry,
                  self.ref_label, self.ref_entry, self.ref_btn, self.ref_text_label, self.ref_text_entry, self.ref_text_btn]:
            w.grid_remove()

        if mode == "base":
            # Base: Voice Cloning. Shows Ref WAV and Ref Text.
            self.ref_label.grid(row=3, column=0, sticky="w")
            self.ref_entry.grid(row=3, column=1, sticky="ew", padx=5, pady=2)
            self.ref_btn.grid(row=3, column=2)
            self.ref_text_label.grid(row=4, column=0, sticky="w")
            self.ref_text_entry.grid(row=4, column=1, sticky="ew", padx=5, pady=2)
            self.ref_text_btn.grid(row=4, column=2)
            self.instruct_label.grid(row=2, column=0, sticky="w")
            self.instruct_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=5, pady=2)
            self.instruct_entry.config(state="normal")
            # Disable instruct for base (CLI rejects it for base)
            self.instruct_entry.config(state="disabled")

        elif mode == "customvoice":
            # CustomVoice: Shows Speaker and optional Instruct.
            self.speaker_label.grid(row=1, column=0, sticky="w")
            self.speaker_entry.grid(row=1, column=1, sticky="w", padx=5, pady=2)
            self.instruct_label.grid(row=2, column=0, sticky="w")
            self.instruct_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=5, pady=2)
            self.instruct_entry.config(state="normal")

        elif mode == "voicedesign":
            # VoiceDesign: Requires Instruct.
            self.instruct_label.grid(row=2, column=0, sticky="w")
            self.instruct_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=5, pady=2)
            self.instruct_entry.config(state="normal")

        self.root.update_idletasks()

    def browse_file(self, var, filetypes_label, pattern):
        path = filedialog.askopenfilename(filetypes=[(filetypes_label, pattern), ("All files", "*.*")])
        if path:
            var.set(path)
            if var == self.model_var:
                self.on_model_change()

    def browse_dir(self, var):
        path = filedialog.askdirectory()
        if path:
            var.set(path)

    def log(self, msg):
        self.log_text.config(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def start_generation(self):
        model = self.model_var.get()
        codec = self.codec_var.get()

        if not os.path.exists(QWEN_TTS_BIN):
            messagebox.showerror("Error", f"Binary not found at {QWEN_TTS_BIN}\nPlease update QWEN_TTS_BIN in the script.")
            return
        if not os.path.exists(model):
            messagebox.showerror("Error", "Talker model file not found.")
            return
        if not os.path.exists(codec):
            messagebox.showerror("Error", "Codec file not found.")
            return

        raw_text = self.text_input.get("1.0", "end").strip()
        if not raw_text:
            messagebox.showerror("Error", "No input text.")
            return

        # Split by comma
        items = [s.strip() for s in raw_text.split(",") if s.strip()]
        if not items:
            messagebox.showerror("Error", "No valid items after splitting by comma.")
            return

        out_dir = self.output_dir_var.get()
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            messagebox.showerror("Error", f"Cannot create output dir: {e}")
            return

        # Build base command
        cmd_base = [QWEN_TTS_BIN, "--model", model, "--codec", codec]

        # Add mode specific flags
        mode = self.model_mode
        if mode == "customvoice":
            spk = self.speaker_var.get().strip()
            if spk:
                cmd_base.extend(["--speaker", spk])
            instruct = self.instruct_var.get().strip()
            if instruct:
                cmd_base.extend(["--instruct", instruct])
        elif mode == "voicedesign":
            instruct = self.instruct_var.get().strip()
            if not instruct:
                messagebox.showerror("Error", "VoiceDesign requires an instruct description.")
                return
            cmd_base.extend(["--instruct", instruct])
        elif mode == "base":
            ref = self.ref_wav_var.get().strip()
            if ref:
                cmd_base.extend(["--ref-wav", ref])
                ref_text = self.ref_text_var.get().strip()
                if ref_text and os.path.exists(ref_text):
                    cmd_base.extend(["--ref-text", ref_text])
                elif ref_text:
                    self.log(f"Warning: Ref transcript not found at {ref_text}, ignoring.")
            else:
                # Base model without ref is allowed? Docs suggest ref is needed for cloning, but base can also do named speakers?
                # Actually docs say: "Base only: --ref-wav". It might run without it but likely sounds random.
                self.log("Note: Base model selected but no reference WAV provided. Output may be random voice.")

        lang = self.lang_var.get().strip()
        if lang and lang != "auto":
            cmd_base.extend(["--lang", lang])

        # Start thread
        self.stop_flag = False
        self.btn_generate.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.progress.start()
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

        thread = threading.Thread(target=self.run_batch, args=(cmd_base, items, out_dir))
        thread.daemon = True
        thread.start()

    def run_batch(self, cmd_base, items, out_dir):
        total = len(items)
        for idx, text in enumerate(items):
            if self.stop_flag:
                self.log("Stopped by user.")
                break

            safe_name = "".join(c if c.isalnum() or c in (' ', '_', '-') else '_' for c in text)[:50].strip()
            if not safe_name:
                safe_name = f"item_{idx}"
            out_path = os.path.join(out_dir, f"{idx+1:03d}_{safe_name}.wav")

            cmd = cmd_base + ["-o", out_path]

            self.log(f"[{idx+1}/{total}] Generating: '{text}' -> {out_path}")

            try:
                # Input text via stdin
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
                self.process = proc
                stdout, stderr = proc.communicate(input=text)

                if self.stop_flag:
                    proc.terminate()
                    break

                if proc.returncode != 0:
                    self.log(f"  Error (code {proc.returncode}): {stderr[:500]}")
                else:
                    self.log(f"  Success.")
                    if stderr:
                        # Sometimes logs go to stderr
                        self.log(f"  Info: {stderr[:200]}")
            except Exception as e:
                self.log(f"  Exception: {e}")

        self.process = None
        self.root.after(0, self.finish_generation)

    def finish_generation(self):
        self.progress.stop()
        self.btn_generate.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.log("Done.")

    def stop_generation(self):
        self.stop_flag = True
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.log("Stop requested...")

if __name__ == "__main__":
    # Check Tkinter availability
    try:
        root = tk.Tk()
    except tk.TclError:
        print("Tkinter not available. Please install python3-tk.")
        sys.exit(1)

    app = QwenTTSGui(root)
    root.mainloop()
