"""Desktop workspace for reference indexing and excerpt identification."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, scrolledtext

from .engine import Engine

NAVY = "#0b1929"
PANEL = "#152b40"
CYAN = "#76e2ef"
WHITE = "#f2f6fa"
MUTED = "#aec1d0"


def label(parent, text, size, color, background, *, bold=False):
    return tk.Label(parent, text=text, fg=color, bg=background, anchor="w",
                    font=("Helvetica", size, "bold" if bold else "normal"))


def launch(db, url, api_key):
    root = tk.Tk()
    root.title("SpectralMatch Studio")
    root.geometry("840x650")
    root.minsize(620, 540)
    root.configure(bg=NAVY)
    pool = ThreadPoolExecutor(max_workers=1)
    header = tk.Frame(root, bg=PANEL, padx=32, pady=14)
    header.pack(fill="x")
    label(header, "SPECTRALMATCH", 16, WHITE, PANEL, bold=True).pack(side="left")
    label(header, "AUDIO SYSTEMS", 10, CYAN, PANEL).pack(side="right")
    tk.Frame(root, bg=CYAN, height=2).pack(fill="x")
    body = tk.Frame(root, bg=NAVY, padx=32, pady=22)
    body.pack(fill="both", expand=True)
    label(body, "Recognition workspace", 29, WHITE, NAVY, bold=True).pack(fill="x")
    destination = "Remote Qdrant" if url else str(Path(db).resolve())
    label(body, f"Index  /  {destination}", 11, MUTED, NAVY).pack(fill="x", pady=(4, 20))
    actions = tk.Frame(body, bg=NAVY)
    actions.pack(fill="x")
    buttons = []

    def choose(indexing):
        if indexing:
            paths = filedialog.askopenfilenames(title="Choose reference audio")
        else:
            path = filedialog.askopenfilename(title="Choose an audio excerpt")
            paths = [path] if path else []
        if not paths:
            return
        for button in buttons:
            button.configure(state="disabled")
        status.configure(text="Indexing references…" if indexing else "Searching index…")

        def process():
            lines = []
            engine = Engine(db, url, api_key)
            try:
                for path in paths:
                    try:
                        if indexing:
                            _, count = engine.add_file(path)
                            lines.append(f"{Path(path).name}  ·  {count:,} landmarks indexed")
                        else:
                            match = engine.recognize_file(path)
                            lines.append(f"Excerpt  /  {Path(path).name}")
                            if match:
                                lines.extend([f"Match  /  {match.title}",
                                              f"Offset  {match.offset_seconds:.2f} s    •    {match.votes:,} aligned votes"])
                            else:
                                lines.append("No match found. Check that the reference is indexed.")
                    except Exception as exc:
                        lines.append(f"{Path(path).name}  ·  Error  /  {exc}")
            finally:
                engine.close()
            return lines

        future = pool.submit(process)

        def finish():
            if not future.done():
                root.after(120, finish)
                return
            try:
                lines = future.result()
            except Exception as exc:
                lines = [f"Index error  /  {exc}"]
            output.configure(state="normal")
            output.insert("end", "\n".join(lines) + "\n\n")
            output.see("end")
            output.configure(state="disabled")
            status.configure(text="Ready")
            for button in buttons:
                button.configure(state="normal")
        finish()

    for col, (title, description, action) in enumerate([
        ("Reference library", "Index recordings for recognition.", "Add recordings…"),
        ("Identify audio", "Find the source of an excerpt.", "Choose excerpt…"),
    ]):
        actions.columnconfigure(col, weight=1, uniform="card")
        card = tk.Frame(actions, bg=PANEL, padx=18, pady=16)
        card.grid(row=0, column=col, sticky="nsew", padx=(0, 6) if col == 0 else (6, 0))
        label(card, title, 19, WHITE, PANEL, bold=True).pack(fill="x")
        label(card, description, 11, MUTED, PANEL).pack(fill="x", pady=(5, 16))
        button = tk.Button(card, text=action, command=lambda index=col == 0: choose(index),
                           highlightbackground=PANEL, padx=10, pady=5)
        button.pack(anchor="w")
        buttons.append(button)
    bar = tk.Frame(body, bg=NAVY)
    bar.pack(fill="x", pady=(24, 8))
    label(bar, "Session results", 16, WHITE, NAVY, bold=True).pack(side="left")
    status = label(bar, "Ready", 11, CYAN, NAVY)
    status.pack(side="right")
    output = scrolledtext.ScrolledText(body, state="disabled", bg=PANEL, fg=WHITE,
                                       font=("Menlo", 12), padx=12, pady=12, relief="flat",
                                       height=5, wrap="word", highlightthickness=0)
    output.pack(fill="both", expand=True)
    root.mainloop()
    pool.shutdown(wait=True)
