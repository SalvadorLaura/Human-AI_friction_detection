from __future__ import annotations
import re
import json
import subprocess
from pathlib import Path
from typing import List, Tuple

ROOT = Path(".").resolve()
OUT = ROOT / "results" / "MAIN_AUDIT_FACTS.md"

IGNORE_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "Archived_Discarded", ".aider.tags.cache.v4"}

def sh(cmd: str) -> str:
    p = subprocess.run(["bash","-lc",cmd], cwd=str(ROOT), text=True, capture_output=True)
    out = (p.stdout or "") + (("\n"+p.stderr) if p.stderr else "")
    return out.strip()

def rel(p: Path) -> str:
    try: return str(p.relative_to(ROOT))
    except Exception: return str(p)

def list_files() -> List[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if any(part in IGNORE_DIRS for part in p.parts):
            continue
        if p.is_file():
            out.append(p)
    return out

def read_text(p: Path, max_chars=200_000) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")[:max_chars]
    except Exception:
        return ""

def fmt_size(n: int) -> str:
    units = ["B","KB","MB","GB"]
    x = float(n)
    for u in units:
        if x < 1024 or u == "GB":
            return f"{x:.0f}{u}" if u=="B" else f"{x/1024:.1f}{u}"
        x /= 1024
    return f"{x:.1f}TB"

def detect_entrypoint(text: str) -> bool:
    return bool(re.search(r'if\s+__name__\s*==\s*["\']__main__["\']', text))

def extract_imports(text: str) -> List[str]:
    imports = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("import "):
            imports.append(line)
        elif line.startswith("from "):
            imports.append(line)
    return imports[:80]

def extract_defs(text: str) -> List[str]:
    defs = re.findall(r"^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", text, flags=re.M)
    classes = re.findall(r"^class\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*[\(:]", text, flags=re.M)
    return (["def " + d for d in defs[:40]] + ["class " + c for c in classes[:40]])[:80]

def grep_signals(text: str) -> List[str]:
    signals = []
    patterns = {
        "ARGPARSE": r"\bargparse\b",
        "CLICK": r"\bclick\b",
        "TYPER": r"\btyper\b",
        "TRANSFORMERS/HF": r"from_pretrained|huggingface|HF_TOKEN|AutoTokenizer|AutoModel",
        "TORCH": r"\btorch\b",
        "SKLEARN": r"\bsklearn\b",
        "PANDAS": r"\bpandas\b|\bDataFrame\b",
        "JSONL": r"\.jsonl|\bjsonl\b",
        "COLAB_PATH": r"/content/|drive/MyDrive|google\.colab",
        "CODESPACE_PATH": r"/workspaces/",
        "MOCK_WORDS": r"\bmock\b|\bplaceholder\b|\bfake\b",
    }
    for name, rx in patterns.items():
        if re.search(rx, text, flags=re.I):
            signals.append(name)
    return signals

def main():
    files = list_files()
    py_files = [p for p in files if p.suffix.lower()==".py"]

    branch = sh("git branch --show-current || true")
    head = sh("git rev-parse --short HEAD || true")
    remotes = sh("git remote -v || true")
    status = sh("git status --porcelain || true")

    # compile check
    py_compile = ""
    if py_files:
        quoted = " ".join([json.dumps(str(p)) for p in py_files])
        py_compile = sh(f"python -m py_compile {quoted} || true")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        f.write(f"# MAIN Audit Facts\n\n")
        f.write(f"Branch: `{branch}`  \nHEAD: `{head}`\n\n")
        f.write("## Remotes\n\n```text\n" + (remotes or "(none)") + "\n```\n\n")
        f.write("## Working tree status\n\n```text\n" + (status or "(clean)") + "\n```\n\n")

        f.write("## Python static compile\n\n```text\n" + (py_compile.strip() or "OK (no output)") + "\n```\n\n")

        # Entry points list
        f.write("## Entrypoints detected (python files with __main__)\n\n")
        eps = []
        for p in sorted(py_files, key=lambda x: str(x)):
            txt = read_text(p)
            if detect_entrypoint(txt):
                eps.append(rel(p))
        if eps:
            for ep in eps: f.write(f"- `{ep}`\n")
        else:
            f.write("(none)\n")
        f.write("\n")

        # File table: factual signals
        f.write("## File inventory (facts only)\n\n")
        f.write("| file | kind | size | has __main__ | signals |\n")
        f.write("|---|---:|---:|---:|---|\n")

        for p in sorted(files, key=lambda x: str(x)):
            ext = p.suffix.lower().lstrip(".") or "file"
            size = fmt_size(p.stat().st_size)
            if p.suffix.lower()==".py":
                txt = read_text(p)
                hm = "yes" if detect_entrypoint(txt) else ""
                sig = ", ".join(grep_signals(txt))
            else:
                hm = ""
                sig = ""
            f.write(f"| `{rel(p)}` | {ext} | {size} | {hm} | {sig} |\n")

        # Per-entrypoint details
        f.write("\n## Entrypoint details (imports + defs/classes)\n\n")
        for ep in eps:
            p = ROOT / ep
            txt = read_text(p)
            f.write(f"### `{ep}`\n\n")
            f.write("**Top imports (first 80):**\n\n```text\n" + "\n".join(extract_imports(txt)) + "\n```\n\n")
            f.write("**Top defs/classes (first 80):**\n\n```text\n" + "\n".join(extract_defs(txt)) + "\n```\n\n")

    print(f"Wrote: {rel(OUT)}")

if __name__ == "__main__":
    main()
