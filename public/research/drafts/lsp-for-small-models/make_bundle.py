"""Build a deterministic ZIP bundle of the report sources, data, scripts, and figures."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent
PREFIX = HERE.name
OUT = HERE / f"{PREFIX}.zip"

ROOT_FILES = [
    "DATA.md",
    "check_data.py",
    "index.md",
    "make_bundle.py",
    "make_figures.py",
    "refs.bib",
    "report.toml",
    "requirements.txt",
]

SECRET_PATTERNS = [
    re.compile(rb"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(rb"\bOPENAI_API_KEY\s*=\s*\S+"),
    re.compile(rb"\bBearer\s+[A-Za-z0-9._-]{20,}\b"),
    re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def collect_files() -> list[Path]:
    files = [HERE / name for name in ROOT_FILES]
    files += sorted(p for p in (HERE / "data").iterdir() if p.is_file() and p.suffix in {".csv", ".json"})
    files += sorted(p for p in (HERE / "figures").glob("fig*.*") if p.suffix in {".svg", ".pdf"})
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing bundle inputs: {missing}")
    return files


def scan_for_secrets(rel: str, data: bytes) -> None:
    if rel == "make_bundle.py":
        return
    for pat in SECRET_PATTERNS:
        if pat.search(data):
            raise ValueError(f"Refusing to bundle {rel}: matched credential pattern {pat.pattern!r}")


def main() -> None:
    files = collect_files()
    sums: list[str] = []

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            rel = path.relative_to(HERE).as_posix()
            data = path.read_bytes()
            scan_for_secrets(rel, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
            info = zipfile.ZipInfo(f"{PREFIX}/{rel}", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)

        manifest = ("\n".join(sums) + "\n").encode("utf-8")
        info = zipfile.ZipInfo(f"{PREFIX}/SHA256SUMS", date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = 0o644 << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, manifest)

    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"Wrote {OUT.name} ({OUT.stat().st_size:,} bytes, {len(files) + 1} entries, sha256={digest[:12]}...)")


if __name__ == "__main__":
    main()
