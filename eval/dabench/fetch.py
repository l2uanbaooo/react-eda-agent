"""Download the public InfiAgent-DABench validation set (da-dev) at a pinned commit.

Source: https://github.com/InfiAgent/InfiAgent (Apache-2.0), folder examples/DA-Agent/data.
Only the questions, the labels and the 52 CSV tables that the questions use are fetched
into datasets/external/dabench/ (git-ignored). Every file is checked against
eval/dabench/files.sha256, so a later download cannot silently change the benchmark.

    .venv\\Scripts\\python.exe eval\\dabench\\fetch.py            # download + verify
    .venv\\Scripts\\python.exe eval\\dabench\\fetch.py --verify   # verify only, no network
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c"          # InfiAgent main, 2025-05-29
BASE = f"https://raw.githubusercontent.com/InfiAgent/InfiAgent/{COMMIT}/examples/DA-Agent/data"
DEST = ROOT / "datasets" / "external" / "dabench"
CHECKSUMS = Path(__file__).resolve().parent / "files.sha256"
QUESTIONS, LABELS, TABLES = "da-dev-questions.jsonl", "da-dev-labels.jsonl", "da-dev-tables"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def wanted_files(dest: Path = DEST) -> list[str]:
    """Relative paths: the two jsonl files + every table named by a question."""
    tables = sorted({q["file_name"] for q in read_jsonl(dest / QUESTIONS)})
    return [QUESTIONS, LABELS] + [f"{TABLES}/{t}" for t in tables]


def load_checksums(path: Path | None = None) -> dict[str, str]:
    path = path or CHECKSUMS
    if not path.exists():
        return {}
    pairs = (line.split(None, 1) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {name.strip(): digest for digest, name in pairs}


def verify(dest: Path = DEST, checksums: dict[str, str] | None = None) -> list[str]:
    """Problems found (empty list = every expected file is present and unchanged)."""
    checksums = load_checksums() if checksums is None else checksums
    if not checksums:
        return [f"no checksum list at {CHECKSUMS}"]
    problems = []
    for name, digest in sorted(checksums.items()):
        p = dest / name
        if not p.is_file():
            problems.append(f"missing: {name}")
        elif sha256(p) != digest:
            problems.append(f"changed: {name}")
    return problems


def _get(rel: str, dest: Path) -> None:
    url = f"{BASE}/{urllib.parse.quote(rel)}"            # some table names contain spaces
    if not url.startswith("https://raw.githubusercontent.com/InfiAgent/InfiAgent/"):
        raise ValueError(url)
    target = dest / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:          # noqa: S310 (fixed https host)
        data = r.read()
    target.write_bytes(data)


def fetch(dest: Path = DEST, write_checksums: bool = False) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    for rel in (QUESTIONS, LABELS):
        _get(rel, dest)
    files = wanted_files(dest)
    for i, rel in enumerate(files[2:], start=1):
        _get(rel, dest)
        print(f"  [{i}/{len(files) - 2}] {rel}")
    if write_checksums:
        lines = [f"{sha256(dest / rel)}  {rel}" for rel in files]
        CHECKSUMS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {CHECKSUMS} ({len(lines)} files)")
    problems = verify(dest)
    for p in problems:
        print("PROBLEM:", p)
    total = sum((dest / rel).stat().st_size for rel in files)
    print(f"{len(files)} files, {total / 1e6:.2f} MB in {dest}; " + ("OK" if not problems else "NOT OK"))
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verify", action="store_true", help="check the local copy only (no download)")
    ap.add_argument("--write-checksums", action="store_true",
                    help="record the checksums of this download (done once, when the benchmark was pinned)")
    args = ap.parse_args(argv)
    if args.verify:
        problems = verify()
        print("\n".join(problems) or "OK")
        return 0 if not problems else 1
    return fetch(write_checksums=args.write_checksums)


if __name__ == "__main__":
    sys.exit(main())
