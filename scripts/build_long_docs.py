#!/usr/bin/env python3
"""Build the Stage 0 long-document evaluation corpus (books + code).

Downloads a small curated set of public-domain Project Gutenberg books and
assembles code/markdown documents from this repository into
``OUT_DIR/books/`` and ``OUT_DIR/code/`` plus a manifest JSON. The corpus is
git-ignored under ``data/`` and consumed by ``scripts/eval_long_context.py
--docs 'data/long_docs/books/*.txt' ...``.

Usage:
    python scripts/build_long_docs.py                    # default: data/long_docs
    python scripts/build_long_docs.py --books 1342 2701
    python scripts/build_long_docs.py --skip_books --skip_code --out_dir data/long_docs
    python scripts/build_long_docs.py --force            # re-download / rebuild

Book text is normalised to UTF-8 and stripped of the Gutenberg header/footer
boilerplate. Code documents concatenate repository source files (``.py``,
``.md``, ``.sh``) up to ``--code_chars`` characters each (~35k GPT-2 tokens at
the default 140k chars), with file header separators so documents are long
enough to exercise context beyond 4K tokens.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import urllib.request

BOOKS = [
    (1342, "Pride and Prejudice", "Jane Austen"),
    (2701, "Moby Dick", "Herman Melville"),
    (1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle"),
    (84, "Frankenstein", "Mary Shelley"),
    (98, "A Tale of Two Cities", "Charles Dickens"),
    (2600, "War and Peace", "Leo Tolstoy"),
    (1400, "Great Expectations", "Charles Dickens"),
    (11, "Alice's Adventures in Wonderland", "Lewis Carroll"),
]
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"

START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I)


def fetch_book(book_id: int, timeout: int = 60) -> str:
    url = GUTENBERG_URL.format(id=book_id)
    req = urllib.request.Request(url, headers={"User-Agent": "soda-long-docs/1.0 (research eval)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[: m.start()]
    return text.strip() + "\n"


def build_books(out_dir: str, ids, force: bool) -> list[dict]:
    bdir = os.path.join(out_dir, "books")
    os.makedirs(bdir, exist_ok=True)
    by_id = {b[0]: b for b in BOOKS}
    manifest = []
    for book_id in ids:
        if book_id not in by_id:
            raise SystemExit(f"unknown book id {book_id}; known: {sorted(by_id)}")
        _, title, author = by_id[book_id]
        safe = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
        path = os.path.join(bdir, f"pg{book_id}_{safe}.txt")
        if force or not (os.path.exists(path) and os.path.getsize(path) > 0):
            print(f"downloading gutenberg {book_id}: {title} ...", flush=True)
            try:
                text = fetch_book(book_id)
            except Exception as e:  # network may be unavailable
                print(f"  [skip] {title}: {type(e).__name__}: {e}", flush=True)
                continue
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        manifest.append({"kind": "book", "id": book_id, "title": title, "author": author,
                         "path": path, "chars": os.path.getsize(path)})
        print(f"  book {book_id} {title!r}: {os.path.getsize(path):,} chars -> {path}", flush=True)
    return manifest


def build_code(out_dir: str, repo: str, target_chars: int, force: bool) -> list[dict]:
    cdir = os.path.join(out_dir, "code")
    os.makedirs(cdir, exist_ok=True)
    if not force and glob.glob(os.path.join(cdir, "*.txt")):
        return [{"kind": "code", "path": p, "chars": os.path.getsize(p)}
                for p in sorted(glob.glob(os.path.join(cdir, "*.txt")))]
    exts = (".py", ".md", ".sh")
    skip_dirs = {".git", "results", "data", "__pycache__", ".venv", "venv", "node_modules", "article"}
    files = []
    for root, dirs, names in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for n in sorted(names):
            if n.endswith(exts):
                p = os.path.join(root, n)
                rel = os.path.relpath(p, repo)
                files.append((rel, p))
    chunks, cur, cur_chars = [], [], 0
    for rel, path in files:
        try:
            body = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        block = f"\n\n# ===== FILE: {rel} =====\n\n" + body
        if cur and cur_chars + len(block) > target_chars:
            chunks.append("".join(cur))
            cur, cur_chars = [], 0
        cur.append(block)
        cur_chars += len(block)
    if cur:
        chunks.append("".join(cur))
    manifest = []
    for i, text in enumerate(chunks):
        path = os.path.join(cdir, f"code_doc_{i:02d}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        manifest.append({"kind": "code", "path": path, "chars": len(text)})
        print(f"  code doc {i:02d}: {len(text):,} chars -> {path}", flush=True)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data/long_docs")
    ap.add_argument("--books", nargs="*", type=int, default=[b[0] for b in BOOKS],
                    help="Gutenberg book ids to fetch (default: curated set)")
    ap.add_argument("--skip_books", action="store_true")
    ap.add_argument("--skip_code", action="store_true")
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--code_chars", type=int, default=140000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    manifest = []
    if not a.skip_books:
        manifest += build_books(a.out_dir, a.books, a.force)
    if not a.skip_code:
        manifest += build_code(a.out_dir, a.repo, a.code_chars, a.force)
    mpath = os.path.join(a.out_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump({"books": BOOKS, "documents": manifest}, f, indent=2)
    total = sum(m["chars"] for m in manifest)
    print(f"wrote {len(manifest)} documents, {total:,} chars total -> {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
