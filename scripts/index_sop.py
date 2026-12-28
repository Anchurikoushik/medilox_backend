"""
Index the SOP manual for search (the "R" in RAG).

    ollama pull all-minilm
    python scripts/index_sop.py --pdf "C:/path/to/sop_manual.pdf"

Steps:
  1. Read the PDF page by page (pypdf: pure Python, works on locked-down laptops)
  2. Split each page into chunks of a few paragraphs, and remember the section each chunk is in
  3. Turn each chunk into an embedding (a list of numbers that captures its meaning) with a local Ollama model
  4. Store chunks, page numbers and embeddings in Postgres (table sop_chunks)

Run it again whenever the manual changes.
"""

import argparse
import os
import re
import sys
from pathlib import Path

import httpx
import psycopg
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/medilogix")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm")

CHUNK_CHARS = 700     # small enough for all-minilm (about 256 tokens), big enough to hold a whole rule
FOOTER = re.compile(r"^MediLogix Customer Support SOP, version.*$|^Page \d+$")
HEADING = re.compile(r"^(\d{1,2}\.\d?\s+[A-Z]|Appendix [A-D]:|[A-D]\.\d\s|Bulletin \d{4}-\d{2})")


def read_pages(pdf: Path) -> list[tuple[int, list[str]]]:
    pages = []
    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        lines = [l.strip() for l in (page.extract_text() or "").splitlines()]
        lines = [l for l in lines if l and not FOOTER.match(l)]
        pages.append((number, lines))
    return pages


def chunk(pages) -> list[dict]:
    """Group lines into chunks that don't cross a section heading. Each chunk remembers its section."""
    chunks, section = [], "Front matter"
    for page_no, lines in pages:
        buf = []

        def flush():
            if buf:
                text = " ".join(buf).strip()
                if len(text) > 40:
                    chunks.append({"page": page_no, "section": section, "content": text})
                buf.clear()

        for line in lines:
            if HEADING.match(line):
                flush()
                section = line
                continue
            if sum(len(l) for l in buf) + len(line) > CHUNK_CHARS:
                flush()
            buf.append(line)
        flush()
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": texts}, timeout=300)
    except httpx.ConnectError:
        sys.exit(f"Can't reach Ollama at {OLLAMA_URL}. Is the Ollama app running?")
    if r.status_code == 404:
        sys.exit(f"Embedding model '{EMBED_MODEL}' not found. Run: ollama pull {EMBED_MODEL}")
    r.raise_for_status()
    return r.json()["embeddings"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    args = ap.parse_args()
    pdf = Path(args.pdf)
    if not pdf.exists():
        sys.exit(f"Can't find {pdf}")

    chunks = chunk(read_pages(pdf))
    print(f"{len(chunks)} chunks from {pdf.name}. Embedding with {EMBED_MODEL} ...")
    # The section title goes into the embedded text too: "refund window" matches better when the
    # chunk knows it's in "5. Refunds" (a contextual chunk header).
    vectors = []
    for i in range(0, len(chunks), 16):
        batch = chunks[i:i + 16]
        vectors += embed([f"{c['section']}\n{c['content']}" for c in batch])

    with psycopg.connect(DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS sop_chunks")
        cur.execute("CREATE TABLE sop_chunks (id serial PRIMARY KEY, page int NOT NULL, section text, "
                    "content text NOT NULL, embedding real[] NOT NULL, embed_model text NOT NULL)")
        with cur.copy("COPY sop_chunks (page, section, content, embedding, embed_model) FROM STDIN") as copy:
            for c, v in zip(chunks, vectors):
                copy.write_row([c["page"], c["section"], c["content"], v, EMBED_MODEL])
        conn.commit()
    print(f"Done: {len(chunks)} chunks stored, {len(vectors[0])} numbers per embedding.")


if __name__ == "__main__":
    main()
