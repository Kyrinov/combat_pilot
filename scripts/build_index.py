#!/usr/bin/env python3
"""Build FAISS index from historical combat data.

This script does the following:
1. Parse all SITRA data files using sitra_parser.parse_sitra()
2. Parse TIRSA data using tirsa_parser.parse_tirsa()
3. Convert parsed records to text chunks via text_builder.build_text_chunks()
4. Embed all text chunks using EmbeddingService.embed()
5. Build a FAISS index and save it to data/vectors/

Run this script once (or whenever data changes). The server loads the pre-built index at startup.

Example:
    python scripts/build_index.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from src.backend.config import VECTORS_DIR
from src.data.parsers.tirsa_parser import parse_tirsa
from src.data.parsers.sitra_parser import parse_sitra
from src.data.processors.text_builder import build_text_chunks
from src.rag.embedder import EmbeddingService
from src.rag.index import FAISSIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

SITRA_LAYOUT = PROJECT_ROOT / "SITRA.TR.LAY.txt"


def build_index() -> None:
    """Build FAISS index from all historical combat data.

    Parses SITRA and TIRSA datasets, converts to text chunks, and stores
    embeddings in a FAISS index for semantic similarity search.
    """
    logger.info("Starting index build process")

    # Initialize embedding model (auto-detects GPU)
    embedder = EmbeddingService()
    index = FAISSIndex(dimension=embedder.dimension)

    logger.info(f"Embedding dimension: {embedder.dimension}")

    all_text_chunks = []

    # --- TIRSA (pipe-delimited) ---
    tirsa_file = PROJECT_ROOT / "RG330.TIRSA.Y6773.txt"
    if tirsa_file.exists():
        logger.info(f"Parsing TIRSA: {tirsa_file}")
        df_tirsa = parse_tirsa(str(tirsa_file))
        if not df_tirsa.empty:
            logger.info(f"Building {len(df_tirsa)} TIRSA text chunks")
            chunks = build_text_chunks(df_tirsa, source_type="TIRSA")
            all_text_chunks.extend(chunks)
            logger.info(f"TIRSA: {len(chunks)} chunks created")
    else:
        logger.warning(f"TIRSA file not found: {tirsa_file}")

    # --- SITRA (fixed-width, uses layout file) ---
    sitra_files = [
        PROJECT_ROOT / "SITRA.TR.6668.txt",
        PROJECT_ROOT / "SITRA.TR.69.txt",
        PROJECT_ROOT / "SITRA.TR.7173.txt",
    ]

    if not SITRA_LAYOUT.exists():
        logger.warning(f"SITRA layout file not found: {SITRA_LAYOUT} — skipping all SITRA files")
    else:
        for sitra_file in sitra_files:
            if not sitra_file.exists():
                logger.warning(f"SITRA file not found: {sitra_file}")
                continue

            logger.info(f"Parsing SITRA: {sitra_file}")
            records = parse_sitra(str(sitra_file), str(SITRA_LAYOUT))
            logger.info(f"  {len(records)} records parsed")

            if records:
                chunks = build_text_chunks(records, source_type="SITRA")
                all_text_chunks.extend(chunks)
                logger.info(f"  {len(chunks)} SITRA chunks created from {sitra_file.name}")

    logger.info(f"Total text chunks to embed: {len(all_text_chunks)}")

    if not all_text_chunks:
        logger.error("No text chunks to embed. Aborting index build.")
        return

    # Extract texts and build metadata that includes the text (for retriever display)
    texts = [chunk["text"] for chunk in all_text_chunks]
    metadata = []
    for chunk in all_text_chunks:
        meta = dict(chunk["metadata"])
        meta["text"] = chunk["text"]  # store text so retriever can return it
        metadata.append(meta)

    logger.info(f"Embedding {len(texts)} text chunks (this may take a few minutes)...")

    embeddings = embedder.embed(texts, batch_size=256)

    logger.info("Adding embeddings to FAISS index...")
    index.add(embeddings, metadata)
    logger.info(f"Index built: {index.size} total vectors")

    # Save
    logger.info(f"Saving index to {VECTORS_DIR}")
    index.save(str(VECTORS_DIR))
    logger.info("Index build complete!")


if __name__ == "__main__":
    build_index()
