import os
import re
import uuid
from pathlib import Path

import yaml
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SOPS_DIR = ROOT_DIR / "data" / "sops"
DEFAULT_QDRANT_PATH = ROOT_DIR / "qdrant_sop_db"
COLLECTION_NAME = "saas_billing_sops"

DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"


def get_qdrant_client() -> QdrantClient:
    path = Path(os.getenv("SOP_QDRANT_PATH", str(DEFAULT_QDRANT_PATH)))
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def parse_sop_markdown(file_path: Path) -> tuple[dict, list[dict]]:
    """Split YAML frontmatter from body and chunk by H2 (##) sections."""
    raw = file_path.read_text(encoding="utf-8").strip()
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Missing YAML frontmatter in {file_path.name}")

    metadata = yaml.safe_load(match.group(1))
    body = match.group(2).strip()

    # Split on level-2 headings while keeping each heading attached to its section
    raw_sections = re.split(r"(?m)^(?=##\s+)", body)
    chunks: list[dict] = []

    for idx, section in enumerate(raw_sections):
        text = section.strip()
        if not text:
            continue

        first_line = text.splitlines()[0].lstrip("#").strip()
        # Skip standalone H1 header blocks that have no body content
        if text.startswith("# ") and len(text.splitlines()) <= 2:
            continue

        section_path = f"{metadata['title']} > {first_line}"
        chunks.append(
            {
                "section_idx": idx,
                "section_path": section_path,
                "raw_text": text,
                "embed_text": f"[{metadata['doc_id']} v{metadata['version']} | {section_path}]\n{text}",
            }
        )
    return metadata, chunks


def ensure_collection(client: QdrantClient, vector_size: int = 384) -> None:
    if client.collection_exists(COLLECTION_NAME):
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )


def index_sops(
    sops_dir: Path | None = None,
    client: QdrantClient | None = None,
) -> int:
    sops_path = sops_dir or DEFAULT_SOPS_DIR
    owns_client = client is None
    qdrant = client or get_qdrant_client()

    dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

    try:
        ensure_collection(qdrant)
        points: list[models.PointStruct] = []

        for md_file in sorted(sops_path.glob("*.md")):
            meta, chunks = parse_sop_markdown(md_file)
            if not chunks:
                continue

            embed_texts = [c["embed_text"] for c in chunks]
            dense_vecs = list(dense_model.embed(embed_texts))
            sparse_vecs = list(sparse_model.embed(embed_texts))

            for chunk, d_vec, s_vec in zip(chunks, dense_vecs, sparse_vecs):
                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        f"{meta['doc_id']}:{meta['version']}:{chunk['section_idx']}",
                    )
                )
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector={
                            "dense": d_vec.tolist(),
                            "sparse": models.SparseVector(
                                indices=s_vec.indices.tolist(),
                                values=s_vec.values.tolist(),
                            ),
                        },
                        payload={
                            "doc_id": str(meta["doc_id"]),
                            "title": str(meta["title"]),
                            "version": str(meta["version"]),
                            "is_active": bool(meta["is_active"]),
                            "effective_date": str(meta.get("effective_date", "")),
                            "category": str(meta.get("category", "")),
                            "owner": str(meta.get("owner", "")),
                            "source_file": md_file.name,
                            "section_path": chunk["section_path"],
                            "raw_text": chunk["raw_text"],
                        },
                    )
                )

        if points:
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        return len(points)
    finally:
        if owns_client:
            qdrant.close()


if __name__ == "__main__":
    total = index_sops()
    print(f"Indexed {total} SOP chunks into Qdrant collection '{COLLECTION_NAME}'.")