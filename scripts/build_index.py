"""Создание векторного индекса FAISS из файлов .md и .txt в папке knowledge_base/.

Запуск: python scripts/build_index.py
"""
import json
import sys
import time

import faiss

from rag_common import EMBEDDING_MODEL, INDEX_DIR, INFO_FILE, KNOWLEDGE_BASE, ROOT, LocalEmbeddings

from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000  # символов, примерно 150 слов
CHUNK_OVERLAP = 150


def load_documents():
    documents = []
    for path in sorted(p for p in KNOWLEDGE_BASE.iterdir() if p.suffix in {".md", ".txt"}):
        text = path.read_text(encoding="utf-8")
        # У .md заголовок в первой строке, для .txt берём имя файла.
        title = text.splitlines()[0].lstrip("# ").strip() if path.suffix == ".md" else path.stem
        documents.append(Document(text, metadata={"source": path.relative_to(ROOT).as_posix(), "title": title}))
    return documents


def split_documents(documents):
    # Сначала режем по разделам, затем по абзацам, строкам и предложениям.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = []
    for document in documents:
        for number, chunk in enumerate(splitter.split_documents([document])):
            start = chunk.metadata["start_index"]
            first_line = document.page_content.count("\n", 0, start) + 1
            chunk.metadata.update(
                chunk_id=f"{document.metadata['source']}#{number}",
                start_line=first_line,
                end_line=first_line + chunk.page_content.count("\n"),
            )
            chunks.append(chunk)
    return chunks


def text_for_embedding(chunk):
    # Второй и следующие чанки не содержат заголовка документа, поэтому добавляем его.
    title = chunk.metadata["title"]
    text = chunk.page_content
    return text if text.startswith(f"# {title}") else f"{title}\n\n{text}"


def main():
    documents = load_documents()
    if not documents:
        sys.exit(f"В папке {KNOWLEDGE_BASE} нет файлов .md и .txt")
    chunks = split_documents(documents)
    words = [len(c.page_content.split()) for c in chunks]
    print(f"Документов: {len(documents)}, чанков: {len(chunks)}")

    print(f"Загрузка модели {EMBEDDING_MODEL}. В первый раз она скачивается из интернета.")
    embeddings = LocalEmbeddings()

    started = time.perf_counter()
    vectors = embeddings.embed_documents([text_for_embedding(c) for c in chunks])
    embedding_seconds = time.perf_counter() - started

    dimension = len(vectors[0])
    store = FAISS(
        embedding_function=embeddings,
        index=faiss.IndexFlatIP(dimension),  # точный поиск
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    store.add_embeddings(
        text_embeddings=list(zip([c.page_content for c in chunks], vectors)),
        metadatas=[c.metadata for c in chunks],
        ids=[c.metadata["chunk_id"] for c in chunks],
    )
    store.save_local(str(INDEX_DIR))

    info = {
        "model": EMBEDDING_MODEL,
        "dimension": dimension,
        "documents": len(documents),
        "chunks": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "words_min": min(words),
        "words_avg": round(sum(words) / len(words)),
        "words_max": max(words),
        "embedding_seconds": round(embedding_seconds, 1),
    }
    INFO_FILE.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Эмбеддинги: {dimension} чисел в векторе, создание заняло {embedding_seconds:.1f} с")
    print("Индекс сохранён в папку index/")


if __name__ == "__main__":
    main()
