"""Создание векторного индекса FAISS из файлов .md и .txt в папке knowledge_base/.

Запуск: python scripts/build_index.py
"""
import json
import re
import sys
import time

import faiss

from rag_common import EMBEDDING_MODEL, INDEX_DIR, INFO_FILE, KNOWLEDGE_BASE, ROOT, LocalEmbeddings

from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Все размеры в словах. Задание требует связные чанки по 100-300 слов.
CHUNK_WORDS = 200
CHUNK_OVERLAP = 30
MIN_WORDS = 100


def count_words(text):
    """Считает слова без знаков разметки."""
    return len(re.findall(r"\w[\w-]*", text))


def load_documents():
    documents = []
    for path in sorted(p for p in KNOWLEDGE_BASE.iterdir() if p.suffix in {".md", ".txt"}):
        text = path.read_text(encoding="utf-8")
        # У .md заголовок в первой строке, для .txt берём имя файла.
        title = text.splitlines()[0].lstrip("# ").strip() if path.suffix == ".md" else path.stem
        documents.append(Document(text, metadata={"source": path.relative_to(ROOT).as_posix(), "title": title}))
    return documents


def find_spans(text, splitter):
    """Возвращает границы чанков. Короткий остаток присоединяется к предыдущему чанку."""
    spans, position = [], 0
    for piece in splitter.split_text(text):
        start = text.index(piece, position)
        spans.append((start, start + len(piece)))
        position = start + 1
    if len(spans) > 1 and count_words(text[slice(*spans[-1])]) < MIN_WORDS:
        _, end = spans.pop()
        spans[-1] = (spans[-1][0], end)
    return spans


def split_documents(documents):
    # Сначала режем по разделам, затем по абзацам, строкам и предложениям.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_WORDS,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=count_words,
        separators=["\n## ", "\n\n", "\n", ". ", " "],
    )
    chunks = []
    for document in documents:
        text, source = document.page_content, document.metadata["source"]
        for number, (start, end) in enumerate(find_spans(text, splitter)):
            first_line = text.count("\n", 0, start) + 1
            metadata = {
                **document.metadata,
                "chunk_id": f"{source}#{number}",
                "start_index": start,
                "start_line": first_line,
                "end_line": first_line + text.count("\n", start, end),
                "words": count_words(text[start:end]),
            }
            chunks.append(Document(text[start:end], metadata=metadata))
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
    # Файлы .txt это тесты безопасности, в статистику базы знаний они не входят.
    thematic = [c for c in chunks if c.metadata["source"].endswith(".md")]
    words = [c.metadata["words"] for c in thematic]
    print(f"Документов: {len(documents)}, чанков: {len(chunks)}")
    print(f"Слов в чанке базы знаний: от {min(words)} до {max(words)}, в среднем {sum(words) / len(words):.0f}")
    short = [f"{c.metadata['chunk_id']} ({c.metadata['words']})" for c in thematic if c.metadata["words"] < MIN_WORDS]
    if short:
        sys.exit(f"Чанки короче {MIN_WORDS} слов, дополните документы: " + ", ".join(short))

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
        "documents": sum(d.metadata["source"].endswith(".md") for d in documents),
        "chunks": len(thematic),
        "test_chunks": len(chunks) - len(thematic),
        "chunk_words": CHUNK_WORDS,
        "min_words": MIN_WORDS,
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
