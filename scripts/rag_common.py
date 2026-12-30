"""Общие настройки и модель эмбеддингов для индексации и поиска."""
import os
import warnings
from pathlib import Path

from langchain_core.embeddings import Embeddings

# Пакет langchain-community работает, но предупреждает о будущей замене.
warnings.filterwarnings("ignore", message=".*langchain-community.*", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE = ROOT / "knowledge_base"
INDEX_DIR = ROOT / "index"
INFO_FILE = INDEX_DIR / "index_info.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")


class LocalEmbeddings(Embeddings):
    """Локальная модель Sentence-Transformers с интерфейсом LangChain."""

    def __init__(self, model_name=EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        # Модели E5 обучены с префиксами, для BGE-M3 они не нужны.
        e5 = "e5" in model_name.lower()
        self.query_prefix = "query: " if e5 else ""
        self.passage_prefix = "passage: " if e5 else ""

    def _encode(self, texts):
        # Векторы нормализованы, поэтому скалярное произведение равно косинусной близости.
        return self.model.encode(texts, batch_size=8, normalize_embeddings=True).tolist()

    def embed_documents(self, texts):
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text):
        return self._encode([self.query_prefix + text])[0]
