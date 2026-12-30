"""Поиск по индексу.

Один запрос:           python scripts/search_index.py "Сколько стоит флюмбарра?"
Проверка и отчёт:      python scripts/search_index.py
"""
import json
import sys

from rag_common import INDEX_DIR, INFO_FILE, ROOT, LocalEmbeddings

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

TOP_K = 3
REPORT = ROOT / "Task3_vector_index.md"

# Запрос и документ, который должен найтись первым или попасть в TOP_K.
TESTS = [
    ("Сколько стоит флюмбарра?", "flyumbarra.md"),
    ("Каким прибором отличить торвака от зилтанина?", "sortometr.md"),
    ("За что арестовали Хорма и Зу?", "arest_horma_i_zu.md"),
]


def load_index():
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    # Формат pickle безопасен только для своих файлов: индекс создан build_index.py.
    store = FAISS.load_local(
        str(INDEX_DIR),
        LocalEmbeddings(info["model"]),
        allow_dangerous_deserialization=True,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    return store, info


def show(query, results):
    print(f"\nЗапрос: {query}")
    for place, (chunk, score) in enumerate(results, 1):
        m = chunk.metadata
        print(f"\n{place}. {m['title']} (близость {score:.3f})")
        print(f"   {m['chunk_id']}, строки {m['start_line']}-{m['end_line']}")
        print("   " + " ".join(chunk.page_content.split())[:250] + "...")


def write_report(info, answers):
    model = info["model"]
    lines = [
        "# Задание 3. Векторный индекс базы знаний",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Модель эмбеддингов | [{model}](https://huggingface.co/{model}), локально |",
        f"| Размер эмбеддинга | {info['dimension']} |",
        "| Векторное хранилище | FAISS, точный поиск `IndexFlatIP` |",
        f"| База знаний | `knowledge_base/`, документов: {info['documents']}, мир фильма «Кин-дза-дза!» с заменёнными терминами |",
        f"| Чанков базы знаний | {info['chunks']} |",
        f"| Тестовых чанков | {info['test_chunks']} (вредоносный файл для проверки защиты, задание 5) |",
        f"| Настройки нарезки | цель {info['chunk_words']} слов, минимум {info['min_words']}, перекрытие {info['chunk_overlap']} |",
        f"| Слов в чанке | от {info['words_min']} до {info['words_max']}, в среднем {info['words_avg']} |",
        f"| Время генерации эмбеддингов | {info['embedding_seconds']} с на процессоре |",
        "",
        "## Как устроена индексация",
        "",
        "1. `RecursiveCharacterTextSplitter` делит документы сначала по разделам, затем по абзацам и предложениям.",
        "2. Длина считается в словах, а не в символах. Остаток короче минимума присоединяется к предыдущему чанку, поэтому чанки не выходят за пределы 100–300 слов.",
        "3. Если в базе есть слишком короткий документ, индексация останавливается и называет его.",
        "4. Модель превращает чанк в нормализованный вектор, близость считается как косинусная.",
        "5. У каждого чанка сохраняются путь к файлу, заголовок, id, позиция в символах и номера строк. По ним бот сможет указать источник.",
        "",
        "Файлы индекса: `index/index.faiss` (векторы), `index/index.pkl` (тексты и метаданные), `index/index_info.json` (параметры).",
        "",
        "## Запуск",
        "",
        "```",
        "docker compose run --rm bot python scripts/build_index.py",
        'docker compose run --rm bot python scripts/search_index.py "Сколько стоит флюмбарра?"',
        "```",
        "",
        "## Примеры запросов",
    ]
    for query, expected, results in answers:
        lines += ["", f"### {query}", "", "| Место | Документ | Источник | Близость |", "|---|---|---|---|"]
        for place, (chunk, score) in enumerate(results, 1):
            m = chunk.metadata
            lines.append(f"| {place} | {m['title']} | `{m['source']}`, строки {m['start_line']}–{m['end_line']} | {score:.3f} |")
        quote = "\n".join("> " + line if line else ">" for line in results[0][0].page_content.splitlines())
        lines += ["", "Найденный чанк на первом месте:", "", quote]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if not INFO_FILE.exists():
        sys.exit("Индекс не найден. Сначала запустите scripts/build_index.py")
    store, info = load_index()

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        show(query, store.similarity_search_with_score(query, k=TOP_K))
        return

    answers, failed = [], 0
    for query, expected in TESTS:
        results = store.similarity_search_with_score(query, k=TOP_K)
        show(query, results)
        found = any(c.metadata["source"].endswith("/" + expected) for c, _ in results)
        failed += not found
        print(f"\n   Проверка: {expected} {'найден' if found else 'НЕ найден'} среди первых {TOP_K}")
        answers.append((query, expected, results))
    write_report(info, answers)
    print(f"\nУспешных проверок: {len(TESTS) - failed} из {len(TESTS)}. Отчёт: {REPORT.name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
