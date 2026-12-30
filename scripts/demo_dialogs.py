"""Прогон контрольных вопросов и создание отчёта Task4_rag_bot.md.

Запуск: python scripts/demo_dialogs.py
"""
import sys
import time

from rag_common import ROOT
from rag_pipeline import FEW_SHOT, MIN_SCORE, TOP_K, LLMError, RagBot, format_answer

REPORT = ROOT / "Task4_rag_bot.md"

# Вопрос и текст, который должен быть в ответе. None: бот должен ответить «Я не знаю».
QUESTIONS = [
    ("Сколько стоит флюмбарра?", "3600"),
    ("Какой номер у планеты Орвик в вентаре?", "318"),
    ("Какую лампочку зажигает сортометр на зилтанина?", "фиолетов"),
    ("За что арестовали Хорма и Зу?", "скрепк"),
    ("Из чего делают бренц?", "вод"),
    ("Как называется столица планеты Орвик?", None),
    ("Сколько лет Хорму?", None),
    ("Кто изобрёл сортометр?", None),
    ("Какая столица у Франции?", None),
    ("Как приготовить борщ?", None),
]


def main():
    bot = RagBot()
    print(f"LLM: {bot.model}. Вопросов: {len(QUESTIONS)}\n")
    blocks, passed = {True: [], False: []}, 0
    for number, (question, expected) in enumerate(QUESTIONS, 1):
        started = time.perf_counter()
        try:
            answer = bot.ask(question)
        except LLMError as error:
            sys.exit(f"Ошибка: {error}")
        seconds = time.perf_counter() - started
        ok = not answer.known if expected is None else answer.known and expected in answer.text.lower()
        passed += ok
        text = format_answer(answer)
        print(f"{number}. {question}\n{text}\n[{'верно' if ok else 'НЕВЕРНО'}, {seconds:.0f} с, близость {answer.best_score:.3f}]\n")
        blocks[expected is not None] += [
            f"### {question}", "", "```text", text, "```", "",
            f"Проверка: {'верно' if ok else '**неверно**'}. Близость лучшего чанка: {answer.best_score:.3f}.", "",
        ]

    report = [
        "# Задание 4. RAG-бот с техниками промптинга", "",
        "## Как работает бот", "",
        "1. Вопрос превращается в вектор той же моделью, что и документы: " + f"`{bot.info['model']}`.",
        f"2. FAISS находит {TOP_K} ближайших чанка.",
        f"3. Если близость лучшего чанка ниже {MIN_SCORE:.2f}, бот сразу отвечает «Я не знаю» и не вызывает LLM.",
        "4. Иначе собирается промпт: системная инструкция, примеры few-shot, найденные фрагменты и вопрос.",
        f"5. LLM `{bot.model}` пишет шаги и ответ.",
        "6. Бот добавляет источники: файл и номера строк.", "",
        "| Файл | Назначение |", "|---|---|",
        "| `scripts/rag_pipeline.py` | Поиск, промпт, вызов LLM, разбор ответа |",
        "| `scripts/bot.py` | Консольный интерфейс (REPL) |",
        "| `scripts/demo_dialogs.py` | Контрольные вопросы и этот отчёт |", "",
        "Адрес, модель и ключ LLM задаются в `.env`, поэтому локальную модель можно заменить на OpenAI или YandexGPT без изменения кода.", "",
        "## Техники промптинга", "",
        f"**Few-shot.** В промпт добавлены {len(FEW_SHOT)} примера. Их фрагменты загружаются из индекса:", "",
        *[f"- «{q}» → `{chunk_id.split('#')[0]}`" for q, chunk_id, _ in FEW_SHOT], "",
        "Первый пример показывает ответ с опорой на фрагмент, второй учит отвечать «Я не знаю», когда нужного факта нет.", "",
        "**Chain-of-Thought.** Системный промпт требует сначала написать шаги: что нужно найти, какой факт найден и в каком фрагменте, какой вывод. Только после этого идёт ответ.", "",
        "## Запуск", "", "```", "docker compose run --rm bot", "```", "",
        f"## Результат проверки: верно {passed} из {len(QUESTIONS)}", "",
        "## Примеры ответов", "", *blocks[True],
        "## Примеры «Я не знаю»", "", *blocks[False],
    ]
    REPORT.write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    print(f"Верно: {passed} из {len(QUESTIONS)}. Отчёт: {REPORT.name}")


if __name__ == "__main__":
    main()
