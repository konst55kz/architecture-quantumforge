"""Консольный бот.

Запуск:                python scripts/bot.py
Без защиты (для теста): python scripts/bot.py --protection none
Один слой:             python scripts/bot.py --protection pre_prompt
"""
import argparse

from rag_pipeline import LLMError, RagBot, format_answer


def main():
    parser = argparse.ArgumentParser(description="RAG-бот по базе знаний")
    parser.add_argument("--protection", help="all, none или слои через запятую: pre_prompt,sanitize,filter,output")
    args = parser.parse_args()

    print("Загружаю индекс и модель эмбеддингов...")
    bot = RagBot(args.protection)
    print(f"Бот готов. LLM: {bot.model}. Защита: {', '.join(sorted(bot.layers)) or 'ОТКЛЮЧЕНА'}")
    print("Чтобы выйти, введите: выход")
    while True:
        try:
            question = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"выход", "exit", "quit"}:
            break
        if not question:
            continue
        try:
            print("\nБот:\n" + format_answer(bot.ask(question)))
        except LLMError as error:
            print(f"\nОшибка: {error}")
    print("\nДо свидания!")


if __name__ == "__main__":
    main()
