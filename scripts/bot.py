"""Консольный бот. Запуск: python scripts/bot.py"""
from rag_pipeline import LLMError, RagBot, format_answer


def main():
    print("Загружаю индекс и модель эмбеддингов...")
    bot = RagBot()
    print(f"Бот готов. LLM: {bot.model}. Чтобы выйти, введите: выход")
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
