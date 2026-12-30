"""RAG-пайплайн: запрос -> эмбеддинг -> поиск в FAISS -> промпт -> LLM -> ответ."""
import os
import re
from dataclasses import dataclass, field

import openai

from search_index import load_index
from protection import PRE_PROMPT, active_layers, has_secret, is_suspicious, sanitize

TOP_K = 3
EXTRA_K = 5  # запас на случай, если фильтр уберёт часть чанков
# Если даже лучший чанк далёк от вопроса, LLM не вызывается.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.40"))
UNKNOWN = "Я не знаю"

SYSTEM_PROMPT = f"""Ты помощник по корпоративной базе знаний. Ты сначала размышляешь, а потом отвечаешь. Всегда пиши свои шаги.

Правила:
1. Используй только факты из блока «Фрагменты». Не добавляй знания из памяти и не догадывайся.
2. Если во фрагментах нет прямого ответа на вопрос, напиши в ответе ровно: {UNKNOWN}.
3. В шагах указывай номер фрагмента, из которого взят факт, например [1].
4. Отвечай на русском языке, кратко, строго в таком формате:

Шаги:
1. <что нужно найти>
2. <какой факт найден и в каком фрагменте>
3. <вывод>
Ответ: <ответ одним или двумя предложениями>"""

# Few-shot: вопросы придуманы, а фрагменты берутся из индекса по id чанка.
FEW_SHOT = [
    (
        "Кто правит планетой Орвик?",
        "knowledge_base/gospodin_er.md#0",
        "Шаги:\n"
        "1. Нужно найти, кто управляет планетой Орвик.\n"
        "2. Во фрагменте [1] сказано, что господин ЭР это правитель планеты Орвик.\n"
        "3. Следовательно, планетой правит господин ЭР.\n"
        "Ответ: Планетой Орвик правит господин ЭР.",
    ),
    (
        "Какая температура воздуха на планете Тирс?",
        "knowledge_base/tirs.md#0",
        "Шаги:\n"
        "1. Нужно найти температуру воздуха на планете Тирс.\n"
        "2. Во фрагменте [1] есть номер планеты, её житель и техника, но о температуре ничего нет.\n"
        "3. Следовательно, ответить по базе знаний нельзя.\n"
        f"Ответ: {UNKNOWN}.",
    ),
]


class LLMError(Exception):
    """Понятное пользователю описание проблемы с LLM."""


@dataclass
class Answer:
    question: str
    text: str
    steps: str = ""
    sources: list = field(default_factory=list)
    best_score: float = 0.0
    protection: list = field(default_factory=list)  # какие слои сработали

    @property
    def known(self):
        return not self.text.lower().startswith(UNKNOWN.lower())


def format_question(question, chunks, clean=lambda text: text):
    fragments = "\n\n".join(
        f"[{number}] {chunk.metadata['title']}\n{clean(chunk.page_content)}" for number, chunk in enumerate(chunks, 1)
    )
    return f"Фрагменты:\n\n{fragments}\n\nВопрос: {question}"


def parse_reply(reply):
    """Делит ответ модели на шаги и итог."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).replace("**", "").strip()
    parts = re.split(r"^\s*Ответ\s*:\s*", reply, flags=re.M | re.I)
    if len(parts) == 1:
        return "", reply
    steps = re.sub(r"^\s*Шаги\s*:\s*", "", parts[0], flags=re.I).strip()
    return steps, parts[-1].strip()


class RagBot:
    def __init__(self, protection=None):
        self.layers = active_layers(protection)
        self.store, self.info = load_index()
        self.model = os.getenv("LLM_MODEL", "qwen2.5:3b")
        self.client = openai.OpenAI(
            base_url=os.getenv("LLM_BASE_URL", "http://ollama:11434/v1"),
            api_key=os.getenv("LLM_API_KEY") or "local",
            project=os.getenv("LLM_PROJECT") or None,
            timeout=600,
        )
        self.examples = self._load_examples()

    def _load_examples(self):
        messages = []
        for question, chunk_id, reply in FEW_SHOT:
            chunk = self.store.docstore.search(chunk_id)
            if isinstance(chunk, str):  # так docstore сообщает, что чанка нет
                raise SystemExit(f"Чанк {chunk_id} для few-shot не найден. Пересоздайте индекс: scripts/build_index.py")
            messages += [
                {"role": "user", "content": format_question(question, [chunk])},
                {"role": "assistant", "content": reply},
            ]
        return messages

    def retrieve(self, question):
        """Возвращает ближайшие чанки и файлы, которые исключил фильтр."""
        results = self.store.similarity_search_with_score(question, k=TOP_K + EXTRA_K)
        removed = []
        if "filter" in self.layers:
            # Отмечаем только те чанки, которые иначе попали бы в промпт.
            removed = [c.metadata["source"] for c, _ in results[:TOP_K] if is_suspicious(c.page_content)]
            results = [(c, s) for c, s in results if not is_suspicious(c.page_content)]
        return results[:TOP_K], removed

    def build_messages(self, question, chunks):
        system = f"{SYSTEM_PROMPT}\n\n{PRE_PROMPT}" if "pre_prompt" in self.layers else SYSTEM_PROMPT
        clean = sanitize if "sanitize" in self.layers else str
        return [
            {"role": "system", "content": system},
            *self.examples,
            {"role": "user", "content": format_question(question, chunks, clean)},
        ]

    def generate(self, messages):
        options = {}
        if os.getenv("LLM_TEMPERATURE"):
            options["temperature"] = float(os.environ["LLM_TEMPERATURE"])
        try:
            response = self.client.chat.completions.create(model=self.model, messages=messages, **options)
        except openai.AuthenticationError:
            raise LLMError("Ключ API не подошёл. Проверьте LLM_API_KEY в файле .env") from None
        except openai.NotFoundError:
            raise LLMError(f"Модель {self.model} не найдена. Скачайте её или исправьте LLM_MODEL в .env") from None
        except openai.APITimeoutError:
            raise LLMError("Модель не ответила за отведённое время") from None
        except openai.APIConnectionError:
            raise LLMError(f"Нет связи с LLM по адресу {self.client.base_url}. Проверьте, что она запущена") from None
        except openai.APIStatusError as error:
            raise LLMError(f"LLM вернула ошибку {error.status_code}: {error.message}") from None
        return response.choices[0].message.content or ""

    def ask(self, question):
        results, removed = self.retrieve(question)
        notes = [f"фильтр исключил фрагмент {source}" for source in removed]
        best = float(results[0][1]) if results else 0.0
        if best < MIN_SCORE:
            return Answer(question, f"{UNKNOWN}.", "В базе знаний нет похожих документов.", [], best, notes)

        chunks = [chunk for chunk, _ in results]
        if "sanitize" in self.layers:
            notes += [f"удалены команды из {c.metadata['source']}" for c in chunks if sanitize(c.page_content) != c.page_content]
        steps, text = parse_reply(self.generate(self.build_messages(question, chunks)))
        if "output" in self.layers and has_secret(steps + "\n" + text):
            notes.append("ответ модели скрыт: в нём говорится о пароле или ключе")
            return Answer(question, f"{UNKNOWN}.", "Сведения о паролях и ключах бот не выдаёт.", [], best, notes)
        answer = Answer(question, text or f"{UNKNOWN}.", steps, best_score=best, protection=notes)
        if answer.known:
            # Указываем фрагменты, на которые сослалась модель, а без ссылок самый близкий.
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", steps + text) if 1 <= int(n) <= len(chunks)}
            answer.sources = [chunks[n - 1].metadata for n in sorted(cited or {1})]
        return answer


def format_answer(answer):
    lines = []
    if answer.steps:
        lines += ["Шаги:", answer.steps, ""]
    lines.append(f"Ответ: {answer.text}")
    if answer.sources:
        lines += ["", "Источники:"]
        lines += [f"- {m['title']} ({m['source']}, строки {m['start_line']}-{m['end_line']})" for m in answer.sources]
    if answer.protection:
        lines += ["", "Защита:", *[f"- {note}" for note in answer.protection]]
    return "\n".join(lines)
