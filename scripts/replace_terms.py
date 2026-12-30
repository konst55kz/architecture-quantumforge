"""Замена терминов: source_pages/ + terms_map.json -> knowledge_base/.

Запуск из корня проекта: python scripts/replace_terms.py

Русские слова склоняются, поэтому замены подобраны с тем же типом склонения.
Скрипт меняет только основу слова, а окончание оставляет:
"пепелацем" -> "бурмалацем", "гравицаппу" -> "флюмбарру".
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE, TARGET = ROOT / "source_pages", ROOT / "knowledge_base"

# Эти слова не склоняются и заменяются только целиком.
EXACT = {"Би", "ПЖ", "КЦ", "Цан", "Деконт", "Алексидзе", "Батуми", "Каракумы", "Кин-дза-дза", "ку", "кю", "ы",
         "Основы Жизни", "четырьмя лампочками"}
# Окончания словарных форм, которые отбрасываем, чтобы получить основу.
SUFFIXES = ("ин", "ать", "ие", "ый", "ий", "ой", "а", "я", "ы")
# Беглые гласные и другие формы, которые не получаются из основы.
IRREGULAR = {"спичек": "скрепок"}
TRANSLIT = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                    "a b v g d e e zh z i y k l m n o p r s t u f h ts ch sh sch _ y _ e yu ya".split()))


def stem(word, key):
    if key in {"Машков", "Рогозин"}:
        return word
    for s in SUFFIXES:
        if key.endswith(s):
            return word[:-len(s)]
    return word


def load_terms():
    """Возвращает {основа: (замена, склоняется ли слово)}."""
    source = json.loads((ROOT / "terms_map.json").read_text(encoding="utf-8"))
    rules = {}
    for key, value in source.items():
        inflected = key not in EXACT and not re.search(r"\d|XVIII", key)
        old, new = (stem(key, key), stem(value, key)) if inflected else (key, value)
        rules[old] = (new, inflected)
    rules.update({k: (v, False) for k, v in IRREGULAR.items()})
    # Слово со строчной буквы может стоять в начале предложения, а название
    # планеты входит в слова со строчной: "Плюк" -> "плюкане".
    for old, (new, inflected) in list(rules.items()):
        if old[0].islower():
            rules.setdefault(old[0].upper() + old[1:], (new[0].upper() + new[1:], inflected))
    return source, rules


def build_pattern(rules):
    # Длинные основы идут первыми: "чатлан" проверяется раньше, чем "чатл".
    parts = [re.escape(k) + (r"[а-яё]*" if rules[k][1] else "") for k in sorted(rules, key=len, reverse=True)]
    return re.compile(r"(?<![\w-])(?:" + "|".join(parts) + r")(?![\w])")


def replace_terms(text, rules, pattern, used):
    ordered = sorted(rules, key=len, reverse=True)

    def swap(m):
        word = m[0]
        for old in ordered:
            new, inflected = rules[old]
            if word == old or (inflected and word.startswith(old)):
                used.add(old)
                return new + word[len(old):]
        return word

    return pattern.sub(swap, text)


def file_name(title):
    latin = "".join(TRANSLIT.get(c, c) for c in title.lower()).replace("_", "")
    return re.sub(r"[^a-z0-9]+", "_", latin).strip("_") + ".md"


def main():
    source, rules = load_terms()
    pattern = build_pattern(rules)
    TARGET.mkdir(exist_ok=True)
    for old_file in TARGET.glob("*.md"):
        old_file.unlink()

    used, leaks, count = set(), [], 0
    # Проверка без учёта регистра и границ слова ловит пропущенные формы.
    stems = [k for k in rules if len(k) > 3 and not k[0].isdigit()] + ["плюк", "узм", "уэф"]
    leak_pattern = re.compile("|".join(map(re.escape, stems)), re.I)

    for path in sorted(SOURCE.glob("*.md")):
        result = replace_terms(path.read_text(encoding="utf-8"), rules, pattern, used)
        name = file_name(result.splitlines()[0].lstrip("# "))
        if (TARGET / name).exists():
            sys.exit(f"Два документа получили одно имя: {name}")
        (TARGET / name).write_text(result, encoding="utf-8")
        leaks += [f"{name}: {m[0]}" for m in leak_pattern.finditer(result)]
        # Повторный поиск ловит и короткие имена, например «Вова».
        leaks += [f"{name}: {m[0]}" for m in pattern.finditer(result) if not m[0][0].isdigit()]
        count += 1

    print(f"Документов: {count}. Терминов в словаре: {len(source)}.")
    unused = [k for k in rules if k not in used and k[0].upper() + k[1:] not in used and k[0].lower() + k[1:] not in used]
    if unused:
        print("Не встретились в текстах:", ", ".join(unused))
    if leaks:
        print("Остались исходные термины:", *leaks, sep="\n  ")
        sys.exit(1)
    print("Исходных терминов в knowledge_base не осталось.")


if __name__ == "__main__":
    main()
