"""Набор символов проекта. Порядок фиксирован: индекс символа в CHARSET = его char_id.

Меняется только вместе с CHARSET_VERSION: от порядка зависят все модели и чекпойнты.
"""

CHARSET_VERSION = "v1"

LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"  # char_id 0–25
RUSSIAN = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"  # 33 буквы
BELARUSIAN_EXTRA = "ІЎ"
CYRILLIC = RUSSIAN + BELARUSIAN_EXTRA  # char_id 26–60
CHARSET = LATIN + CYRILLIC  # 61

N_LATIN = len(LATIN)
N_CYRILLIC = len(CYRILLIC)
N_CHARS = len(CHARSET)

CHAR_ID = {c: i for i, c in enumerate(CHARSET)}
LATIN_IDS = list(range(N_LATIN))
CYRILLIC_IDS = list(range(N_LATIN, N_CHARS))

# Кириллическая буква -> графически совпадающая латинская.
TWIN_PAIRS = {
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I",
}
TWINS = {CHAR_ID[c]: CHAR_ID[l] for c, l in TWIN_PAIRS.items()}  # cyr char_id -> lat char_id
TWIN_CYR_IDS = sorted(TWINS)
UNIQUE_CYR_IDS = [i for i in CYRILLIC_IDS if i not in TWINS]
UNIQUE_CYR = "".join(CHARSET[i] for i in UNIQUE_CYR_IDS)


def _build_visual_classes() -> list[int]:
    """char_id -> визуальный класс. Латиница 0–25, уникальная кириллица 26–48, двойники — класс латинской пары."""
    vc = list(range(N_LATIN)) + [-1] * N_CYRILLIC
    nxt = N_LATIN
    for i in CYRILLIC_IDS:
        if i in TWINS:
            vc[i] = TWINS[i]
        else:
            vc[i] = nxt
            nxt += 1
    return vc


VISUAL_CLASS = _build_visual_classes()
N_VISUAL_CLASSES = max(VISUAL_CLASS) + 1  # 49

# Буквы для классификатора гарнитур.
STYLE_LETTERS_LAT = "ABEGOQRS"
STYLE_LETTERS_CYR = "БГДЖЗЛФЯ"

# Фиксированные образцы для оценки (порядок важен: K=1 -> A, K=3 -> A H O, K=5 -> все).
EVAL_REFS = "AHORS"

CATEGORIES = ["SERIF", "SANS_SERIF", "DISPLAY", "HANDWRITING", "MONOSPACE"]
CATEGORY_ID = {c: i for i, c in enumerate(CATEGORIES)}


def ids(chars: str) -> list[int]:
    return [CHAR_ID[c] for c in chars]


assert N_LATIN == 26 and N_CYRILLIC == 35 and N_CHARS == 61
assert len(TWINS) == 12 and len(UNIQUE_CYR_IDS) == 23 and N_VISUAL_CLASSES == 49
