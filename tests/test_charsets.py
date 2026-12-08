from fontgen.data import charsets as cs


def test_sizes():
    assert cs.N_LATIN == 26 and cs.N_CYRILLIC == 35 and cs.N_CHARS == 61
    assert cs.CHARSET[26] == "А" and cs.CHARSET[32] == "Ё" and cs.CHARSET[59] == "І" and cs.CHARSET[60] == "Ў"


def test_twins_and_classes():
    assert len(cs.TWINS) == 12 and len(cs.UNIQUE_CYR_IDS) == 23
    assert cs.N_VISUAL_CLASSES == 49
    for cyr, lat in cs.TWINS.items():
        assert cs.VISUAL_CLASS[cyr] == cs.VISUAL_CLASS[lat] == lat
    uniq = [cs.VISUAL_CLASS[i] for i in cs.UNIQUE_CYR_IDS]
    assert sorted(uniq) == list(range(26, 49))
    assert set(cs.UNIQUE_CYR) == set("БГДЁЖЗИЙЛПУФЦЧШЩЪЫЬЭЮЯЎ")


def test_style_and_eval_letters():
    assert len(cs.STYLE_LETTERS_LAT) == len(cs.STYLE_LETTERS_CYR) == 8
    assert all(c in cs.CHARSET for c in cs.STYLE_LETTERS_LAT + cs.STYLE_LETTERS_CYR + cs.EVAL_REFS)
