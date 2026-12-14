# fontgen — генерация недостающих букв шрифта

Система получает 1–5 изображений букв одного шрифта и рисует остальные буквы в том же стиле. Главный
сценарий — перенос стиля с латиницы на кириллицу, включая белорусские «І» и «Ў». Модель разделяет
содержание (какой символ) и стиль (толщина, засечки, контраст, наклон): энкодер сжимает стиль образцов
в вектор z, декодер рисует любую букву по z и метке символа. Результат — черновик для дизайнера, а не
файл шрифта.

**Демо:** https://yuyuu-8.github.io/fontgen/ · **Отчёт с результатами:** [reports/REPORT.md](reports/REPORT.md)

## Результаты кратко

Test, 31 шрифт с кириллицей, образцы A H O R S (K = 5); подробности и интервалы — в отчёте.

| Модель | SSIM уникальной кириллицы | Точность символов | Стиль кириллицы |
| --- | --- | --- | --- |
| Условный VAE | 0.766 | 0.926 | 0.774 |
| VAE + плавная бинаризация (в демо) | 0.801 | 0.896 | 0.742 |
| VAE-GAN | 0.775 | 0.913 | 0.710 |
| Ближайший шрифт (базовый) | 0.787 | 0.971 | 0.710 |

По автоматической мере стиля VAE опережает «ближайший шрифт» при K = 1, 3 и 5, но разница в пределах
бутстреп-интервалов. Слепой тест (11 человек, не знакомых с проектом): букву, нарисованную моделью по
образцам этого шрифта, отличают от буквы по образцам чужого в 81.8% случаев (угадывание — 50%).


## Установка

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -e ".[server,dev,web]"
```

Устройство выбирается автоматически: CUDA → Apple MPS → CPU. Пути к данным и чекпойнтам можно
переопределить переменными `FONTGEN_DATA` и `FONTGEN_CKPT` (например, на смонтированный Google Drive в Colab).

## Данные

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/google/fonts.git data/raw/fonts
cd data/raw/fonts && git sparse-checkout init --no-cone \
  && printf '/ofl/*/METADATA.pb\n/apache/*/METADATA.pb\n/ufl/*/METADATA.pb\n' > .git/info/sparse-checkout \
  && git checkout && cd -
.venv/bin/python -m fontgen.data.build_dataset          # ~20 с: скачивает нужные файлы, растеризует, разбивает
```

Набор `v1` собран по google/fonts на коммите `1179807583d55291a13604e30b6affd988d08bb4` (2026-12-07). Чтобы
получить тот же список шрифтов, перед сборкой выполните
`git -C data/raw/fonts fetch --depth 1 origin 1179807583d55291a13604e30b6affd988d08bb4 && git -C data/raw/fonts checkout FETCH_HEAD`.

Результат — `data/processed/v1/`: `glyphs64.npz` (images uint8 [F, 61, 64, 64], mask bool [F, 61]),
`fonts.csv`, `outlines.pkl`, а также `dropped.csv` (что отброшено и почему), `clipped.csv` (обрезанные
глифы) и `build_report.json`. Мини-набор из 30 шрифтов для отладки — `data/mini/`.

Набор символов (`fontgen/data/charsets.py`): 26 латинских заглавных (char_id 0–25) и 35 кириллических
(26–60: русский алфавит с Ё, затем І, Ў). 12 букв-двойников объединены с латинскими в 49 визуальных классов.

## Обучение

Все гиперпараметры — в `configs/*.yaml`; `--fast` прогоняет 2 коротких эпохи на мини-наборе, `--set key=value`
переопределяет параметры. Чекпойнты (`checkpoints/<имя>/best.pt`, `last.pt`) хранят state_dict, конфиг
и версию набора символов; обучение продолжается с `last.pt`. Логи — `logs/runs/<имя>.csv` и `.log`.

| Модель | Команда |
| --- | --- |
| Классификаторы и «судьи» (символы, гарнитуры lat/cyr, МСП); копирует судью символов в `checkpoints/judge_char/` | `scripts/train_classifiers.sh` |
| Шумоподавляющий автокодировщик | `.venv/bin/python -m fontgen.train_dae configs/dae.yaml` |
| Условный VAE (центральная модель) | `.venv/bin/python -m fontgen.train_cvae configs/cvae_base.yaml` |
| VAE-GAN | `.venv/bin/python -m fontgen.train_vaegan configs/vaegan.yaml` |
| Хопфилд, RBM | `.venv/bin/python experiments/hopfield.py`, `experiments/rbm.py` |
| Аппроксимация контура, карта Кохонена | `experiments/contour.py`, `experiments/som.py` |
| LSTM по штрихам (прогноз и генерация) | `experiments/stroke_forecast.py`, `experiments/stroke_generate.py` |

Эпоха условного VAE и VAE-GAN — 500 шагов оптимизатора (эпизоды сэмплируются).

## Оценка

```bash
.venv/bin/python -m experiments.evaluate_all             # reports/metrics.csv, reports/figures/eval_*.png
.venv/bin/python -m experiments.evaluate_all --models cvae_base+sharp8 cvae_noextra   # остальные строки таблицы
.venv/bin/python -m experiments.cvae_figures --model cvae_base
.venv/bin/python -m experiments.interpolation --model cvae_base
```

Все генеративные модели оцениваются одной функцией `fontgen.metrics.evaluate_generation` на test:
сценарий «внутри алфавита» (образцы A H O R S → 21 латинская), «латиница → кириллица» (→ 35 кириллических,
отдельно 12 двойников и 23 уникальные) и K = 1, 3, 5. Метрики: L1, SSIM, точность символов и стиля
(замороженные классификаторы), FID на признаках собственного классификатора — значения несравнимы с
опубликованными FID на Inception-v3. Интервалы — бутстреп по шрифтам. Для сравнения — базовые методы
«копия двойника» и «ближайший шрифт».

Слепой тест (страница `#blind` демо) сводится командой
`.venv/bin/python -m experiments.blind_summary answers.txt --out reports/blind_results.json --fig reports/figures/blind_results.png`,
где `answers.txt` — строки вида `fontgen-blind <версия>: 24/30; 1110…`, по одной на респондента.

## Инференс из Python

```python
import torch
from fontgen.models.cvae import FontCVAE
from fontgen.utils import load_checkpoint
from fontgen.data.charsets import ids, CYRILLIC

ck = load_checkpoint("checkpoints/cvae_base/best.pt")
model = FontCVAE(z_dim=ck["config"]["z_dim"], inject_char=ck["config"]["inject_char"]).eval()
model.load_state_dict(ck["state_dict"])
refs = torch.rand(1, 5, 1, 64, 64)        # 5 глифов 64×64, 1 — штрих (см. fontgen/preprocess.py)
out = model.complete_alphabet(refs, torch.tensor([ids("AHORS")]), ids(CYRILLIC))   # [1, 35, 1, 64, 64]
```

## Веб-демо

**Онлайн: https://yuyuu-8.github.io/fontgen/** — работает в браузере на компьютере и телефоне, без сервера:
энкодер и декодер экспортированы в ONNX и выполняются через onnxruntime-web (WASM), тестовые шрифты лежат
статическими атласами. Первая загрузка скачивает модель (~20 МБ), дальше она берётся из кэша браузера.

Что можно сделать: выбрать тестовый шрифт и сгенерировать кириллицу по 1–5 латинским буквам (рядом —
настоящие буквы шрифта), загрузить или нарисовать свои буквы, набрать строку «ШРЫФТ ДЛЯ БЕЛАРУСІ»,
пройти ползунком интерполяцию между двумя шрифтами, скачать глифы архивом PNG.

Загруженные изображения проходят ту же предобработку, что и датасет: Оцу, инверсия тёмного фона,
обрезка, единый масштаб, выравнивание по базовой линии. Браузерная версия (`web/src/preprocess.ts`)
проверяется тестом на совпадение с Python-версией (`fontgen/preprocess.py`).

```bash
scripts/deploy_web.sh [checkpoints/<модель>/best.pt]   # экспорт ONNX + сборка + публикация в ветку gh-pages
cd web && npm install && npm run dev                    # локально: http://localhost:5173 (нужен экспорт)
```

Веб-демо обходится без сервера. Как эталон и для интеграции есть REST API на FastAPI (`server/app.py`,
`.venv/bin/uvicorn server.app:app --port 8000`; модель по умолчанию — `checkpoints/cvae_base`, другую можно задать
переменной `FONTGEN_MODEL`). `docker compose up --build` поднимает API (порт 8000) и собранное веб-демо (порт 5173);
перед этим нужны данные, чекпойнты и экспорт ассетов демо: `.venv/bin/python -m fontgen.export_web`.

## Ключевые проектные решения

- **Масштаб по латинице.** Каждый шрифт растеризуется с единым масштабом: объединённая рамка его латинских
  букв занимает 44 px по высоте, верх на строке 13 кадра 64×64. Пропорции букв сохраняются («I» не
  растягивается до ширины «Ж»), а надстрочные знаки Ё, Й, Ў и выносные Д, Ц, Щ помещаются в кадр.
- **Наличие символа — по cmap**, а не по растеризации: иначе в данные попадают пустые прямоугольники `.notdef`.
- **Без утечки между выборками.** Почти одинаковые семейства (общая латиница или кириллица, SC- и
  Display-версии, клоны Noto) удаляются как дубликаты или объединяются в кластеры, и разбиение
  80/10/10 идёт по кластерам. Из-за этого test смещён к стилям без близких родственников в train,
  и метрики скорее консервативны.
- **Кириллица в test — не меньше 30 семейств**: для семейств с кириллицей доля test повышена до 13%.
  Train-семействам с кириллицей добавлены начертания другой насыщенности (без курсива).
- **Эпизоды обучения:** 1–5 образцов и 8 целей; в половине эпизодов образцы — латиница, цели —
  кириллица. Эпоха — 500 шагов, KL-отжиг — первые 10 эпох.
- **Стиль кириллицы оценивается кириллическим классификатором** гарнитур (буквы Б Г Д Ж З Л Ф Я):
  латинский вариант не может оценить сгенерированную кириллицу.
- **Метрики переноса — отдельно для 12 двойников и 23 уникальных букв**, иначе почти скопированные
  А, О, С завышают результат.

## Тесты

```bash
.venv/bin/python -m pytest -q          # быстрые
.venv/bin/python -m pytest -q -m ""    # все, включая медленные (переобучение одного батча, полный датасет)
```
