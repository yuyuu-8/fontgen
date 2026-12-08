#!/bin/sh
# Долгие задачи, которые идут без присмотра (в т.ч. переживают сон ноутбука: процессы просто встают на паузу).
# Запуск отвязанно от сессии:  nohup scripts/after_hours.sh > logs/runs/after_hours.out 2>&1 &
# Каждый шаг продолжается с чекпойнта; уже выполненные шаги пропускаются по файлу-метке.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MARK=logs/runs/after_hours
mkdir -p "$MARK"
step() {  # step <имя> <команда...>
  name=$1; shift
  if [ -f "$MARK/$name.done" ]; then echo "$(date '+%H:%M') пропуск $name (уже сделано)"; return; fi
  echo "$(date '+%H:%M') старт $name: $*"
  if "$@"; then touch "$MARK/$name.done"; echo "$(date '+%H:%M') готово $name"; else echo "$(date '+%H:%M') ОШИБКА $name"; fi
}

# 1. VAE-GAN (если не доучился до перерыва — продолжится с last.pt; в конце выбор эпохи по val)
step vaegan $PY -m fontgen.train_vaegan configs/vaegan.yaml
# 2. Итоговая оценка всех моделей на test и графики генератора
step eval_all $PY -m experiments.evaluate_all --models copy_twin nearest_font cvae_base vaegan rbm stroke_lstm_base
step fig_cvae $PY -m experiments.cvae_figures --model cvae_base
step fig_vaegan $PY -m experiments.cvae_figures --model vaegan
step interp_cvae $PY -m experiments.interpolation --model cvae_base
step interp_vaegan $PY -m experiments.interpolation --model vaegan
# 3. LSTM со стилем на финальном VAE (старый чекпойнт был на VAE эпохи 9)
if [ ! -f "$MARK/lstm_style.done" ]; then rm -rf checkpoints/stroke_lstm/style; fi
step lstm_style $PY experiments/stroke_generate.py train --variant style
step lstm_eval $PY experiments/stroke_generate.py eval
step eval_lstm_style $PY -m experiments.evaluate_all --models stroke_lstm_style
# 4. Контрольный VAE без доп. начертаний (польза доп. начертаний для кириллицы)
step cvae_noextra $PY -m fontgen.train_cvae configs/cvae_noextra.yaml
step eval_noextra $PY -m experiments.evaluate_all --models cvae_noextra
# 5. Автокодировщик (короче: 4 эпохи на размерность)
step dae $PY -m fontgen.train_dae configs/dae.yaml --set epochs=4
echo "$(date '+%H:%M') все шаги пройдены"
