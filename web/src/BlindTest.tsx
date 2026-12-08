import { useEffect, useState } from "react";

// Слепой тест: 30 пар «настоящая / сгенерированная буква». Респондент выбирает, какая сгенерирована;
// в конце получает строку результата, которую пересылает автору. ~50% верных = подделку не отличить.

type Pair = { char: string; unique: boolean; left: string; right: string; fake: "left" | "right" };
const KEY = "fontgen-blind-v1";

export default function BlindTest() {
  const [pairs, setPairs] = useState<Pair[] | null>(null);
  const [answers, setAnswers] = useState<("left" | "right")[]>(() => {
    try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch { return []; }
  });
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}assets/blind.json`).then((r) => r.json()).then((j) => setPairs(j.pairs));
  }, []);
  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch { /* приватный режим */ } }, [answers]);

  if (!pairs) return <div className="page"><p className="hint">Загрузка…</p></div>;
  const i = answers.length;
  const done = i >= pairs.length;
  const correct = answers.filter((a, k) => a === pairs[k].fake).length;
  const result = `fontgen-blind v1: ${correct}/${answers.length}; ` + answers.map((a, k) => (a === pairs[k].fake ? "1" : "0")).join("");

  return (
    <div className="page">
      <header>
        <h1>Слепой тест: где сгенерированная буква?</h1>
        <p className="lead">В каждой паре одна буква настоящая (из шрифта), другая нарисована моделью по пяти латинским буквам того же шрифта. Выберите ту, которая, по-вашему, <b>сгенерирована</b>. Если угадать трудно — выбирайте наугад.</p>
      </header>
      {!done ? (
        <section className="panel blind">
          <p className="hint">Пара {i + 1} из {pairs.length} · буква «{pairs[i].char}»</p>
          <div className="pair">
            {(["left", "right"] as const).map((side) => (
              <button key={side} className="choice" onClick={() => setAnswers([...answers, side])} aria-label={side === "left" ? "левая сгенерирована" : "правая сгенерирована"}>
                <img src={`data:image/png;base64,${pairs[i][side]}`} alt="" />
                <span>{side === "left" ? "Левая" : "Правая"} — сгенерирована</span>
              </button>
            ))}
          </div>
          {i > 0 && <button onClick={() => setAnswers(answers.slice(0, -1))}>Назад</button>}
        </section>
      ) : (
        <section className="panel">
          <h2>Готово: угадано {correct} из {pairs.length} ({Math.round((100 * correct) / pairs.length)}%)</h2>
          <p className="hint">Около 50% означает, что сгенерированные буквы не отличить от настоящих. Отправьте эту строку автору теста:</p>
          <pre className="result">{result}</pre>
          <div className="row">
            <button className="primary" onClick={() => navigator.clipboard.writeText(result).then(() => setCopied(true), () => setCopied(false))}>{copied ? "Скопировано" : "Скопировать"}</button>
            <button onClick={() => { setAnswers([]); setCopied(false); }}>Пройти заново</button>
          </div>
        </section>
      )}
      <p className="hint"><a href={import.meta.env.BASE_URL}>← к генератору</a></p>
    </div>
  );
}
