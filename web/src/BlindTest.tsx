import { useEffect, useState } from "react";

// Слепой тест: 30 пар «настоящая / сгенерированная буква». Респондент выбирает, какая сгенерирована;
// в конце получает строку результата, которую пересылает автору. ~50% верных = подделку не отличить.

type Pair = { char: string; unique: boolean; left: string; right: string; fake: "left" | "right" };

export default function BlindTest() {
  const [pairs, setPairs] = useState<Pair[] | null>(null);
  const [version, setVersion] = useState("");
  const [answers, setAnswers] = useState<("left" | "right")[]>([]);
  const [copied, setCopied] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const key = `fontgen-blind-${version}`;

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}assets/blind.json`)
      .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then((j) => {
        setVersion(j.version);
        setPairs(j.pairs);
        try { setAnswers(JSON.parse(localStorage.getItem(`fontgen-blind-${j.version}`) || "[]")); } catch { /* приватный режим */ }
      })
      .catch(() => setLoadError("Не удалось загрузить пары. Обновите страницу."));
  }, []);
  useEffect(() => { if (version) try { localStorage.setItem(key, JSON.stringify(answers)); } catch { /* приватный режим */ } }, [answers, key, version]);

  if (loadError) return <div className="page"><p className="error">{loadError}</p></div>;
  if (!pairs) return <div className="page"><p className="hint">Загрузка…</p></div>;
  const i = answers.length;
  const done = i >= pairs.length;
  const correct = answers.filter((a, k) => a === pairs[k].fake).length;
  const result = `fontgen-blind ${version}: ${correct}/${answers.length}; ` + answers.map((a, k) => (a === pairs[k].fake ? "1" : "0")).join("");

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
