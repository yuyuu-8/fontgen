import { useEffect, useState } from "react";

// Слепой тест переноса стиля: показаны настоящие латинские буквы шрифта и две кириллические буквы —
// какая из них в этом же шрифте? 50% — стиль не узнаётся; чем выше, тем лучше модель переносит стиль.

type Pair = { char: string; kind: string; group: string; refs: string; left: string; right: string; correct: "left" | "right" };
const img = (b64: string) => `data:image/png;base64,${b64}`;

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
      .catch(() => setLoadError("Не удалось загрузить задания. Обновите страницу."));
  }, []);
  useEffect(() => { if (version) try { localStorage.setItem(key, JSON.stringify(answers)); } catch { /* приватный режим */ } }, [answers, key, version]);

  if (loadError) return <div className="page"><p className="error">{loadError}</p></div>;
  if (!pairs) return <div className="page"><p className="hint">Загрузка…</p></div>;
  const i = answers.length;
  const done = i >= pairs.length;
  const correct = answers.filter((a, k) => a === pairs[k].correct).length;
  const result = `fontgen-blind ${version}: ${correct}/${answers.length}; ` + answers.map((a, k) => (a === pairs[k].correct ? "1" : "0")).join("");

  return (
    <div className="page">
      <header>
        <h1>Тест: какая буква из этого шрифта?</h1>
        <p className="lead">Сверху — несколько латинских букв одного шрифта. Ниже — две кириллические буквы, нарисованные в разных шрифтах. Выберите ту, что <b>из того же шрифта</b>, что и буквы сверху. Обращайте внимание на толщину, засечки, контраст и пропорции. Если не уверены — выбирайте наугад.</p>
        <p className="hint">Сбор ответов завершён: тест прошли 11 человек, в среднем они выбирали «свою» букву в 82% случаев (<a href="https://github.com/yuyuu-8/fontgen/blob/main/reports/REPORT.md#результаты-слепого-теста">итоги в отчёте</a>). Пройти тест можно для себя.</p>
      </header>
      {!done ? (
        <section className="panel blind">
          <p className="hint">Задание {i + 1} из {pairs.length} · буква «{pairs[i].char}»</p>
          <img className="refs" src={img(pairs[i].refs)} alt="латинские буквы шрифта" />
          <div className="pair">
            {(["left", "right"] as const).map((side) => (
              <button key={side} className="choice" onClick={() => setAnswers([...answers, side])} aria-label={side === "left" ? "левая из этого шрифта" : "правая из этого шрифта"}>
                <img src={img(pairs[i][side])} alt="" />
                <span>{side === "left" ? "Левая" : "Правая"} — из этого шрифта</span>
              </button>
            ))}
          </div>
          {i > 0 && <button onClick={() => setAnswers(answers.slice(0, -1))}>Назад</button>}
        </section>
      ) : (
        <section className="panel">
          <h2>Готово: верно {correct} из {pairs.length} ({Math.round((100 * correct) / pairs.length)}%)</h2>
          <p className="hint">50% — угадывание; чем выше, тем лучше видно, что буква нарисована в стиле этого шрифта. Участники исследования в среднем набрали 82%. Строка результата:</p>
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
