import { useEffect, useMemo, useRef, useState } from "react";
import { api, loadModels, png, type Font, type Glyphs, type StylePoint, type Target } from "./engine";

const LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const CYRILLIC = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯІЎ";
const TARGET_CHARS: Record<Target, string> = { latin: LATIN, cyrillic: CYRILLIC, all: LATIN + CYRILLIC };
const DEFAULT_TEXT = "ШРЫФТ ДЛЯ БЕЛАРУСІ";
const CATEGORY: Record<string, string> = {
  SERIF: "с засечками", SANS_SERIF: "без засечек", DISPLAY: "акцидентный", HANDWRITING: "рукописный", MONOSPACE: "моноширинный",
};

type Upload = { id: number; char: string; data: string };
type Result = { glyphs: Glyphs; real?: Record<string, string | null>; latin?: Glyphs; source: string; chars?: string; note?: string; base?: Glyphs };
const SLIDERS: [string, string, number, number][] = [["weight", "Жирность", -1, 1.5], ["serif", "Засечки", -1, 1.5], ["handwriting", "Рукописность", -1, 1.5]];
const CAT_COLOR: Record<string, string> = { SERIF: "#2a5bd7", SANS_SERIF: "#1a9e77", DISPLAY: "#e07b00", HANDWRITING: "#c2185b", MONOSPACE: "#7b3fb5" };

export default function App() {
  const [fonts, setFonts] = useState<Font[]>([]);
  const [mode, setMode] = useState<"font" | "upload">("font");
  const [fontId, setFontId] = useState<number | null>(null);
  const [refs, setRefs] = useState("AHORS");
  const [target, setTarget] = useState<Target>("cyrillic");
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [preprocessed, setPreprocessed] = useState<Glyphs | null>(null);
  const [text, setText] = useState(DEFAULT_TEXT);
  const [textPng, setTextPng] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [flowStep, setFlowStep] = useState<string | null>(null);

  const [status, setStatus] = useState<string>("");
  useEffect(() => {
    loadModels(setStatus).catch((e) => setError(`Модель не загрузилась: ${(e as Error).message}`));
  }, []);

  useEffect(() => {
    api.fonts().then((f) => { setFonts(f); setFontId(f.find((x) => x.has_cyrillic)?.id ?? f[0]?.id ?? null); }).catch((e) => setError(e.message));
  }, []);

  const shown = useMemo(() => fonts.filter((f) => f.name.toLowerCase().includes(query.toLowerCase())), [fonts, query]);
  const chars = result?.chars ?? (target === "latin" ? LATIN : target === "cyrillic" ? CYRILLIC : LATIN + CYRILLIC);

  async function run<T>(fn: () => Promise<T>): Promise<T | undefined> {
    setBusy(true); setError(null);
    try { return await fn(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  async function generate() {
    setFlowStep(null);
    if (mode === "font" && fontId !== null) {
      const r = await run(() => api.fromFont(fontId, refs, target));
      if (r) { setResult({ glyphs: r.glyphs, real: r.real, latin: r.latin, source: fonts.find((f) => f.id === fontId)?.name ?? "", chars: TARGET_CHARS[target] }); setPreprocessed(null); }
    } else if (mode === "upload") {
      const items = uploads.filter((u) => u.char && u.data);
      if (!items.length) { setError("Добавьте хотя бы одну букву и укажите, какая это буква"); return; }
      const r = await run(() => api.fromImages(items.map(({ char, data }) => ({ char, data })), target));
      if (r) { setResult({ glyphs: r.glyphs, source: "ваши буквы", chars: TARGET_CHARS[target] }); setPreprocessed(r.preprocessed); }
    }
  }

  useEffect(() => {
    if (!result) return;
    const need = [...new Set(text.toUpperCase().replace(/ /g, ""))];
    const missing = need.filter((c) => !result.glyphs[c]);
    if (missing.length) { setTextPng(null); return; }
    api.renderText(result.glyphs, text).then((r) => setTextPng(r.png)).catch(() => setTextPng(null));
  }, [result, text]);

  function save(blob: Blob, name: string) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  async function download() {
    if (!result) return;
    const blob = await run(() => api.zip(result.glyphs));
    if (blob) save(blob, "glyphs.zip");
  }

  async function downloadFont() {
    if (!result) return;
    const family = `Fontgen ${result.source}`.replace(/[^\p{L}\p{N} -]/gu, "").slice(0, 48);
    const blob = await run(() => api.makeFont({ ...result.latin, ...result.glyphs }, family));
    if (blob) save(blob, `${family.replace(/ /g, "-")}.ttf`);
  }

  async function refine() {
    if (!result) return;
    setFlowStep("загрузка диффузионной модели (≈13 МБ)…");
    const r = await run(() => api.refine(chars, (g, i, n) => {
      setFlowStep(`шаг ${i} из ${n}`);
      setResult((cur) => (cur ? { ...cur, base: cur.base ?? cur.glyphs, glyphs: { ...cur.glyphs, ...g } } : cur));
    }));
    setFlowStep(r ? "готово: буквы дорисованы диффузией" : null);
  }

  function showResult(r: Result) {
    setResult(r);
    setFlowStep(null);
    setPreprocessed(null);
    requestAnimationFrame(() => document.getElementById("result")?.scrollIntoView({ behavior: "smooth", block: "start" }));
  }

  return (
    <div className="page">
      <header>
        <h1>Генерация кириллицы по нескольким буквам шрифта</h1>
        <p className="lead">Модель смотрит на 1–5 букв шрифта, сжимает их стиль в вектор и рисует остальные буквы. Всё считается прямо в браузере — на компьютере и на телефоне. Результат можно скачать установочным файлом шрифта .ttf: буквы векторизуются автоматически, это черновик для дизайнера (только заглавные, разрешение исходных букв 64×64). На <a href="#style-map">карте стилей</a> можно смешивать шрифты и придумывать новые, а в <a href="#blind">слепом тесте</a> — проверить, узнаёте ли вы шрифт в сгенерированной кириллице.</p>
      </header>

      <section className="panel controls">
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={mode === "font"} onClick={() => setMode("font")}>Шрифт из тестовой выборки</button>
          <button role="tab" aria-selected={mode === "upload"} onClick={() => setMode("upload")}>Свои буквы</button>
        </div>

        {mode === "font" ? (
          <div className="font-pick">
            <input id="font-search" placeholder="Поиск по названию" value={query} onChange={(e) => setQuery(e.target.value)} />
            <ul className="font-list">
              {shown.map((f) => (
                <li key={f.id}>
                  <button className={f.id === fontId ? "sel" : ""} onClick={() => setFontId(f.id)}>
                    <span className="pv" style={{ backgroundImage: `url(${f.preview})` }} aria-hidden />
                    <span>{f.name}<small>{CATEGORY[f.category] ?? f.category}{f.has_cyrillic ? " · есть кириллица" : ""}</small></span>
                  </button>
                </li>
              ))}
            </ul>
            <label>Буквы-образцы <input id="refs" value={refs} maxLength={5} onChange={(e) => setRefs(e.target.value.toUpperCase().replace(/[^A-Z]/g, ""))} /></label>
          </div>
        ) : (
          <Uploader uploads={uploads} setUploads={setUploads} />
        )}

        <div className="row">
          <label>Что сгенерировать
            <select id="target" value={target} onChange={(e) => setTarget(e.target.value as Target)}>
              <option value="cyrillic">Кириллицу (35 букв)</option>
              <option value="latin">Латиницу (26 букв)</option>
              <option value="all">Всё (61 буква)</option>
            </select>
          </label>
          <button className="primary" disabled={busy} onClick={generate}>{busy ? "Генерация…" : "Сгенерировать"}</button>
        </div>
        {status && <p className="hint" role="status">{status}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </section>

      {result && (
        <section className="panel" id="result">
          <div className="row between">
            <h2>Алфавит: {result.source}</h2>
            <div className="row tight">
              <button disabled={busy} onClick={refine} title="Диффузионная модель (flow matching) дорисовывает чёткие буквы из шума по черновику VAE">Дорисовать диффузией</button>
              <button className="primary" disabled={busy} onClick={downloadFont}>Скачать шрифт .ttf</button>
              <button disabled={busy} onClick={download}>PNG архивом</button>
            </div>
          </div>
          {result.note && <p className="hint">{result.note}</p>}
          {flowStep && <p className="hint" role="status">Диффузия: {flowStep}</p>}
          {result.latin && Object.keys(result.latin).length > 0 && <p className="hint">В файл шрифта добавятся и настоящие латинские буквы этого шрифта.</p>}
          {preprocessed && (
            <div className="prep"><span>Как модель видит ваши буквы:</span>{Object.entries(preprocessed).map(([c, b]) => <img key={c} src={png(b)} alt={c} title={c} />)}</div>
          )}
          <StyleSliders key={result.source + (result.note ?? "")} chars={chars} onGlyphs={(g) => { setFlowStep(null); setResult((r) => (r ? { ...r, base: r.base ?? r.glyphs, glyphs: g ?? r.base ?? r.glyphs } : r)); }} />
          <div className="grid">
            {chars.split("").map((c) => (
              <figure key={c}>
                <figcaption>{c}</figcaption>
                {result.glyphs[c] && <img src={png(result.glyphs[c])} alt={`${c} сгенерированная`} />}
                {result.real && (result.real[c] ? <img className="real" src={png(result.real[c]!)} alt={`${c} настоящая`} /> : <div className="real none">нет</div>)}
              </figure>
            ))}
          </div>
          {result.real && <p className="hint">Верхняя строка — генерация, нижняя — настоящие буквы шрифта.</p>}

          <h2>Строка текста</h2>
          <input id="sample-text" className="wide" value={text} onChange={(e) => setText(e.target.value.toUpperCase())} />
          {textPng ? <img className="line" src={png(textPng)} alt={text} /> : <p className="hint">Для строки нужны все её буквы: выберите «Всё» или уберите недостающие символы.</p>}
        </section>
      )}

      <StyleMap onResult={showResult} />
      <Interpolation fonts={fonts} />
    </div>
  );
}

function Uploader({ uploads, setUploads }: { uploads: Upload[]; setUploads: (u: Upload[]) => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const [drawChar, setDrawChar] = useState("A");

  useEffect(() => { clear(); }, []);
  function clear() {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 256, 256);
  }
  function pos(e: React.PointerEvent) {
    const r = canvas.current!.getBoundingClientRect();
    return [((e.clientX - r.left) * 256) / r.width, ((e.clientY - r.top) * 256) / r.height];
  }
  function down(e: React.PointerEvent) {
    drawing.current = true;
    const ctx = canvas.current!.getContext("2d")!;
    const [x, y] = pos(e);
    ctx.beginPath(); ctx.moveTo(x, y);
    ctx.lineWidth = 16; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#000";
  }
  function move(e: React.PointerEvent) {
    if (!drawing.current) return;
    const ctx = canvas.current!.getContext("2d")!;
    const [x, y] = pos(e);
    ctx.lineTo(x, y); ctx.stroke();
  }
  function addFiles(files: FileList | null) {
    if (!files) return;
    const next = [...uploads];
    Array.from(files).slice(0, 5 - uploads.length).forEach((f, i) => {
      const reader = new FileReader();
      const guess = f.name.match(/^([A-Za-z])[^A-Za-z]/)?.[1]?.toUpperCase() ?? "";
      reader.onload = () => {
        next.push({ id: Date.now() + i, char: guess, data: reader.result as string });
        setUploads([...next]);
      };
      reader.readAsDataURL(f);
    });
  }
  function addDrawing() {
    if (uploads.length >= 5) return;
    setUploads([...uploads, { id: Date.now(), char: drawChar, data: canvas.current!.toDataURL("image/png") }]);
    clear();
  }
  return (
    <div className="upload">
      <p className="hint">Загрузите 1–5 изображений латинских заглавных букв одного шрифта (лучше A, H, O, R, S) и укажите, какая буква на каждом. Можно нарисовать букву мышью.</p>
      <input id="files" type="file" accept="image/*" multiple onChange={(e) => addFiles(e.target.files)} disabled={uploads.length >= 5} />
      <ul className="uploads">
        {uploads.map((u) => (
          <li key={u.id}>
            <img src={u.data} alt="" />
            <input aria-label="какая это буква" value={u.char} maxLength={1}
              onChange={(e) => setUploads(uploads.map((x) => (x.id === u.id ? { ...x, char: e.target.value.toUpperCase() } : x)))} />
            <button aria-label="убрать" onClick={() => setUploads(uploads.filter((x) => x.id !== u.id))}>×</button>
          </li>
        ))}
      </ul>
      <div className="draw">
        <canvas ref={canvas} width={256} height={256} onPointerDown={down} onPointerMove={move} onPointerUp={() => (drawing.current = false)} onPointerLeave={() => (drawing.current = false)} />
        <div>
          <label>Буква <input id="draw-char" value={drawChar} maxLength={1} onChange={(e) => setDrawChar(e.target.value.toUpperCase())} /></label>
          <button onClick={addDrawing} disabled={uploads.length >= 5}>Добавить рисунок</button>
          <button onClick={clear}>Очистить</button>
        </div>
      </div>
    </div>
  );
}

function StyleSliders({ chars, onGlyphs }: { chars: string; onGlyphs: (g: Glyphs | null) => void }) {
  const [alpha, setAlpha] = useState<Record<string, number>>({ weight: 0, serif: 0, handwriting: 0 });
  const [err, setErr] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  function change(k: string, v: number) {
    const next = { ...alpha, [k]: v };
    setAlpha(next);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(async () => {
      setErr(null);
      if (Object.values(next).every((x) => x === 0)) { onGlyphs(null); return; }
      try { onGlyphs((await api.editStyle(next, chars)).glyphs); } catch (e) { setErr((e as Error).message); }
    }, 120);
  }
  return (
    <div className="sliders">
      <span className="hint">Редактирование стиля (сдвиг вектора стиля вдоль направлений, найденных по обучающим шрифтам):</span>
      {SLIDERS.map(([k, label, lo, hi]) => (
        <label key={k}>{label}: {alpha[k] > 0 ? "+" : ""}{alpha[k].toFixed(1).replace(".", ",")}
          <input type="range" min={lo} max={hi} step={0.1} value={alpha[k]} onChange={(e) => change(k, +e.target.value)} />
        </label>
      ))}
      <button onClick={() => { setAlpha({ weight: 0, serif: 0, handwriting: 0 }); onGlyphs(null); }}>Сбросить</button>
      {err && <p className="error">{err}</p>}
    </div>
  );
}

function StyleMap({ onResult }: { onResult: (r: Result) => void }) {
  const [points, setPoints] = useState<StylePoint[]>([]);
  const [hover, setHover] = useState<StylePoint | null>(null);
  const [mark, setMark] = useState<[number, number] | null>(null);
  const [temp, setTemp] = useState(1);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const PAD = 4, S = 100 - 2 * PAD;
  useEffect(() => { api.styleMap().then(setPoints).catch((e) => setErr(e.message)); }, []);

  async function go<T>(fn: () => Promise<T>) {
    setBusy(true); setErr(null);
    try { return await fn(); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  }
  async function click(e: React.MouseEvent<SVGSVGElement>) {
    const r = svg.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width * 100 - PAD) / S, y = ((e.clientY - r.top) / r.height * 100 - PAD) / S;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    setMark([x, y]);
    const res = await go(() => api.fromMap(x, y));
    if (res) onResult({ glyphs: res.glyphs, source: "точка карты стилей", chars: LATIN + CYRILLIC,
      note: "Смесь стилей: " + res.mix.map((m) => `${m.name} ${Math.round(m.w * 100)}%`).join(", ") + "." });
  }
  async function random() {
    const seed = Math.floor(Math.random() * 1e9);
    const res = await go(() => api.random(seed, temp));
    if (res) onResult({ glyphs: res.glyphs, source: `случайный стиль ${seed}`, chars: LATIN + CYRILLIC,
      note: "Такого шрифта нет: вектор стиля взят из распределения стилей обучающих шрифтов." });
  }
  return (
    <section className="panel" id="style-map">
      <h2>Карта стилей</h2>
      <p className="hint">Каждая точка — тестовый шрифт, положение — его вектор стиля, сжатый до двух измерений (t-SNE). Похожие шрифты оказываются рядом, хотя категорий модель не знала. Щелчок по карте смешивает стили трёх ближайших шрифтов и рисует весь алфавит.</p>
      <div className="map-wrap">
        <svg ref={svg} className="style-map" viewBox="0 0 100 100" onClick={click} role="img" aria-label="Карта стилей тестовых шрифтов">
          {points.map((p) => (
            <circle key={p.id} cx={PAD + p.x * S} cy={PAD + p.y * S} r={hover?.id === p.id ? 1.8 : 1.2} fill={CAT_COLOR[p.category] ?? "#888"}
              onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}><title>{p.name}</title></circle>
          ))}
          {mark && <path d={`M${PAD + mark[0] * S - 2},${PAD + mark[1] * S}h4M${PAD + mark[0] * S},${PAD + mark[1] * S - 2}v4`} stroke="currentColor" strokeWidth={0.6} />}
        </svg>
        <div className="map-side">
          <ul className="legend">{Object.entries(CAT_COLOR).map(([k, c]) => <li key={k}><span style={{ background: c }} />{CATEGORY[k]}</li>)}</ul>
          <p className="hint">{hover ? `${hover.name} · ${CATEGORY[hover.category] ?? hover.category}` : "Наведите на точку, чтобы увидеть шрифт."}</p>
          <label>Разнообразие случайного стиля: {temp.toFixed(1).replace(".", ",")}
            <input type="range" min={0.3} max={1.5} step={0.1} value={temp} onChange={(e) => setTemp(+e.target.value)} />
          </label>
          <button className="primary" disabled={busy} onClick={random}>{busy ? "Генерация…" : "Придумать шрифт"}</button>
          {err && <p className="error">{err}</p>}
        </div>
      </div>
    </section>
  );
}

function Interpolation({ fonts }: { fonts: Font[] }) {
  const [a, setA] = useState<number | null>(null);
  const [b, setB] = useState<number | null>(null);
  const [chars, setChars] = useState("ШРЫФТ");
  const [grid, setGrid] = useState<Glyphs[] | null>(null);
  const [step, setStep] = useState(0);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (fonts.length > 1 && a === null) { setA(fonts[0].id); setB(fonts[Math.floor(fonts.length / 2)].id); }
  }, [fonts, a]);
  async function load() {
    if (a === null || b === null) return;
    setErr(null);
    try { const r = await api.interpolate(a, b, 9, chars); setGrid(r.grid); setStep(0); } catch (e) { setErr((e as Error).message); }
  }
  return (
    <section className="panel">
      <h2>Интерполяция между двумя шрифтами</h2>
      <div className="row">
        <select id="font-a" value={a ?? ""} onChange={(e) => setA(+e.target.value)}>{fonts.map((f) => <option key={f.id} value={f.id}>{f.name}</option>)}</select>
        <span>→</span>
        <select id="font-b" value={b ?? ""} onChange={(e) => setB(+e.target.value)}>{fonts.map((f) => <option key={f.id} value={f.id}>{f.name}</option>)}</select>
        <input id="interp-chars" value={chars} maxLength={12} onChange={(e) => setChars(e.target.value.toUpperCase())} />
        <button onClick={load}>Построить</button>
      </div>
      {err && <p className="error">{err}</p>}
      {grid && (
        <>
          <input id="interp-step" className="wide" type="range" min={0} max={grid.length - 1} value={step} onChange={(e) => setStep(+e.target.value)} />
          <div className="interp">{chars.split("").map((c, i) => grid[step][c] && <img key={i} src={png(grid[step][c])} alt={c} />)}</div>
          <p className="hint">Шаг {step + 1} из {grid.length}: доля второго шрифта {Math.round((step / (grid.length - 1)) * 100)}%</p>
        </>
      )}
    </section>
  );
}
