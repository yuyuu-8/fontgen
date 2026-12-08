// Клиент API (см. server/app.py). Все глифы — PNG в base64, чёрный штрих на белом.

export type Font = { id: number; name: string; category: string; has_cyrillic: boolean; preview: string };
export type Target = "latin" | "cyrillic" | "all";
export type Glyphs = Record<string, string>;

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(typeof detail.detail === "string" ? detail.detail : `Ошибка сервера ${r.status}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  fonts: async (): Promise<Font[]> => {
    const r = await fetch("/api/fonts");
    if (!r.ok) throw new Error(`Не удалось загрузить список шрифтов (${r.status})`);
    return r.json();
  },
  fromFont: (font_id: number, refs: string, target: Target) =>
    post<{ glyphs: Glyphs; real: Record<string, string | null>; refs: string }>("/api/generate/from-font", { font_id, refs, target }),
  fromImages: (images: { char: string; data: string }[], target: Target) =>
    post<{ glyphs: Glyphs; preprocessed: Glyphs }>("/api/generate/from-images", { images, target }),
  interpolate: (font_a: number, font_b: number, steps: number, chars: string) =>
    post<{ steps: number[]; chars: string; grid: Glyphs[] }>("/api/interpolate", { font_a, font_b, steps, chars }),
  renderText: (glyphs: Glyphs, text: string) => post<{ png: string }>("/api/render-text", { glyphs, text }),
  zip: async (glyphs: Glyphs): Promise<Blob> => {
    const r = await fetch("/api/zip", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ glyphs }) });
    if (!r.ok) throw new Error("Не удалось собрать архив");
    return r.blob();
  },
};

export const png = (b64: string) => `data:image/png;base64,${b64}`;
