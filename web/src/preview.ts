// Preview mode: a single self-contained page with made-up data baked in, used to
// show the app without running the server. Built with `npm run build:preview`.
export const PREVIEW = import.meta.env.VITE_PREVIEW === "1";

type Data = Record<string, unknown>;

export function installPreviewApi() {
  const data = (window as unknown as { __SOLO_DATA__: Data }).__SOLO_DATA__ ?? {};
  const log = [...((data["/api/log"] as unknown[]) ?? [])];
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const realFetch = window.fetch.bind(window);
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.pathname + input.search : input.url;
    if (!url.startsWith("/api/")) return realFetch(input, init);
    if (url === "/api/log") {
      if (init?.method === "POST") {
        const body = JSON.parse(String(init.body ?? "{}"));
        const words = ["", "ruled out", "weak", "real dip, much unknown", "strong", "confirmed planet"];
        const message = body.kind === "rating"
          ? `Rated ${body.event_id} ${body.rating}/5 (${words[body.rating]}).${body.message ? " " + body.message : ""}`
          : body.message;
        const payload = body.kind === "rating" ? { event_id: body.event_id, rating: body.rating } : body.event_id ? { event_id: body.event_id } : {};
        const entry = { ts: new Date().toISOString().replace(/\.\d+Z$/, "Z"), actor: "user", kind: body.kind ?? "note", message, run_id: body.run_id ?? null, payload };
        log.push(entry);
        return json(entry, 201);
      }
      return json(log);
    }
    const ratings = url.match(/^\/api\/runs\/([^/]+)\/ratings$/);
    if (ratings) {
      const out: Record<string, { rating: number; ts: string }> = {};
      for (const e of log as { kind: string; run_id: string | null; ts: string; payload?: { event_id?: string; rating?: number } }[])
        if (e.kind === "rating" && e.run_id === decodeURIComponent(ratings[1]) && e.payload?.event_id && e.payload.rating)
          out[e.payload.event_id] = { rating: e.payload.rating, ts: e.ts };
      return json(out);
    }
    const key = url.replace(/&max_points=\d+/, "");
    return key in data ? json(data[key]) : json({ detail: "not in this preview" }, 404);
  };
}
