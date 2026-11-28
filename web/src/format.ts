export const dash = "–";

export function fmt(v: unknown, digits = 2): string {
  if (v === null || v === undefined || v === "") return dash;
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return dash;
    return Number.isInteger(v) && digits <= 2 ? v.toLocaleString("en-US") : v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  return String(v);
}

// TESS time (BTJD) = BJD − 2457000. Shown as UTC for reading only (ignores the light-travel correction, < 8.5 min).
export function btjdToUtc(btjd: number): string {
  const ms = (btjd + 2457000 - 2440587.5) * 86400000;
  const d = new Date(ms);
  return d.toISOString().slice(0, 16).replace("T", " ");
}

export const EARTH_PER_SUN = 109.08;
export const JUPITER_PER_SUN = 9.731;

export function planetRadius(depthPpm?: number | null, rStar?: unknown) {
  if (!depthPpm || depthPpm <= 0 || typeof rStar !== "number" || !Number.isFinite(rStar)) return null;
  const rSun = Math.sqrt(depthPpm * 1e-6) * rStar;
  return { earth: rSun * EARTH_PER_SUN, jupiter: rSun * JUPITER_PER_SUN };
}

export function sizeParts(r: { earth: number; jupiter: number } | null): [string, string] | null {
  if (!r) return null;
  return r.earth >= 6 ? [r.jupiter.toFixed(2), "R_J"] : [r.earth.toFixed(1), "R_E"];
}

export type Verdict = "survivor" | "rejected" | "known" | null | undefined;
export const VERDICT_TEXT: Record<string, string> = { survivor: "Passed", rejected: "Rejected", known: "Known object" };
