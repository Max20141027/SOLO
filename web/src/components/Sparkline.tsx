import { useEffect, useRef, useState } from "react";
import { api, type Cutout } from "../api";

const cache = new Map<string, Promise<Cutout | null>>();
function load(run: string, ev: string) {
  const key = run + "/" + ev;
  if (!cache.has(key)) cache.set(key, api.cutout(run, ev).catch(() => null));
  return cache.get(key)!;
}

/** A tiny picture of the dip: binned points, drawn only once the row scrolls into view. */
export default function Sparkline({ runId, eventId, width = 96, height = 28 }: { runId: string; eventId: string; width?: number; height?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [cut, setCut] = useState<Cutout | null | undefined>(undefined);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let live = true;
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        load(runId, eventId).then((c) => live && setCut(c));
      }
    }, { rootMargin: "200px" });
    io.observe(el);
    return () => { live = false; io.disconnect(); };
  }, [runId, eventId]);
  let body = null;
  if (cut && cut.bin_hours.length > 2) {
    const xs = cut.bin_hours, ys = cut.bin_flux;
    const lo = Math.min(...ys), hi = Math.max(...ys);
    const pad = (hi - lo) * 0.1 || 1e-4;
    const sx = (x: number) => ((x + cut.window_h) / (2 * cut.window_h)) * (width - 4) + 2;
    const sy = (y: number) => (1 - (y - (lo - pad)) / (hi - lo + 2 * pad)) * (height - 4) + 2;
    const half = cut.duration_h / 2;
    body = (
      <>
        <rect x={sx(-half)} y={0} width={Math.max(1, sx(half) - sx(-half))} height={height} className="fill-data/10" />
        <polyline pathLength={1} className="anim-draw fill-none stroke-data" points={xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(" ")} strokeWidth={1.3} strokeLinejoin="round" />
      </>
    );
  }
  return (
    <span ref={ref} className="inline-block align-middle" style={{ width, height }}>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Dip thumbnail">
        {cut === undefined && <rect width={width} height={height} className="fill-raised" />}
        {cut === null && <text x={width / 2} y={height / 2 + 4} textAnchor="middle" className="fill-faint text-2xs">no data</text>}
        {body}
      </svg>
    </span>
  );
}
