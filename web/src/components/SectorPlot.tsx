import { useMemo, useState } from "react";
import type { LightCurve } from "../api";
import { token, useTheme } from "../theme";
import Plot, { baseLayout, plotConfig } from "./Plot";

type Mark = { t0: number; duration_h: number; current?: boolean };

function bin(time: number[], flux: number[], widthD: number) {
  const bt: number[] = [];
  const bf: number[] = [];
  let start = time[0] ?? 0, st = 0, sf = 0, n = 0;
  for (let i = 0; i < time.length; i++) {
    if (time[i] - start >= widthD || (i > 0 && time[i] - time[i - 1] > widthD)) {
      if (n) { bt.push(st / n); bf.push(sf / n); }
      start = time[i]; st = sf = n = 0;
    }
    st += time[i]; sf += flux[i]; n++;
  }
  if (n) { bt.push(st / n); bf.push(sf / n); }
  return { bt, bf };
}

export default function SectorPlot({ lc, marks = [], height = 260, focus }: { lc: LightCurve; marks?: Mark[]; height?: number; focus?: Mark | null }) {
  const { dark } = useTheme();
  const [flat, setFlat] = useState(Boolean(lc.flat));
  const [binMin, setBinMin] = useState(30);
  const y = flat && lc.flat ? lc.flat : lc.flux;
  const fig = useMemo(() => {
    const L = baseLayout();
    const { bt, bf } = bin(lc.time, y, binMin / 1440);
    const shapes = [
      ...lc.gaps.map((g) => ({ type: "rect" as const, xref: "x" as const, yref: "paper" as const, x0: g.start, x1: g.end, y0: 0, y1: 1, fillcolor: token("faint", 0.12), line: { width: 0 }, layer: "below" as const })),
      ...marks.map((m) => ({ type: "rect" as const, xref: "x" as const, yref: "paper" as const, x0: m.t0 - m.duration_h / 48, x1: m.t0 + m.duration_h / 48, y0: 0, y1: 1, fillcolor: token("data", m.current ? 0.22 : 0.1), line: { width: 0 }, layer: "below" as const })),
    ];
    const range = focus ? [focus.t0 - Math.max(1, focus.duration_h / 6), focus.t0 + Math.max(1, focus.duration_h / 6)] : undefined;
    return {
      data: [
        { x: lc.time, y: y.map((v) => (v - 1) * 1e6), type: "scattergl" as const, mode: "markers" as const, marker: { size: 2.5, color: token("raw", 0.5) }, hovertemplate: "BTJD %{x:.4f}<br>%{y:.0f} ppm<extra></extra>" },
        { x: bt, y: bf.map((v) => (v - 1) * 1e6), type: "scattergl" as const, mode: "markers" as const, marker: { size: 4, color: token("data") }, hovertemplate: `BTJD %{x:.4f}<br>%{y:.0f} ppm<extra>${binMin}-min mean</extra>` },
      ],
      layout: {
        ...L,
        height,
        shapes,
        xaxis: { ...L.xaxis, title: { ...L.xaxis.title, text: "Time (BTJD = BJD − 2457000)" }, ...(range ? { range } : {}) },
        yaxis: { ...L.yaxis, title: { ...L.yaxis.title, text: "Brightness change (ppm)" } },
        uirevision: `${lc.tic_id}-${focus ? "f" : "a"}-${dark}`,
      },
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lc, y, binMin, marks, focus, height, dark]);
  return (
    <div>
      <div className="flex flex-wrap items-center gap-3 px-3 pt-2 text-xs text-muted">
        {lc.flat && (
          <div className="seg" role="group" aria-label="Light curve version">
            <button aria-pressed={!flat} onClick={() => setFlat(false)}>As observed</button>
            <button aria-pressed={flat} onClick={() => setFlat(true)}>Flattened</button>
          </div>
        )}
        <label className="flex items-center gap-1.5">
          Bin
          <select className="field py-0.5 text-xs" value={binMin} onChange={(e) => setBinMin(Number(e.target.value))}>
            {[10, 30, 60, 120].map((m) => <option key={m} value={m}>{m} min</option>)}
          </select>
        </label>
        <span className="ml-auto">
          {lc.author} · {lc.cadence_s / 60} min cadence · {lc.n_shown.toLocaleString()}
          {lc.n_shown < lc.n_points ? ` of ${lc.n_points.toLocaleString()}` : ""} points · drag to zoom, double-click to reset
        </span>
      </div>
      <Plot data={fig.data} layout={fig.layout} config={plotConfig} style={{ width: "100%" }} useResizeHandler />
    </div>
  );
}
