import { useMemo } from "react";
import type { Cutout } from "../api";
import { useTheme, token } from "../theme";
import Plot, { baseLayout, plotConfig } from "./Plot";

/** Trapezoid with the dip's measured depth, length and edge fraction. */
export function model(h: number, durH: number, depthPpm: number, ingressFrac = 0.1): number {
  const half = durH / 2;
  const edge = Math.max(1e-3, ingressFrac * durH);
  const a = Math.abs(h);
  if (a >= half) return 1;
  if (a <= half - edge) return 1 - depthPpm * 1e-6;
  return 1 - depthPpm * 1e-6 * ((half - a) / edge);
}

export default function DipPlot({ cut, ingressFrac, height = 400 }: { cut: Cutout; ingressFrac?: number; height?: number }) {
  const { dark } = useTheme();
  const fig = useMemo(() => {
    const L = baseLayout();
    const mh: number[] = [];
    const mf: number[] = [];
    const n = 400;
    for (let i = 0; i <= n; i++) {
      const h = -cut.window_h + (2 * cut.window_h * i) / n;
      mh.push(h);
      mf.push(model(h, cut.duration_h, cut.depth_ppm, ingressFrac));
    }
    const resid = cut.bin_flux.map((f, i) => (f - model(cut.bin_hours[i], cut.duration_h, cut.depth_ppm, ingressFrac)) * 1e6);
    const ppm = (f: number) => (f - 1) * 1e6;
    const half = cut.duration_h / 2;
    const span = { type: "rect" as const, xref: "x" as const, yref: "paper" as const, x0: -half, x1: half, y0: 0, y1: 1, fillcolor: token("data", 0.06), line: { width: 0 }, layer: "below" as const };
    return {
      data: [
        { x: cut.hours, y: cut.flux.map(ppm), type: "scattergl" as const, mode: "markers" as const, marker: { size: 3, color: token("raw", 0.55) }, hovertemplate: "%{x:.2f} h<br>%{y:.0f} ppm<extra>2-min point</extra>", xaxis: "x", yaxis: "y" },
        { x: cut.bin_hours, y: cut.bin_flux.map(ppm), error_y: { type: "data" as const, array: cut.bin_err.map((e) => e * 1e6), color: token("data", 0.6), thickness: 1, width: 0 }, type: "scatter" as const, mode: "markers" as const, marker: { size: 5, color: token("data") }, hovertemplate: "%{x:.2f} h<br>%{y:.0f} ± %{error_y.array:.0f} ppm<extra>binned</extra>", xaxis: "x", yaxis: "y" },
        { x: mh, y: mf.map(ppm), type: "scatter" as const, mode: "lines" as const, line: { color: token("ink", 0.8), width: 1.5 }, hoverinfo: "skip" as const, xaxis: "x", yaxis: "y" },
        { x: cut.bin_hours, y: resid, type: "scatter" as const, mode: "markers" as const, marker: { size: 4, color: token("data") }, hovertemplate: "%{x:.2f} h<br>%{y:.0f} ppm<extra>left over</extra>", xaxis: "x", yaxis: "y2" },
      ],
      layout: {
        ...L,
        height,
        grid: { rows: 2, columns: 1, roworder: "top to bottom" as const },
        xaxis: { ...L.xaxis, title: { ...L.xaxis.title, text: "Hours from the middle of the dip" }, range: [-cut.window_h, cut.window_h], anchor: "y2" as const },
        yaxis: { ...L.yaxis, domain: [0.3, 1], title: { ...L.yaxis.title, text: "Brightness change (ppm)" } },
        yaxis2: { ...L.yaxis, domain: [0, 0.24], title: { ...L.yaxis.title, text: "Left over" }, zeroline: true, zerolinecolor: token("faint") },
        shapes: [span],
        uirevision: cut.event_id + String(dark),
      },
    };
    // dark is a dependency so colours follow the theme
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cut, ingressFrac, height, dark]);
  return <Plot data={fig.data} layout={fig.layout} config={plotConfig} style={{ width: "100%" }} useResizeHandler />;
}
