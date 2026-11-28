import { lazy, Suspense } from "react";
import type { PlotParams } from "react-plotly.js";
import { token } from "../theme";

// The chart library is about two thirds of SOLO's page code. Loading it only when a
// chart is first shown makes start-up and the chart-free pages quicker.
const PlotlyCore = lazy(() => import("./PlotlyCore"));

export default function Plot(props: PlotParams) {
  const h = (props.style as { height?: number | string } | undefined)?.height ?? (props.layout as { height?: number } | undefined)?.height ?? 300;
  return (
    <Suspense fallback={<div className="animate-pulse rounded bg-[rgb(var(--line))] opacity-30" style={{ height: h, width: "100%" }} />}>
      <PlotlyCore {...props} />
    </Suspense>
  );
}

export function baseLayout() {
  const grid = token("line");
  const ink = token("muted");
  const axis = { gridcolor: grid, zerolinecolor: grid, linecolor: grid, tickcolor: grid, ticks: "outside" as const, mirror: true, showline: true, tickfont: { family: "IBM Plex Mono, monospace", size: 11, color: ink }, title: { font: { size: 12, color: ink } } };
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: token("panel"),
    font: { family: "IBM Plex Sans, system-ui, sans-serif", color: ink, size: 12 },
    margin: { l: 70, r: 12, t: 8, b: 44 },
    showlegend: false,
    dragmode: "zoom" as const,
    hoverlabel: { bgcolor: token("panel"), bordercolor: grid, font: { family: "IBM Plex Mono, monospace", size: 11, color: token("ink") } },
    xaxis: axis,
    yaxis: { ...axis, exponentformat: "none" as const },
  };
}

export const plotConfig = {
  displaylogo: false,
  responsive: true,
  scrollZoom: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines", "hoverClosestGl2d", "hoverCompareCartesian"] as never[],
  toImageButtonOptions: { format: "png" as const, scale: 2 },
};
