import Plotly from "plotly.js-gl2d-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";

/** The chart library itself. It is big, so it is loaded only when a chart is on screen. */
const PlotlyCore = createPlotlyComponent(Plotly);
export default PlotlyCore;
