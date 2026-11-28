import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";
import { PREVIEW, installPreviewApi } from "./preview";

if (PREVIEW) installPreviewApi();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// Fetch the chart library quietly once the first page is up, so the first chart is quick too.
const warm = () => void import("./components/PlotlyCore").catch(() => {});
const idle = (window as unknown as { requestIdleCallback?: (cb: () => void) => void }).requestIdleCallback;
if (idle) idle(warm);
else setTimeout(warm, 1500);
