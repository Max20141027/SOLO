import { BrowserRouter, MemoryRouter, Navigate, Route, Routes, useParams } from "react-router-dom";
import { PREVIEW } from "./preview";
import { ThemeProvider } from "./theme";
import { Shell } from "./components/Shell";
import Runs from "./pages/Runs";
import Dips from "./pages/Dips";
import Dip from "./pages/Dip";
import Viewer from "./pages/Viewer";
import Log from "./pages/Log";
import Search from "./pages/Search";
import Computer from "./pages/Computer";
import Settings from "./pages/Settings";
import Changelog from "./pages/Changelog";
import Downloads from "./pages/Downloads";
import Cite from "./pages/Cite";
import Report from "./pages/Report";
import Models from "./pages/Models";
import Tests from "./pages/Tests";

function OldDipLink() {
  const { runId = "", eventId = "" } = useParams();
  return <Navigate replace to={`/runs/${encodeURIComponent(runId)}/dip/${encodeURIComponent(eventId)}`} />;
}

export default function App() {
  const Router = PREVIEW ? MemoryRouter : BrowserRouter;
  return (
    <ThemeProvider>
      <Router>
        <Routes>
          <Route element={<Shell />}>
            <Route index element={<Runs />} />
            <Route path="runs/:runId" element={<Dips />} />
            <Route path="runs/:runId/dip/:eventId" element={<Dip />} />
            <Route path="runs/:runId/models" element={<Models />} />
            <Route path="tests" element={<Tests />} />
            <Route path="runs/:runId/c/:eventId" element={<OldDipLink />} />
            <Route path="viewer" element={<Viewer />} />
            <Route path="log" element={<Log />} />
            <Route path="search" element={<Search />} />
            <Route path="computer" element={<Computer />} />
            <Route path="settings" element={<Settings />} />
            <Route path="changelog" element={<Changelog />} />
            <Route path="whats-new" element={<Navigate replace to="/changelog" />} />
            <Route path="downloads" element={<Downloads />} />
            <Route path="cite" element={<Cite />} />
            <Route path="report" element={<Report />} />
            <Route path="*" element={<p className="text-muted">There's no page here.</p>} />
          </Route>
        </Routes>
      </Router>
    </ThemeProvider>
  );
}
