import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

type Mode = "system" | "light" | "dark";
const Ctx = createContext<{ mode: Mode; dark: boolean; setMode: (m: Mode) => void }>({ mode: "system", dark: false, setMode: () => {} });

function systemDark() {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches;
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<Mode>(() => {
    try {
      const t = localStorage.getItem("solo-theme");
      return t === "system" || t === "dark" ? t : "light";
    } catch {
      return "light";
    }
  });
  const [sys, setSys] = useState(systemDark());
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    const on = () => setSys(mq.matches);
    mq?.addEventListener("change", on);
    return () => mq?.removeEventListener("change", on);
  }, []);
  const setMode = (m: Mode) => {
    setModeState(m);
    try {
      localStorage.setItem("solo-theme", m);
    } catch {
      /* storage blocked: the choice lasts for this visit */
    }
  };
  useEffect(() => {
    if (mode === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = mode;
  }, [mode]);
  const dark = mode === "dark" || (mode === "system" && sys);
  return <Ctx.Provider value={{ mode, dark, setMode }}>{children}</Ctx.Provider>;
}

export const useTheme = () => useContext(Ctx);

/** Read a colour token (e.g. "data") as an rgb() string, for charts. */
export function token(name: string, alpha = 1): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
  return alpha === 1 ? `rgb(${v.replace(/ /g, ",")})` : `rgba(${v.replace(/ /g, ",")},${alpha})`;
}
