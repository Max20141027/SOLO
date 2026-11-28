import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Answers already fetched in this window, newest last. Coming back to a page shows
 * the last answer straight away while a fresh one loads, instead of a blank page.
 */
const KEPT = new Map<string, unknown>();
const KEEP_MAX = 40;

function keep(key: string, value: unknown) {
  KEPT.delete(key);
  KEPT.set(key, value);
  while (KEPT.size > KEEP_MAX) KEPT.delete(KEPT.keys().next().value as string);
}

function keyOf(load: () => unknown, deps: unknown[]): string {
  let d: string;
  try {
    d = JSON.stringify(deps);
  } catch {
    d = String(deps.length);
  }
  return `${load.toString()}|${d}`;
}

/** Forget kept answers (after a change that makes them wrong everywhere). */
export function forgetKept() {
  KEPT.clear();
}

export function useLoad<T>(load: () => Promise<T>, deps: unknown[]) {
  const key = keyOf(load, deps);
  const [data, setDataRaw] = useState<T | null>(() => (KEPT.has(key) ? (KEPT.get(key) as T) : null));
  const [dataKey, setDataKey] = useState<string | null>(() => (KEPT.has(key) ? key : null));
  const [error, setError] = useState<string | null>(null);
  const [fetching, setFetching] = useState(true);
  const [tick, setTick] = useState(0);
  const keyRef = useRef(key);
  keyRef.current = key;
  useEffect(() => {
    let live = true;
    if (KEPT.has(key)) {
      setDataRaw(KEPT.get(key) as T);
      setDataKey(key);
    }
    setFetching(true);
    setError(null);
    load()
      .then((d) => {
        keep(key, d);
        if (live) {
          setDataRaw(d);
          setDataKey(key);
        }
      })
      .catch((e: Error) => live && setError(e.message))
      .finally(() => live && setFetching(false));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  const setData = useCallback((v: T | null | ((prev: T | null) => T | null)) => {
    setDataRaw((prev) => {
      const next = typeof v === "function" ? (v as (p: T | null) => T | null)(prev) : v;
      if (next === null) KEPT.delete(keyRef.current);
      else keep(keyRef.current, next);
      return next;
    });
  }, []);
  // "loading" means there is nothing to show yet for what was asked. A refresh of
  // something already on screen happens quietly, so pages don't flash empty.
  const loading = fetching && dataKey !== key;
  return { data, error, loading, refreshing: fetching, reload, setData };
}

/** Keyboard shortcuts that stay quiet while the user is typing. */
export function useKeys(map: Record<string, (e: KeyboardEvent) => void>, deps: unknown[]) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const fn = map[e.key];
      if (fn) {
        e.preventDefault();
        fn(e);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
