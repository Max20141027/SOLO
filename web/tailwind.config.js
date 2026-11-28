/** @type {import('tailwindcss').Config} */
const v = (name) => `rgb(var(--${name}) / <alpha-value>)`;
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: ["selector", '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: {
        bg: v("bg"),
        panel: v("panel"),
        raised: v("raised"),
        line: v("line"),
        ink: v("ink"),
        muted: v("muted"),
        faint: v("faint"),
        accent: v("accent"),
        good: v("good"),
        warn: v("warn"),
        bad: v("bad"),
        info: v("info"),
        data: v("data"),
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "Menlo", "Consolas", "monospace"],
      },
      fontSize: { "2xs": ["11px", "14px"], xs: ["12px", "16px"], sm: ["13px", "18px"], base: ["14px", "20px"] },
      borderRadius: { DEFAULT: "3px", sm: "2px", md: "3px", lg: "4px" },
    },
  },
  plugins: [],
};
