import type { ModelChoice } from "../api";

/** Pick the planet model for one run, with a plain description of each model. */
export function ModelPicker({ choices, value, onChange, name, disabled, compact }: {
  choices: ModelChoice[];
  value: string;
  onChange: (id: string) => void;
  name: string;
  disabled?: boolean;
  /** In a narrow form: the details of a model show only while it is the picked one. */
  compact?: boolean;
}) {
  return (
    <div role="radiogroup" aria-label="Planet model" className="space-y-2">
      {choices.map((c) => {
        const on = c.id === value;
        const off = disabled || !c.ready;
        return (
          <label key={c.id} className={`block rounded border bg-panel p-2.5 ${on ? "border-accent" : "border-line"} ${off ? "" : "cursor-pointer"}`}>
            <div className="flex items-start gap-2.5">
              <input type="radio" name={name} className="mt-1 accent-accent" checked={on} disabled={off} onChange={() => onChange(c.id)} />
              <div className="min-w-0">
                <div className="flex flex-wrap items-baseline gap-x-2">
                  <span className="text-sm font-semibold text-ink">{c.name}</span>
                  <span className="text-xs text-faint">reads <span className="num">{c.n_inputs}</span> numbers per dip</span>
                </div>
                {c.about && <p className="mt-1 text-sm text-ink">{c.about}</p>}
                {c.facts.length > 0 && (!compact || on) && (
                  <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm text-muted">
                    {c.facts.map((f) => <li key={f}>{f}</li>)}
                  </ul>
                )}
                {!c.ready && <p className="mt-1 text-sm text-warn">Its file is missing from the models folder, so it can't be picked.</p>}
              </div>
            </div>
          </label>
        );
      })}
    </div>
  );
}
