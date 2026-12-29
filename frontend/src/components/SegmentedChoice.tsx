import type { DhMode } from "../lib/types";

export interface ChoiceOption<T extends string> {
  id: T;
  label: string;
  detail: string;
}

interface SegmentedChoiceProps<T extends string> {
  name: string;
  legend: string;
  options: ChoiceOption<T>[];
  value: T;
  onChange: (value: T) => void;
}

/** Radio group drawn as a segmented control; each option carries a one-line explanation. */
export function SegmentedChoice<T extends string>({ name, legend, options, value, onChange }: SegmentedChoiceProps<T>) {
  return (
    <fieldset>
      <legend className="text-[13px] text-muted">{legend}</legend>
      <div
        className="mt-1 grid gap-1 rounded-lg border border-line p-1"
        style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}
      >
        {options.map((option) => (
          <label
            key={option.id}
            className={`cursor-pointer rounded-md px-2 py-1.5 text-[13px] transition-colors has-[:focus-visible]:outline has-[:focus-visible]:outline-2 ${
              value === option.id ? "bg-raised text-ink" : "text-muted hover:text-ink"
            }`}
          >
            <input type="radio" name={name} value={option.id} checked={value === option.id}
                   onChange={() => onChange(option.id)} className="sr-only" />
            <span className="block font-medium">{option.label}</span>
            <span className="block text-[11.5px] text-muted">{option.detail}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export const DH_MODE_OPTIONS: ChoiceOption<DhMode>[] = [
  { id: "direct", label: "Direct", detail: "Low-temperature network, 30 °C return" },
  { id: "booster", label: "Booster", detail: "Heat pump into a 70 °C network" },
];
