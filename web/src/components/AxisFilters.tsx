import type { AxisDef, AxisRange } from "../api";

interface Props {
  axes: AxisDef[];
  ranges: Record<string, [number, number]>;
  onChange: (name: string, range: [number, number]) => void;
  onReset: () => void;
}

export function activeFilters(ranges: Record<string, [number, number]>): AxisRange[] {
  return Object.entries(ranges)
    .filter(([, [lo, hi]]) => lo > 0 || hi < 1)
    .map(([name, [lo, hi]]) => ({ name, lo, hi }));
}

const clamp = (v: number) => Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0));

/** Lọc bản đồ theo khoảng 0–1 của từng trục. */
export default function AxisFilters({ axes, ranges, onChange, onReset }: Props) {
  if (axes.length === 0) return <p className="muted">Chưa có trục nào.</p>;
  const nActive = activeFilters(ranges).length;
  return (
    <div className="axis-filters">
      {axes.map((a) => {
        const [lo, hi] = ranges[a.name] ?? [0, 1];
        const active = lo > 0 || hi < 1;
        return (
          <fieldset key={a.name} className={active ? "axis-row active" : "axis-row"}>
            <legend>{a.title}</legend>
            <div className="axis-inputs">
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={lo}
                aria-label={`${a.title}: cận dưới`}
                onChange={(e) => {
                  const v = clamp(parseFloat(e.target.value));
                  onChange(a.name, [Math.min(v, hi), hi]);
                }}
              />
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={hi}
                aria-label={`${a.title}: cận trên`}
                onChange={(e) => {
                  const v = clamp(parseFloat(e.target.value));
                  onChange(a.name, [lo, Math.max(v, lo)]);
                }}
              />
              <span className="axis-val">
                {lo.toFixed(2)}–{hi.toFixed(2)}
              </span>
            </div>
          </fieldset>
        );
      })}
      {nActive > 0 && (
        <button type="button" onClick={onReset} aria-label="Bỏ mọi bộ lọc trục">
          Bỏ lọc ({nActive})
        </button>
      )}
    </div>
  );
}
