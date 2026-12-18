import type { AxisDef, Legend } from "../api";

interface Props {
  value: string;
  axes: AxisDef[];
  legend: Legend | null;
  onChange: (v: string) => void;
}

const BASE_OPTIONS: { value: string; label: string }[] = [
  { value: "cluster", label: "Cụm" },
  { value: "source", label: "Nguồn" },
  { value: "app", label: "App" },
  { value: "metric:cpi", label: "CPI" },
  { value: "metric:ctr", label: "CTR" },
  { value: "metric:ipm", label: "IPM" },
  { value: "metric:spend", label: "Chi tiêu" },
  { value: "metric:installs", label: "Lượt cài" },
];

function fmt(n: number | undefined): string {
  if (n == null || !Number.isFinite(n)) return "—";
  const a = Math.abs(n);
  if (a !== 0 && (a < 0.01 || a >= 1e6)) return n.toExponential(2);
  return n.toLocaleString("vi-VN", { maximumFractionDigits: a < 10 ? 3 : 1 });
}

/** Chọn cách tô màu bản đồ và hiện chú giải. */
export default function ColorBy({ value, axes, legend, onChange }: Props) {
  return (
    <div className="colorby">
      <label className="field">
        <span>Tô màu theo</span>
        <select value={value} onChange={(e) => onChange(e.target.value)} aria-label="Tô màu bản đồ theo">
          <optgroup label="Nhóm">
            {BASE_OPTIONS.slice(0, 3).map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </optgroup>
          <optgroup label="Số liệu">
            {BASE_OPTIONS.slice(3).map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </optgroup>
          {axes.length > 0 && (
            <optgroup label="Trục">
              {axes.map((a) => (
                <option key={a.name} value={`axis:${a.name}`}>
                  {a.title}
                </option>
              ))}
            </optgroup>
          )}
        </select>
      </label>
      {legend && <LegendView legend={legend} />}
    </div>
  );
}

function LegendView({ legend }: { legend: Legend }) {
  const items = legend.items ?? [];
  if (legend.type === "continuous") {
    const stops = items.length > 1 ? items.map((i) => i.color).join(", ") : "#e0ecff, #1d4ed8";
    return (
      <div className="legend" aria-label={`Chú giải: ${legend.label}`}>
        <div className="legend-label">{legend.label}</div>
        <div className="legend-ramp" style={{ background: `linear-gradient(to right, ${stops})` }} />
        <div className="legend-range">
          <span>{fmt(legend.min)}</span>
          <span>{fmt(legend.max)}</span>
        </div>
      </div>
    );
  }
  return (
    <div className="legend" aria-label={`Chú giải: ${legend.label}`}>
      <div className="legend-label">{legend.label}</div>
      <ul className="legend-items">
        {items.map((i) => (
          <li key={String(i.value)}>
            <span className="swatch" style={{ background: i.color }} />
            {i.label}
          </li>
        ))}
      </ul>
    </div>
  );
}
