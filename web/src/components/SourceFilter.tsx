import InfoButton from "./InfoButton";

interface Props {
  value: string | null; // null = tất cả
  onChange: (v: string | null) => void;
}

const OPTIONS: { value: string | null; label: string }[] = [
  { value: null, label: "Tất cả" },
  { value: "own", label: "Của mình" },
  { value: "competitor", label: "Đối thủ" },
];

/** Lọc điểm trên bản đồ theo nguồn creative (gọi /api/points?source=). */
export default function SourceFilter({ value, onChange }: Props) {
  return (
    <div className="source-filter" role="group" aria-label="Lọc theo nguồn creative">
      <span className="field-label">Nguồn</span>
      {OPTIONS.map((o) => (
        <button
          key={o.label}
          type="button"
          className={value === o.value ? "chip active" : "chip"}
          aria-pressed={value === o.value}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
      <InfoButton id="competitor.filter" label="Lọc theo nguồn" />
    </div>
  );
}
