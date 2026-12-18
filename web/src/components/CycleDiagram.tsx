import type { CycleStep } from "../api";

interface Props {
  steps: CycleStep[];
  current: number;
}

/** Sơ đồ chu trình 10 bước, tô sáng bước hiện tại. */
export default function CycleDiagram({ steps, current }: Props) {
  if (steps.length === 0) return null;
  return (
    <ol className="cycle" aria-label="Chu trình làm việc">
      {steps.map((s) => {
        const active = s.step === current;
        return (
          <li
            key={s.key}
            className={active ? "cycle-step active" : "cycle-step"}
            aria-current={active ? "step" : undefined}
            title={s.title}
          >
            <span className="cycle-num">{s.step}</span>
            <span className="cycle-title">{s.title}</span>
          </li>
        );
      })}
      <li className="cycle-loop" aria-hidden="true">
        ↺ quay về bước 1
      </li>
    </ol>
  );
}
