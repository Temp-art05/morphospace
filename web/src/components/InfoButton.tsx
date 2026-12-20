import { useEffect, useId, useRef, useState } from "react";
import { fetchCycle, fetchHelp, type CycleStep, type HelpEntry } from "../api";
import CycleDiagram from "./CycleDiagram";
import Icon from "./Icon";

interface Props {
  id: string;
  label?: string;
}

/** Nút ⓘ tròn: bấm để xem tính năng làm gì, vào/ra, và nằm ở bước nào trong chu trình. */
export default function InfoButton({ id, label }: Props) {
  const [open, setOpen] = useState(false);
  const [help, setHelp] = useState<HelpEntry | null>(null);
  const [steps, setSteps] = useState<CycleStep[]>([]);
  const [error, setError] = useState<string | null>(null);
  const wrapRef = useRef<HTMLSpanElement>(null);
  const popId = useId();

  useEffect(() => {
    if (!open) return;
    let alive = true;
    setError(null);
    Promise.all([fetchHelp(id), fetchCycle().catch(() => ({ steps: [] as CycleStep[] }))])
      .then(([h, c]) => {
        if (!alive) return;
        setHelp(h);
        setSteps(c.steps);
      })
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, [open, id]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const stepTitle = (key: string | null) => {
    if (!key) return null;
    return steps.find((s) => s.key === key)?.title ?? key;
  };

  return (
    <span className="info-wrap" ref={wrapRef}>
      <button
        type="button"
        className="info-btn"
        aria-label={`Giải thích: ${label ?? id}`}
        aria-expanded={open}
        aria-controls={open ? popId : undefined}
        onClick={() => setOpen((o) => !o)}
      >
        <Icon name="info" size={16} />
      </button>
      {open && (
        <div className="info-pop" id={popId} role="dialog" aria-label={help?.title ?? "Giải thích"}>
          {error && <p className="muted">Không tải được giải thích: {error}</p>}
          {!error && !help && <p className="muted">Đang tải…</p>}
          {help && (
            <>
              <div className="info-head">
                <strong>{help.title}</strong>
                <button type="button" className="icon-btn" aria-label="Đóng giải thích" onClick={() => setOpen(false)}>
                  <Icon name="close" size={16} />
                </button>
              </div>
              <p>{help.summary}</p>
              <div className="info-io">
                {help.inputs.length > 0 && (
                  <div>
                    <h4>Đầu vào</h4>
                    <ul>
                      {help.inputs.map((x) => (
                        <li key={x}>{x}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {help.outputs.length > 0 && (
                  <div>
                    <h4>Đầu ra</h4>
                    <ul>
                      {help.outputs.map((x) => (
                        <li key={x}>{x}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
              <h4>Vị trí trong chu trình (bước {help.cycle_step})</h4>
              <CycleDiagram steps={steps} current={help.cycle_step} />
              <p className="info-nav">
                {help.prev && <span>← Bước trước: {stepTitle(help.prev)}</span>}
                {help.next && <span>Bước sau: {stepTitle(help.next)} →</span>}
              </p>
              {help.cli.length > 0 && (
                <>
                  <h4>Lệnh CLI</h4>
                  <ul className="info-cli">
                    {help.cli.map((c) => (
                      <li key={c}>
                        <code>{c}</code>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </>
          )}
        </div>
      )}
    </span>
  );
}
