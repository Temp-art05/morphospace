import { useEffect, useMemo, useState } from "react";
import { fetchDecideAlerts, type Alert, type AlertSeverity, type AlertsResponse } from "../api";
import InfoButton from "./InfoButton";

const SEVERITIES: AlertSeverity[] = ["critical", "high", "medium", "low"];
const SEV_LABEL: Record<AlertSeverity, string> = {
  critical: "Nghiêm trọng",
  high: "Cao",
  medium: "Vừa",
  low: "Thấp",
};
function AlertItem({ a }: { a: Alert }) {
  const where = [a.app_id, a.network, a.geo].filter(Boolean).join(" · ");
  return (
    <li className={`alert-item sev-${a.severity}`}>
      <div className="alert-msg">{a.message}</div>
      <div className="alert-meta muted small">
        {a.subject && <span>{a.subject}</span>}
        {where && <span>{where}</span>}
        {a.day && <span>Ngày {a.day}</span>}
        {a.seen_count != null && a.seen_count > 1 && <span>Lặp {a.seen_count} lần</span>}
      </div>
      {a.playbook && (
        <details className="filters" style={{ margin: "4px 0 0" }}>
          <summary className="small">Nên làm gì</summary>
          <div className="small" style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>
            {a.playbook}
          </div>
        </details>
      )}
    </li>
  );
}

/** Cảnh báo hằng ngày: xếp theo mức, mỗi cảnh báo có playbook mở rộng. */
export default function AlertsPage() {
  const [data, setData] = useState<AlertsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [only, setOnly] = useState<AlertSeverity | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    fetchDecideAlerts("open", null, ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
  }, [reload]);

  const grouped = useMemo(() => {
    const items = data?.items ?? [];
    return SEVERITIES.map((s) => ({ sev: s, items: items.filter((a) => a.severity === s) })).filter(
      (g) => g.items.length > 0 && (only === null || g.sev === only),
    );
  }, [data, only]);

  return (
    <section className="panel" aria-label="Cảnh báo">
      <header className="panel-head">
        <h2>Cảnh báo</h2>
        <InfoButton id="ua.daily" label="Cảnh báo hằng ngày" />
        {data && data.items.length > 0 && (
          <span className="sev-chips">
            {SEVERITIES.map((s) => {
              const n = data.counts[s] ?? data.items.filter((a) => a.severity === s).length;
              return (
                <button
                  key={s}
                  type="button"
                  className={`chip small sev-${s}${only === s ? " active" : ""}`}
                  onClick={() => setOnly(only === s ? null : s)}
                  aria-pressed={only === s}
                  disabled={n === 0}
                >
                  {SEV_LABEL[s]}: {n}
                </button>
              );
            })}
          </span>
        )}
      </header>

      {error ? (
        <div className="banner error" role="alert">
          <span>Không tải được cảnh báo: {error}</span>
          <button type="button" onClick={() => setReload((n) => n + 1)}>
            Thử lại
          </button>
        </div>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.items.length === 0 ? (
        <div className="banner hint">
          Không có cảnh báo đang mở.
          {data.hint && <div className="hint-cmd">{data.hint}</div>}
        </div>
      ) : (
        grouped.map((g) => (
          <div key={g.sev} className="dyn-block">
            <h3 className={`sev-title sev-${g.sev}`}>
              {SEV_LABEL[g.sev]} ({g.items.length})
            </h3>
            <ul className="card-list">
              {g.items.map((a) => (
                <AlertItem key={a.alert_key} a={a} />
              ))}
            </ul>
          </div>
        ))
      )}
    </section>
  );
}
