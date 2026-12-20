import { useEffect, useMemo, useState } from "react";
import { fetchDecideBoard, postDecision, type BoardResponse, type Rec, type RecGroup, type Verdict } from "../api";
import InfoButton from "./InfoButton";

const GROUP_LABEL: Record<RecGroup, string> = {
  creative: "Creative",
  budget: "Ngân sách",
  geo: "Geo",
  stage: "Giai đoạn",
  experiment: "Thí nghiệm",
};
const GROUP_ORDER: RecGroup[] = ["creative", "budget", "geo", "stage", "experiment"];

const STATUS_LABEL: Record<string, string> = {
  open: "Chờ quyết",
  accepted: "Đã chấp nhận",
  rejected: "Đã bỏ",
  modified: "Đã sửa",
  expired: "Hết hạn",
};

const VERDICT_LABEL: Record<Verdict, string> = { accept: "Chấp nhận", reject: "Bỏ", modify: "Sửa" };

function fmtNum(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const abs = Math.abs(v);
  return v.toLocaleString("vi-VN", { maximumFractionDigits: abs >= 100 ? 0 : abs >= 1 ? 1 : 3 });
}

function fmtSigned(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${v > 0 ? "+" : ""}${fmtNum(v)}`;
}

function impactText(r: Rec): string | null {
  const e = r.expected_impact;
  if (!e || e.delta == null) return null;
  const unit = e.unit ? ` ${e.unit}` : "";
  const ci = e.lo != null && e.hi != null ? ` (${fmtSigned(e.lo)} – ${fmtSigned(e.hi)})` : "";
  const metric = e.metric ? `${e.metric} ` : "";
  return `${metric}${fmtSigned(e.delta)}${unit}${ci}`;
}

function EvidenceBadge({ r }: { r: Rec }) {
  const exp = r.evidence === "experimental";
  return (
    <span
      className={`dyn-badge${exp ? " cooling" : ""}`}
      title={r.evidence_note ?? (exp ? "Đã có kết quả A/B" : "Chỉ là tương quan, cần A/B để kết luận (D-5)")}
    >
      {exp ? "đã qua thí nghiệm" : "tương quan"}
    </span>
  );
}

function DecisionForm({
  rec,
  verdict,
  onDone,
  onCancel,
}: {
  rec: Rec;
  verdict: Verdict;
  onDone: () => void;
  onCancel: () => void;
}) {
  const [action, setAction] = useState(verdict === "reject" ? "" : rec.action);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await postDecision({
        recommendation_id: rec.id,
        verdict,
        action: action.trim() || (verdict === "reject" ? "bỏ qua" : rec.action),
        note: note.trim() || undefined,
      });
      onDone();
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };

  return (
    <form
      onSubmit={submit}
      style={{
        marginTop: 8,
        padding: 8,
        border: "1px solid var(--border)",
        borderRadius: 8,
        background: "var(--bg)",
        display: "flex",
        flexDirection: "column",
        gap: 6,
      }}
    >
      <div className="panel-head" style={{ marginBottom: 0 }}>
        <strong className="small">{VERDICT_LABEL[verdict]} gợi ý</strong>
        <InfoButton id="ua.decide" label="Ghi quyết định" />
      </div>
      <label className="small" style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        {verdict === "modify" ? "Hành động bạn sẽ làm thay" : verdict === "reject" ? "Lý do / hành động (tuỳ chọn)" : "Hành động"}
        <input value={action} onChange={(e) => setAction(e.target.value)} required={verdict === "modify"} />
      </label>
      <label className="small" style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        Ghi chú
        <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="tuỳ chọn" />
      </label>
      {error && <p className="error-text small" style={{ margin: 0 }}>Không ghi được: {error}</p>}
      <div style={{ display: "flex", gap: 6 }}>
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Đang ghi…" : "Ghi quyết định"}
        </button>
        <button type="button" onClick={onCancel} disabled={busy}>
          Huỷ
        </button>
      </div>
    </form>
  );
}

function RecRow({ rec, onSaved }: { rec: Rec; onSaved: () => void }) {
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const impact = impactText(rec);
  const open = rec.status === "open";

  return (
    <li style={{ padding: "8px 0", borderBottom: "1px solid var(--border)" }}>
      <div className="dyn-row" style={{ flexWrap: "wrap" }}>
        <strong style={{ flex: "1 1 240px", minWidth: 0 }}>{rec.action}</strong>
        <span style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <EvidenceBadge r={rec} />
          <span className="dyn-badge">{STATUS_LABEL[rec.status] ?? rec.status}</span>
        </span>
      </div>
      {rec.target && <div className="muted small">Đối tượng: {rec.target}</div>}
      {rec.rationale && <div className="small">{rec.rationale}</div>}
      <div className="small muted" style={{ display: "flex", gap: 12, flexWrap: "wrap", marginTop: 2 }}>
        <span>Độ tin: {rec.confidence != null ? `${Math.round(rec.confidence * 100)} %` : "—"}</span>
        {impact && <span>Tác động dự kiến: {impact}</span>}
        {rec.expected_impact?.note && <span>{rec.expected_impact.note}</span>}
      </div>
      {open && verdict === null && (
        <div style={{ display: "flex", gap: 6, marginTop: 6, flexWrap: "wrap" }}>
          <button type="button" className="primary" onClick={() => setVerdict("accept")}>
            Chấp nhận
          </button>
          <button type="button" onClick={() => setVerdict("reject")}>
            Bỏ
          </button>
          <button type="button" onClick={() => setVerdict("modify")}>
            Sửa
          </button>
        </div>
      )}
      {open && verdict !== null && (
        <DecisionForm
          rec={rec}
          verdict={verdict}
          onCancel={() => setVerdict(null)}
          onDone={() => {
            setVerdict(null);
            onSaved();
          }}
        />
      )}
    </li>
  );
}

/** Bảng quyết định tuần: gợi ý xếp theo app rồi theo nhóm; người chấp nhận/bỏ/sửa và tự thao tác trên nền tảng. */
export default function DecidePage() {
  const [data, setData] = useState<BoardResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    fetchDecideBoard(null, null, ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
  }, [reload]);

  const byApp = useMemo(() => {
    const apps = new Map<string, Map<RecGroup, Rec[]>>();
    for (const r of data?.items ?? []) {
      const app = r.app_id ?? "(không rõ app)";
      if (!apps.has(app)) apps.set(app, new Map());
      const groups = apps.get(app)!;
      if (!groups.has(r.group)) groups.set(r.group, []);
      groups.get(r.group)!.push(r);
    }
    for (const groups of apps.values())
      for (const list of groups.values()) list.sort((a, b) => (a.rank ?? 1e9) - (b.rank ?? 1e9));
    return [...apps.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [data]);

  return (
    <section className="panel" aria-label="Bảng quyết định">
      <header className="panel-head">
        <h2>Bảng quyết định</h2>
        <InfoButton id="ua.board" label="Bảng quyết định tuần" />
        {data?.week_label && <span className="muted small">Tuần {data.week_label}</span>}
      </header>

      {error ? (
        <div className="banner error" role="alert">
          <span>Không tải được gợi ý: {error}</span>
          <button type="button" onClick={() => setReload((n) => n + 1)}>
            Thử lại
          </button>
        </div>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.items.length === 0 ? (
        <div className="banner hint">
          Chưa có gợi ý cho tuần này.
          {data.hint && <div className="hint-cmd">{data.hint}</div>}
        </div>
      ) : (
        byApp.map(([app, groups]) => (
          <div key={app} className="dyn-block">
            <h3>{app}</h3>
            {GROUP_ORDER.filter((g) => groups.has(g)).map((g) => (
              <div key={g}>
                <h4>
                  {GROUP_LABEL[g]} <span className="muted small">({groups.get(g)!.length})</span>
                </h4>
                <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
                  {groups.get(g)!.map((r) => (
                    <RecRow key={r.id} rec={r} onSaved={() => setReload((n) => n + 1)} />
                  ))}
                </ul>
              </div>
            ))}
          </div>
        ))
      )}

      <p className="muted small" style={{ marginTop: 12 }}>
        Chỉ gợi ý — người tự thao tác trên nền tảng (D-8)
      </p>
    </section>
  );
}
