import { useEffect, useState } from "react";
import { fetchDecideJournal, type Decision, type Followup, type JournalResponse, type Verdict } from "../api";
import InfoButton from "./InfoButton";

const HORIZONS = [3, 7, 14];
const VERDICT_USER: Record<Verdict, string> = { accept: "Chấp nhận", reject: "Bỏ", modify: "Sửa" };
const FU_VERDICT: Record<string, string> = { better: "Tốt hơn", worse: "Tệ hơn", inconclusive: "Chưa rõ" };
const METHOD_LABEL: Record<string, string> = {
  did: "có đối chứng",
  pre_post: "chỉ trước/sau",
  forecast_did: "so dự báo, chỉnh theo đối chứng",
  forecast: "so dự báo",
};

function pct(v: number | null | undefined, signed = false): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const n = Math.round(v * 1000) / 10;
  return `${signed && n > 0 ? "+" : ""}${n.toLocaleString("vi-VN")} %`;
}

function num(v: number | null | undefined, digits = 3): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return v.toLocaleString("vi-VN", { maximumFractionDigits: digits });
}

function FollowupCell({ f }: { f: Followup | undefined }) {
  if (!f) return <span className="muted">—</span>;
  if (f.status === "pending") return <span className="muted">Chờ{f.due ? ` đến ${f.due}` : ""}</span>;
  if (f.status === "no_data") return <span className="muted" title={f.note ?? undefined}>Thiếu dữ liệu</span>;
  const color =
    f.verdict === "better" ? "var(--accent)" : f.verdict === "worse" ? "var(--danger)" : "var(--muted)";
  return (
    <span title={f.note ?? undefined} style={{ display: "flex", flexDirection: "column" }}>
      <strong style={{ color }}>{f.verdict ? FU_VERDICT[f.verdict] : "—"}</strong>
      <span>
        {pct(f.effect, true)}
        {f.lo != null && f.hi != null && (
          <span className="muted">
            {" "}
            [{pct(f.lo, true)}, {pct(f.hi, true)}]
          </span>
        )}
      </span>
      {f.method && <span className="muted">{METHOD_LABEL[f.method] ?? f.method}</span>}
    </span>
  );
}

function DecisionRow({ d }: { d: Decision }) {
  const byH = new Map(d.followups.map((f) => [f.horizon_days, f]));
  return (
    <tr>
      <td>{d.taken_at ?? "—"}</td>
      <td>
        <div>{d.action || d.rec_action || "—"}</div>
        <div className="muted">
          {[d.app_id, d.kind, d.target].filter(Boolean).join(" · ")}
          {d.evidence && ` · ${d.evidence === "experimental" ? "đã qua thí nghiệm" : "tương quan"}`}
        </div>
        {d.note && <div className="muted">Ghi chú: {d.note}</div>}
      </td>
      <td>{VERDICT_USER[d.verdict_user] ?? d.verdict_user}</td>
      {HORIZONS.map((h) => (
        <td key={h}>
          <FollowupCell f={byH.get(h)} />
        </td>
      ))}
    </tr>
  );
}

const scroll: React.CSSProperties = { overflowX: "auto" };

/** Sổ quyết định: quyết định đã ghi, kết quả follow-up 3/7/14 ngày và tỉ lệ đúng theo loại gợi ý. */
export default function JournalPage() {
  const [data, setData] = useState<JournalResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    fetchDecideJournal(ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
  }, [reload]);

  const total = data?.stats.total;

  return (
    <section className="panel" aria-label="Sổ quyết định">
      <header className="panel-head">
        <h2>Sổ quyết định</h2>
        <InfoButton id="ua.journal" label="Sổ quyết định và học lại" />
        {total && total.n_decisions != null && total.n_decisions > 0 && (
          <span className="muted small">
            {total.n_decisions} quyết định · chấp nhận {pct(total.accept_rate)} · đúng {pct(total.hit_rate)} (
            {total.better ?? 0}/{total.evaluated ?? 0} đã đánh giá)
          </span>
        )}
      </header>

      {error ? (
        <div className="banner error" role="alert">
          <span>Không tải được sổ quyết định: {error}</span>
          <button type="button" onClick={() => setReload((n) => n + 1)}>
            Thử lại
          </button>
        </div>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.items.length === 0 ? (
        <div className="banner hint">
          Chưa có quyết định nào.
          {data.hint && <div className="hint-cmd">{data.hint}</div>}
        </div>
      ) : (
        <>
          <div style={scroll}>
            <table className="metrics">
              <thead>
                <tr>
                  <th>Ngày</th>
                  <th>Hành động</th>
                  <th>Quyết</th>
                  {HORIZONS.map((h) => (
                    <th key={h}>Sau {h} ngày</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.items.map((d) => (
                  <DecisionRow key={String(d.id)} d={d} />
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            Hiệu quả là thay đổi tương đối của chỉ số, [khoảng tin cậy]. "Chỉ trước/sau" không có nhóm đối chứng nên
            kém tin cậy hơn.
          </p>

          {data.stats.by_kind.length > 0 && (
            <div className="dyn-block">
              <h3>Theo loại gợi ý</h3>
              <div style={scroll}>
                <table className="metrics">
                  <thead>
                    <tr>
                      <th>Loại</th>
                      <th>Quyết định</th>
                      <th>Chấp nhận</th>
                      <th>Bỏ</th>
                      <th>Sửa</th>
                      <th>Tỉ lệ chấp nhận</th>
                      <th>Đã đánh giá</th>
                      <th>Tỉ lệ đúng</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.stats.by_kind.map((k) => (
                      <tr key={k.kind}>
                        <td>{k.kind}</td>
                        <td>{k.n_decisions ?? "—"}</td>
                        <td>{k.accepted ?? "—"}</td>
                        <td>{k.rejected ?? "—"}</td>
                        <td>{k.modified ?? "—"}</td>
                        <td>{pct(k.accept_rate)}</td>
                        <td>{k.evaluated ?? "—"}</td>
                        <td>{pct(k.hit_rate)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {data.stats.calibration.length > 0 && (
            <div className="dyn-block">
              <h3>Hiệu chuẩn độ tin</h3>
              <div style={scroll}>
                <table className="metrics">
                  <thead>
                    <tr>
                      <th>Loại</th>
                      <th>Bằng chứng</th>
                      <th>Số mẫu</th>
                      <th>Tỉ lệ đúng</th>
                      <th>Brier</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.stats.calibration.map((c) => (
                      <tr key={`${c.kind}-${c.evidence ?? ""}`}>
                        <td>{c.kind}</td>
                        <td>
                          {c.evidence === "experimental"
                            ? "đã qua thí nghiệm"
                            : c.evidence === "correlational"
                              ? "tương quan"
                              : (c.evidence ?? "—")}
                        </td>
                        <td>{c.n ?? "—"}</td>
                        <td>{pct(c.hit_rate)}</td>
                        <td>{num(c.brier)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="muted small">Brier càng thấp càng tốt (0 = hoàn hảo, 0.25 = đoán mò).</p>
            </div>
          )}
        </>
      )}
    </section>
  );
}
