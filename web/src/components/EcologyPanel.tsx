import { useEffect, useState } from "react";
import {
  fetchEcologyInvade,
  fetchEcologyReport,
  fetchEcologyStoryboards,
  type EcologyInvade,
  type EcologyReport,
  type EcologyStoryboards,
} from "../api";
import InfoButton from "./InfoButton";

interface Props {
  reload: number;
}

/** Tải một nguồn dữ liệu với trạng thái đang tải / lỗi / thử lại (giống DynamicsPanel). */
function useLoad<T>(load: (s: AbortSignal) => Promise<T>, reload: number, enabled = true) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    const ctrl = new AbortController();
    setError(null);
    load(ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reload, retry, enabled]);
  return { data, error, retry: () => setRetry((n) => n + 1) };
}

function fmt(n: number | null | undefined, digits = 2): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return n.toLocaleString("vi-VN", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function range(lo: number | null | undefined, hi: number | null | undefined): string | null {
  if (lo == null || hi == null || !Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  return `[${fmt(lo)}; ${fmt(hi)}]`;
}

function ErrorLine({ what, error, retry }: { what: string; error: string; retry: () => void }) {
  return (
    <p className="error-text small">
      Không tải được {what}: {error}{" "}
      <button type="button" onClick={retry}>
        Thử lại
      </button>
    </p>
  );
}

function InvadeBlock({ reload }: Props) {
  const { data, error, retry } = useLoad<EcologyInvade>((s) => fetchEcologyInvade(s), reload);
  const items = data ? [...data.items].sort((a, b) => (a.rank ?? 1e9) - (b.rank ?? 1e9)) : [];
  const branching = (data?.branches ?? []).filter((b) => b.branching);
  const ev = data?.eval ?? null;

  return (
    <div className="dyn-block">
      <header className="panel-head">
        <h3>Chỗ chen vào được</h3>
        <InfoButton id="ecology.invade" label="Chỗ chen vào được" />
      </header>
      {error ? (
        <ErrorLine what="chỗ chen vào" error={error} retry={retry} />
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : items.length === 0 ? (
        <p className="muted small">
          {data.reason ?? (
            <>
              Chưa có phân tích — chạy <code>ms ecology invade</code>
            </>
          )}
        </p>
      ) : (
        <>
          {data.stale && (
            <p className="dyn-stale small">
              Phân tích cũ hơn bản đồ hiện tại — chạy lại <code>ms ecology invade</code>
            </p>
          )}
          <p className="muted small">
            Vị trí creative mới dễ sống nhất giữa các creative đang chạy
            {data.near_creative_id ? (
              <>
                {" "}
                quanh <code>{data.near_creative_id.slice(0, 12)}</code>
              </>
            ) : null}
            {data.geo ? ` · ${data.geo}` : ""}
            {data.week ? ` · tuần ${data.week}` : ""}
          </p>
          <ul className="dyn-list" aria-label="Ứng viên xếp theo độ dễ sống">
            {items.map((it, i) => {
              const r = range(it.lo, it.hi);
              const beats = it.baseline != null && it.fitness > it.baseline;
              return (
                <li key={it.cand_key} className="dyn-item eco-cand">
                  <span className="dyn-row">
                    <strong>
                      #{it.rank ?? i + 1} <code className="small">{it.cand_key.slice(0, 16)}</code>
                    </strong>
                    {it.baseline != null && (
                      <span className={`dyn-badge${beats ? " cooling" : ""}`}>
                        {beats ? "hơn cách cũ" : "không hơn cách cũ"}
                      </span>
                    )}
                  </span>
                  <span className="dyn-row small">
                    <span>
                      Dễ sống {fmt(it.fitness)} {r && <span className="muted">{r}</span>}
                    </span>
                    {it.baseline != null && <span className="muted">cách cũ {fmt(it.baseline)}</span>}
                  </span>
                </li>
              );
            })}
          </ul>
          {ev && ev.spearman != null && (
            <p className="muted small">
              Kiểm lại trên creative đã chạy{ev.n != null ? ` (${ev.n})` : ""}: xếp hạng khớp {fmt(ev.spearman)} so với cách cũ{" "}
              {fmt(ev.spearman_baseline)}
              {ev.precision_at_k != null && ev.k != null
                ? ` · trúng top ${ev.k}: ${fmt(ev.precision_at_k)} so với ${fmt(ev.precision_baseline)}`
                : ""}
            </p>
          )}
          {branching.length > 0 && (
            <ul className="eco-branches small" aria-label="Motif đang tách nhánh">
              {branching.map((b) => (
                <li key={b.motif}>
                  <span className="dyn-badge hot">motif đang tách nhánh</span> {b.motif}
                  <span className="muted"> — quá đông, nên thử biến thể lệch hẳn sang một phía</span>
                </li>
              ))}
            </ul>
          )}
          {data.note && <p className="muted small">{data.note}</p>}
        </>
      )}
    </div>
  );
}

function StoryboardBlock({ reload }: Props) {
  const { data, error, retry } = useLoad<EcologyStoryboards>((s) => fetchEcologyStoryboards(s), reload);
  const diffRange = data ? range(data.diff_lo, data.diff_hi) : null;

  return (
    <div className="dyn-block">
      <header className="panel-head">
        <h3>Storyboard gợi ý</h3>
        <InfoButton id="ecology.grammar" label="Ngữ pháp cảnh và storyboard" />
      </header>
      {error ? (
        <ErrorLine what="storyboard" error={error} retry={retry} />
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.items.length === 0 ? (
        <p className="muted small">
          {data.reason ?? (
            <>
              Chưa có phân tích — chạy <code>ms ecology grammar</code>
            </>
          )}
        </p>
      ) : (
        <>
          {data.better != null && (
            <p className="small">
              <span className={`dyn-badge${data.better ? " cooling" : ""}`}>
                {data.better ? "thứ tự cảnh có ích" : "chưa thấy thứ tự cảnh có ích"}
              </span>
              {data.diff != null && (
                <span className="muted">
                  {" "}
                  chênh {fmt(data.diff, 3)}
                  {diffRange ? ` ${diffRange}` : ""}
                </span>
              )}
            </p>
          )}
          <ul className="dyn-list" aria-label="Storyboard gợi ý">
            {data.items.map((sb) => {
              const r = range(sb.lo, sb.hi);
              return (
                <li key={sb.idx} className="dyn-item eco-story">
                  <span className="dyn-row">
                    <strong>Storyboard {sb.idx + 1}</strong>
                    <span className="small">
                      Dễ sống {fmt(sb.fitness)} {r && <span className="muted">{r}</span>}
                    </span>
                  </span>
                  <ol className="eco-scenes" aria-label="Thứ tự cảnh">
                    {sb.tokens.map((t, i) => (
                      <li key={`${t.token}-${i}`} className="eco-scene" title={t.token}>
                        <span className="eco-scene-num">{i + 1}</span>
                        {t.label}
                      </li>
                    ))}
                  </ol>
                  {sb.ops.length > 0 && (
                    <span className="small muted">Đã đổi: {sb.ops.join(" · ")}</span>
                  )}
                  {sb.base_creative_id && (
                    <span className="small muted">
                      Từ creative <code>{sb.base_creative_id.slice(0, 12)}</code>
                      {sb.grammar_score != null ? ` · điểm thứ tự cảnh ${fmt(sb.grammar_score)}` : ""}
                    </span>
                  )}
                </li>
              );
            })}
          </ul>
        </>
      )}
    </div>
  );
}

function ReportBlock({ reload }: Props) {
  const [open, setOpen] = useState(false);
  const { data, error, retry } = useLoad<EcologyReport>((s) => fetchEcologyReport(s), reload, open);
  return (
    <details className="eco-report small" onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary>
        Báo cáo{" "}
        {/* chặn bấm ⓘ (và trong hộp giải thích) làm đóng/mở khối */}
        <span onClick={(e) => e.preventDefault()}>
          <InfoButton id="ecology.report" label="Báo cáo sinh thái" />
        </span>
      </summary>
      {error ? (
        <ErrorLine what="báo cáo" error={error} retry={retry} />
      ) : !data ? (
        <p className="muted">Đang tải…</p>
      ) : data.markdown ? (
        <pre className="eco-report-body">{data.markdown}</pre>
      ) : (
        <p className="muted">{data.reason ?? "Chưa có báo cáo."}</p>
      )}
    </details>
  );
}

/** Sinh thái: chỗ creative mới còn chen vào được và storyboard gợi ý theo thứ tự cảnh. */
export default function EcologyPanel({ reload }: Props) {
  return (
    <section className="panel" aria-label="Sinh thái creative">
      <header className="panel-head">
        <h2>Sinh thái</h2>
        <InfoButton id="ecology.fit" label="Mô hình sinh thái" />
      </header>
      <InvadeBlock reload={reload} />
      <StoryboardBlock reload={reload} />
      <ReportBlock reload={reload} />
    </section>
  );
}
