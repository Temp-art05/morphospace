import { useEffect, useState } from "react";
import {
  fetchBandit,
  fetchGenerateCandidates,
  fetchGenerateVoids,
  type BanditState,
  type GenCandidates,
  type GenVoids,
} from "../api";
import InfoButton from "./InfoButton";

interface Props {
  reload: number;
  /** Bấm một vùng trống ⇒ tô creative mẫu gần vùng đó trên bản đồ (null = bỏ tô). */
  onHighlight: (ids: string[] | null) => void;
}

function useLoad<T>(load: (s: AbortSignal) => Promise<T>, reload: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    load(ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reload, retry]);
  return { data, error, retry: () => setRetry((n) => n + 1) };
}

function fmt(n: number | null | undefined, digits = 2): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return n.toLocaleString("vi-VN", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function pct(n: number | null | undefined): string {
  return n == null || !Number.isFinite(n) ? "—" : `${Math.round(n * 100)} %`;
}

const STATUS_VI: Record<string, string> = {
  proposed: "đề xuất",
  briefed: "có brief",
  drafted: "có nháp",
  queued: "chờ test",
  rejected: "loại",
  testing: "đang test",
  done: "xong",
};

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

function VoidsBlock({ reload, onHighlight }: Props) {
  const { data, error, retry } = useLoad<GenVoids>((s) => fetchGenerateVoids(s), reload);
  const [picked, setPicked] = useState<string | null>(null);
  if (error) return <ErrorLine what="vùng trống" error={error} retry={retry} />;
  if (!data) return <p className="muted small">Đang tải vùng trống…</p>;
  if (!data.items.length)
    return (
      <p className="muted small">
        Chưa có vùng trống — chạy <code>ms ecology fit</code> rồi <code>ms generate voids</code>.
      </p>
    );
  const pick = (key: string, near: string) => {
    const next = picked === key ? null : key;
    setPicked(next);
    onHighlight(next ? [near] : null);
  };
  return (
    <>
      <table className="small">
        <thead>
          <tr>
            <th>#</th>
            <th>Sức sống [95 %]</th>
            <th>Hạng cách cũ</th>
            <th>Trạng thái</th>
          </tr>
        </thead>
        <tbody>
          {data.items.map((v) => (
            <tr
              key={`${v.key}-${v.geo}`}
              className={picked === v.key ? "selected" : undefined}
              onClick={() => pick(v.key, v.near_creative_id)}
              style={{ cursor: "pointer" }}
              title="Bấm để tô creative mẫu gần vùng này trên bản đồ"
            >
              <td>{v.rank}</td>
              <td>
                {fmt(v.fitness)} [{fmt(v.lo)}; {fmt(v.hi)}]{(v.lo ?? 0) > 0 ? " · chen vào được" : ""}
              </td>
              <td>{v.rank_baseline ?? "—"}</td>
              <td>{v.status ? STATUS_VI[v.status] ?? v.status : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {data.compare && (
        <p className="muted small">
          So cách cũ: trùng top-{data.compare.k} {pct(data.compare.overlap_top_k)}. {data.note}
        </p>
      )}
    </>
  );
}

function CandidatesBlock({ reload }: { reload: number }) {
  const { data, error, retry } = useLoad<GenCandidates>((s) => fetchGenerateCandidates(null, s), reload);
  if (error) return <ErrorLine what="hàng chờ" error={error} retry={retry} />;
  if (!data) return <p className="muted small">Đang tải hàng chờ…</p>;
  if (!data.items.length) return <p className="muted small">Chưa có candidate — chạy <code>ms generate brief</code>.</p>;
  return (
    <ul className="candidate-list small">
      {data.items.slice(0, 12).map((c) => (
        <li key={c.id} className="candidate-card">
          {c.creative_id ? (
            <img src={`/api/media/${c.creative_id}/thumb`} alt="Ảnh nháp" width={48} height={84} loading="lazy" />
          ) : (
            <span className="muted">chỉ brief</span>
          )}
          <span>
            <strong>{c.title ?? c.id}</strong>
            <br />
            {STATUS_VI[c.status] ?? c.status} · điểm dự báo {pct(c.score_pct)}
            {c.score_source === "terrain" ? " (địa hình)" : ""}
            {c.reason ? ` · ${c.reason}` : ""}
          </span>
        </li>
      ))}
    </ul>
  );
}

function BanditBlock({ reload }: { reload: number }) {
  const { data, error, retry } = useLoad<BanditState>((s) => fetchBandit(s), reload);
  if (error) return <ErrorLine what="bandit" error={error} retry={retry} />;
  if (!data) return <p className="muted small">Đang tải bandit…</p>;
  if (!data.items.length)
    return (
      <p className="muted small">
        Chưa chia ngân sách — chạy <code>ms bandit suggest --budget &lt;USD&gt;</code>.
      </p>
    );
  return (
    <>
      <table className="small">
        <thead>
          <tr>
            <th>Arm</th>
            <th>P(tốt nhất)</th>
            <th>% ngân sách</th>
            <th>Tỉ lệ [95 %]</th>
          </tr>
        </thead>
        <tbody>
          {data.items.map((a) => (
            <tr key={a.arm_id}>
              <td title={a.arm_id}>{a.arm_id.slice(0, 11)}</td>
              <td>{pct(a.p_best)}</td>
              <td>{pct(a.share)}</td>
              <td>
                {fmt((a.post_mean ?? NaN) * 1000, 2)}‰ [{fmt((a.post_lo ?? NaN) * 1000, 2)};{" "}
                {fmt((a.post_hi ?? NaN) * 1000, 2)}]
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">{data.note}</p>
    </>
  );
}

/** Khối "Gợi ý sinh & test" (P8): vùng trống → hàng chờ → bandit. Chỉ đọc; thao tác chạy bằng CLI. */
export default function GeneratePanel({ reload, onHighlight }: Props) {
  return (
    <section className="panel" aria-label="Gợi ý sinh và test">
      <header className="panel-head">
        <h2>Gợi ý sinh &amp; test</h2>
        <InfoButton id="generate.panel" label="Gợi ý sinh và test" />
      </header>
      <h3 className="small">
        Vùng trống <InfoButton id="generate.voids" label="Vùng trống" />
      </h3>
      <VoidsBlock reload={reload} onHighlight={onHighlight} />
      <h3 className="small">
        Hàng chờ test <InfoButton id="generate.list" label="Hàng chờ test" />
      </h3>
      <CandidatesBlock reload={reload} />
      <h3 className="small">
        Chia ngân sách test <InfoButton id="bandit.suggest" label="Bandit chia ngân sách" />
      </h3>
      <BanditBlock reload={reload} />
    </section>
  );
}
