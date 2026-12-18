import { useEffect, useState } from "react";
import {
  ApiError,
  fetchCreative,
  fetchEcologyCreative,
  type CompetitorAdInfo,
  type CreativeDetail,
  type DeathLabel,
  type EcologyCreative,
  type TagEntry,
} from "../api";
import InfoButton from "./InfoButton";

interface Props {
  id: string;
  similarBusy: boolean;
  similarError: string | null;
  similarCount: number | null;
  onSimilar: (id: string) => void;
}

const SEGMENT_LABELS: Record<string, string> = { full: "Toàn bộ", hook: "Hook (đầu video)" };

function num(n: number | null | undefined, digits = 0): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return n.toLocaleString("vi-VN", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

function pct(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return "—";
  return `${(n * 100).toLocaleString("vi-VN", { maximumFractionDigits: 2 })} %`;
}

function tagValue(v: unknown): string {
  if (v == null) return "—";
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  if (Array.isArray(v)) return v.map(tagValue).join(", ");
  return JSON.stringify(v);
}

function TagList({ tags }: { tags: TagEntry[] }) {
  return (
    <dl className="tags">
      {tags.map((t, i) => (
        <div key={`${t.field}-${i}`} className="tag-row">
          <dt>{t.field}</dt>
          <dd>
            {tagValue(t.value)}
            <span className="muted small">
              {" "}
              · {t.source ?? "?"}
              {t.model ? ` (${t.model})` : ""}
              {t.confidence != null ? ` · ${Math.round(t.confidence * 100)} %` : ""}
            </span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

function censorText(a: CompetitorAdInfo): string {
  const notes: string[] = [];
  if (a.start_known === false) notes.push("không rõ ngày bắt đầu (file xuất cắt ở đầu khung)");
  else if (a.left_censored) notes.push("đã chạy trước khung quan sát");
  if (a.right_censored) notes.push("còn chạy lúc kéo");
  return notes.length ? ` (${notes.join("; ")})` : "";
}

/** Khối đối thủ: nguồn, advertiser, thời gian chạy + cờ kiểm duyệt bằng chữ, tuổi thọ dự báo. */
function CompetitorBlock({ ads }: { ads: CompetitorAdInfo[] }) {
  return (
    <div className="competitor-box">
      <h3>
        Quảng cáo đối thủ <InfoButton id="competitor.summary" label="Tuổi thọ quảng cáo đối thủ" />
      </h3>
      <ul className="competitor-ads">
        {ads.map((a) => (
          <li key={`${a.source}/${a.ext_id}`}>
            <strong>{a.advertiser ?? "—"}</strong>
            {a.app_name ? ` · ${a.app_name}` : ""} · {a.source}
            <div className="muted small">
              {a.first_seen ?? "?"} → {a.last_seen ?? "?"}
              {a.duration_days != null ? ` · ${a.duration_days} ngày${censorText(a)}` : ""}
              {a.regions && a.regions.length > 0 ? ` · ${a.regions.join(", ")}` : ""}
            </div>
            {a.predicted_days != null && (
              <div className="muted small">
                Dự báo sống ≈ {num(a.predicted_days)} ngày
                {a.horizon_days != null ? ` (trong ${a.horizon_days} ngày)` : ""}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

const DEATH_LABEL: Record<DeathLabel, string> = {
  wearout: "chạy lâu (nhàm)",
  imitated: "bị nhái",
  insufficient: "chưa đủ dữ liệu",
  alive: "còn sống",
};

/** Khối sinh thái: độ đông đúc, nguyên nhân giảm hiệu quả (nhàm vs bị nhái). */
function EcologyBlock({ id }: { id: string }) {
  const [data, setData] = useState<EcologyCreative | null>(null);
  const [missing, setMissing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setData(null);
    setMissing(false);
    setError(null);
    fetchEcologyCreative(id, ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name === "AbortError") return;
        if (e instanceof ApiError && e.status === 404) setMissing(true);
        else setError(e.message);
      });
    return () => ctrl.abort();
  }, [id, attempt]);

  const wear = data?.wear_part != null && Number.isFinite(data.wear_part) ? Math.max(0, data.wear_part) : null;
  const comp = data?.comp_part != null && Number.isFinite(data.comp_part) ? Math.max(0, data.comp_part) : null;
  const total = (wear ?? 0) + (comp ?? 0);
  const wearPct = data?.wear_share != null ? data.wear_share : total > 0 ? (wear ?? 0) / total : null;
  const showBar = wearPct != null && Number.isFinite(wearPct) && (wear != null || comp != null || data?.wear_share != null);
  const w = showBar ? Math.min(100, Math.max(0, Math.round((wearPct as number) * 100))) : 0;

  return (
    <div className="eco-creative">
      <h3>
        Sinh thái <InfoButton id="ecology.diagnose" label="Độ đông đúc và nguyên nhân giảm hiệu quả" />
      </h3>
      {error ? (
        <p className="error-text small">
          Không tải được: {error}{" "}
          <button type="button" onClick={() => setAttempt((a) => a + 1)}>
            Thử lại
          </button>
        </p>
      ) : missing ? (
        <p className="muted small">Creative này chưa nằm trong phân tích sinh thái.</p>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.reason ? (
        <p className="muted small">{data.reason}</p>
      ) : (
        <>
          {data.stale && <p className="dyn-stale small">Phân tích cũ hơn bản đồ hiện tại — chạy lại <code>ms ecology diagnose</code></p>}
          <p className="small">
            Độ đông đúc:{" "}
            {data.crowding_pct != null && Number.isFinite(data.crowding_pct) ? (
              <strong>đông hơn {Math.round(data.crowding_pct * 100)} % creative</strong>
            ) : (
              <span className="muted">—</span>
            )}
          </p>
          <p className="small">
            Tình trạng:{" "}
            {data.death ? (
              <span className={`dyn-badge${data.death === "imitated" || data.death === "wearout" ? " hot" : ""}`}>
                {DEATH_LABEL[data.death] ?? data.death}
              </span>
            ) : (
              <span className="muted">—</span>
            )}
            {data.n_weeks != null && <span className="muted"> · {data.n_weeks} tuần dữ liệu</span>}
          </p>
          {showBar && (
            <div className="eco-decomp">
              <div className="muted small">Hiệu quả giảm do:</div>
              <div
                className="eco-bar"
                role="img"
                aria-label={`Do chạy lâu ${w} %, do creative giống ${100 - w} %`}
              >
                <span className="eco-bar-wear" style={{ width: `${w}%` }} />
                <span className="eco-bar-comp" style={{ width: `${100 - w}%` }} />
              </div>
              <div className="eco-bar-legend small">
                <span>
                  <i className="eco-dot eco-bar-wear" /> chạy lâu {w} %
                </span>
                <span>
                  <i className="eco-dot eco-bar-comp" /> bị creative giống chen {100 - w} %
                </span>
              </div>
              {data.share_lo != null && data.share_hi != null && (
                <div className="muted small">
                  Phần do chạy lâu nằm trong khoảng {Math.round(data.share_lo * 100)}–{Math.round(data.share_hi * 100)} %
                </div>
              )}
            </div>
          )}
          {data.reason_text && <p className="muted small">{data.reason_text}</p>}
        </>
      )}
    </div>
  );
}

/** Chi tiết một creative: xem trước, tag, trục, số liệu, nút tìm giống. */
export default function DetailPanel({ id, similarBusy, similarError, similarCount, onSimilar }: Props) {
  const [data, setData] = useState<CreativeDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setData(null);
    setError(null);
    fetchCreative(id, ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
  }, [id, attempt]);

  return (
    <section className="panel detail" aria-label="Chi tiết creative">
      <header className="panel-head">
        <h2>Chi tiết creative</h2>
        <InfoButton id="space.creative" label="Chi tiết creative" />
      </header>
      {error && (
        <div className="banner error" role="alert">
          <span>Không tải được creative: {error}</span>
          <button type="button" onClick={() => setAttempt((a) => a + 1)} aria-label="Thử tải lại chi tiết">
            Thử lại
          </button>
        </div>
      )}
      {!error && !data && <p className="muted">Đang tải…</p>}
      {data && (
        <>
          <div className="preview">
            {data.kind === "video" ? (
              <video
                key={data.id}
                controls
                preload="metadata"
                poster={data.thumb_url}
                src={data.proxy_url}
                aria-label="Xem video creative"
              />
            ) : (
              <img src={data.proxy_url || data.thumb_url} alt={`Creative ${data.id.slice(0, 10)}`} loading="lazy" />
            )}
          </div>
          <p className="meta">
            <code title={data.id}>{data.id.slice(0, 12)}…</code> · {data.kind === "video" ? "video" : "ảnh"}
            {data.width && data.height ? ` · ${data.width}×${data.height}` : ""}
            {data.duration_s ? ` · ${num(data.duration_s, 1)} s` : ""}
            {data.source ? ` · ${data.source}` : ""}
            {data.point ? ` · cụm ${data.point.cluster == null || data.point.cluster < 0 ? "nhiễu" : data.point.cluster}` : ""}
          </p>
          {data.apps.length > 0 && (
            <p className="meta">App: {data.apps.map((a) => a.name || a.id).join(", ")}</p>
          )}
          {data.competitor.length > 0 && <CompetitorBlock ads={data.competitor} />}

          <div className="similar-box">
            <button
              type="button"
              className="primary"
              disabled={similarBusy || !data.point}
              onClick={() => onSimilar(data.id)}
              aria-label="Tìm các creative giống creative này"
            >
              {similarBusy ? "Đang tìm…" : "Tìm giống"}
            </button>
            <InfoButton id="space.similar" label="Tìm giống" />
            {!data.point && <span className="muted small">Creative chưa có trên bản đồ.</span>}
            {similarCount != null && !similarBusy && (
              <span className="muted small">Đã tô sáng {similarCount} creative giống.</span>
            )}
            {similarError && <span className="error-text small">{similarError}</span>}
          </div>

          <EcologyBlock id={data.id} />

          <h3>Số liệu</h3>
          <table className="metrics">
            <tbody>
              <tr>
                <th>Chi tiêu</th>
                <td>{num(data.metrics.spend, 2)}</td>
                <th>Lượt cài</th>
                <td>{num(data.metrics.installs)}</td>
              </tr>
              <tr>
                <th>Hiển thị</th>
                <td>{num(data.metrics.impressions)}</td>
                <th>Click</th>
                <td>{num(data.metrics.clicks)}</td>
              </tr>
              <tr>
                <th>CTR</th>
                <td>{pct(data.metrics.ctr)}</td>
                <th>CPI</th>
                <td>{num(data.metrics.cpi, 3)}</td>
              </tr>
              <tr>
                <th>IPM</th>
                <td>{num(data.metrics.ipm, 2)}</td>
                <td colSpan={2} />
              </tr>
            </tbody>
          </table>
          {data.metrics.by_network.length > 0 && (
            <table className="metrics by-network">
              <thead>
                <tr>
                  <th>Mạng</th>
                  <th>Chi tiêu</th>
                  <th>Hiển thị</th>
                  <th>Click</th>
                  <th>Cài</th>
                </tr>
              </thead>
              <tbody>
                {data.metrics.by_network.map((n) => (
                  <tr key={n.network}>
                    <td>{n.network}</td>
                    <td>{num(n.spend, 2)}</td>
                    <td>{num(n.impressions)}</td>
                    <td>{num(n.clicks)}</td>
                    <td>{num(n.installs)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          <h3>Trục</h3>
          <ul className="axes-list">
            {data.axes.map((a) => (
              <li key={a.name}>
                <span className="axis-name">{a.title}</span>
                {a.value == null ? (
                  <span className="muted small">{a.reason ?? "không đủ dữ liệu"}</span>
                ) : (
                  <span className="axis-bar" aria-label={`${a.title}: ${a.value.toFixed(2)}`}>
                    <span className="axis-fill" style={{ width: `${Math.round(a.value * 100)}%` }} />
                    <span className="axis-num">{a.value.toFixed(2)}</span>
                  </span>
                )}
              </li>
            ))}
          </ul>

          <h3>Tag</h3>
          {Object.keys(data.tags).length === 0 && <p className="muted">Chưa có tag.</p>}
          {Object.entries(data.tags).map(([seg, tags]) => (
            <div key={seg} className="tag-seg">
              <h4>{SEGMENT_LABELS[seg] ?? seg}</h4>
              <TagList tags={tags} />
            </div>
          ))}
        </>
      )}
    </section>
  );
}
