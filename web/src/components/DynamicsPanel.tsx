import { useEffect, useState } from "react";
import {
  fetchDynamicsFatigue,
  fetchDynamicsHot,
  type FatigueResponse,
  type HotResponse,
  type HotStatus,
} from "../api";
import InfoButton from "./InfoButton";

interface Props {
  reload: number;
  highlightCluster: number | null;
  onHighlightCluster: (cluster: number | null) => void;
  selectedId: string | null;
  onSelectCreative: (id: string) => void;
}

const STATUS_LABEL: Record<HotStatus, string> = {
  hot: "nóng",
  cooling: "nguội",
  stable: "ổn định",
  insufficient: "chưa đủ dữ liệu",
};

/** log-tăng trưởng/tuần → % mỗi tuần, có dấu. */
function pctWeek(g: number): string {
  const v = (Math.exp(g) - 1) * 100;
  return `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
}

function pct(share: number | null): string {
  return share == null ? "—" : `${(share * 100).toFixed(1)} %`;
}

/** Tải một nguồn dữ liệu với trạng thái đang tải / lỗi / thử lại. */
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

function HotBlock({ reload, highlightCluster, onHighlightCluster }: Omit<Props, "selectedId" | "onSelectCreative">) {
  const { data, error, retry } = useLoad<HotResponse>((s) => fetchDynamicsHot(s), reload);
  const items = data?.items.filter((it) => it.rank != null) ?? [];

  return (
    <div className="dyn-block">
      <header className="panel-head">
        <h3>Vùng đang nóng</h3>
        <InfoButton id="dynamics.hot" label="Vùng đang nóng" />
        {highlightCluster != null && (
          <button type="button" className="panel-head-right small" onClick={() => onHighlightCluster(null)}>
            Bỏ tô cụm
          </button>
        )}
      </header>
      {error ? (
        <p className="error-text small">
          Không tải được vùng nóng: {error}{" "}
          <button type="button" onClick={retry}>
            Thử lại
          </button>
        </p>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : items.length === 0 ? (
        <p className="muted small">
          {data.reason ?? (
            <>
              Chưa có phân tích — chạy <code>ms dynamics hot</code>
            </>
          )}
        </p>
      ) : (
        <>
          {data.stale && (
            <p className="dyn-stale small">
              Phân tích cũ hơn bản đồ hiện tại — chạy lại <code>ms dynamics hot</code>
            </p>
          )}
          <ul className="dyn-list" aria-label="Các cụm đang tăng chi tiêu">
            {items.map((it) => {
              const active = highlightCluster === it.cluster;
              return (
                <li key={it.cluster}>
                  <button
                    type="button"
                    className={`dyn-item${active ? " active" : ""}`}
                    aria-pressed={active}
                    disabled={data.stale && !active}
                    title={
                      data.stale
                        ? "Phân tích thuộc bản đồ cũ: id cụm có thể không khớp, chạy lại để tô"
                        : active
                          ? "Bấm để bỏ tô cụm trên bản đồ"
                          : "Bấm để tô cụm này trên bản đồ"
                    }
                    onClick={() => onHighlightCluster(active ? null : it.cluster)}
                  >
                    <span className="dyn-row">
                      <strong>Cụm {it.cluster}</strong>
                      <span className={`dyn-badge ${it.status}`}>{STATUS_LABEL[it.status] ?? it.status}</span>
                    </span>
                    <span className="dyn-row small">
                      <span>
                        {pctWeek(it.growth)} %/tuần{" "}
                        <span className="muted">
                          [{pctWeek(it.growth_lo)}; {pctWeek(it.growth_hi)}]
                        </span>
                      </span>
                      <span className="muted">chi tiêu {pct(it.spend_share)}</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
          {data.as_of && <p className="muted small">Tính đến {data.as_of}</p>}
        </>
      )}
    </div>
  );
}

function FatigueBlock({ reload, selectedId, onSelectCreative }: Pick<Props, "reload" | "selectedId" | "onSelectCreative">) {
  const { data, error, retry } = useLoad<FatigueResponse>((s) => fetchDynamicsFatigue(50, s), reload);

  return (
    <div className="dyn-block">
      <header className="panel-head">
        <h3>Creative sắp nhàm</h3>
        <InfoButton id="dynamics.fatigue" label="Creative sắp nhàm" />
      </header>
      {error ? (
        <p className="error-text small">
          Không tải được creative sắp nhàm: {error}{" "}
          <button type="button" onClick={retry}>
            Thử lại
          </button>
        </p>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.items.length === 0 ? (
        <p className="muted small">
          {data.reason ?? (
            <>
              Chưa có phân tích — chạy <code>ms dynamics fatigue</code>
            </>
          )}
        </p>
      ) : (
        <ul className="dyn-list" aria-label="Creative dự kiến hết hiệu quả">
          {data.items.map((it) => (
            <li key={it.creative_id}>
              <button
                type="button"
                className={`dyn-item fatigue${it.soon ? " soon" : ""}${selectedId === it.creative_id ? " active" : ""}`}
                title="Bấm để xem chi tiết creative"
                onClick={() => onSelectCreative(it.creative_id)}
              >
                <img
                  className="dyn-thumb"
                  src={`/api/media/${encodeURIComponent(it.creative_id)}/thumb`}
                  alt=""
                  loading="lazy"
                  onError={(e) => {
                    e.currentTarget.style.display = "none";
                  }}
                />
                <span className="dyn-col">
                  <span className="dyn-row">
                    <code className="small">{it.creative_id.slice(0, 12)}</code>
                    <span className={it.soon ? "dyn-badge hot" : "muted small"}>còn {it.days_left} ngày</span>
                  </span>
                  <span className="small">
                    hết ~{it.end_date}
                    {it.end_date_lo && it.end_date_hi && (
                      <span className="muted">
                        {" "}
                        [{it.end_date_lo}; {it.end_date_hi}]
                      </span>
                    )}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** Động lực: vùng nào đang được dồn tiền, creative nào sắp hết hiệu quả. */
export default function DynamicsPanel(props: Props) {
  return (
    <section className="panel" aria-label="Động lực">
      <header className="panel-head">
        <h2>Động lực</h2>
      </header>
      <HotBlock
        reload={props.reload}
        highlightCluster={props.highlightCluster}
        onHighlightCluster={props.onHighlightCluster}
      />
      <FatigueBlock reload={props.reload} selectedId={props.selectedId} onSelectCreative={props.onSelectCreative} />
    </section>
  );
}
