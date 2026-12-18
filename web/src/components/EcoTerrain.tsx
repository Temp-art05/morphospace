import { useEffect, useMemo, useState } from "react";
import { fetchEcologyTerrain, type EcologyTerrain } from "../api";
import { TERRAIN_GRADIENT, type TerrainGrid } from "./TerrainLayer";

export type EcoMode = "fitness" | "crowding";

/** Tải lớp địa hình sinh thái theo tuần (chỉ khi bật). Giữ dữ liệu cũ trong lúc tải tuần mới để thanh trượt không nhảy. */
export function useEcoTerrain(enabled: boolean, reload: number) {
  const [week, setWeek] = useState<string | null>(null); // null = tuần mới nhất
  const [data, setData] = useState<EcologyTerrain | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    if (!enabled) return;
    const ctrl = new AbortController();
    setError(null);
    setLoading(true);
    fetchEcologyTerrain(week, ctrl.signal)
      .then((r) => {
        setData(r);
        setLoading(false);
      })
      .catch((e: Error) => {
        if (e.name === "AbortError") return;
        setError(e.message);
        setLoading(false);
      });
    return () => ctrl.abort();
  }, [enabled, week, reload, retry]);

  return { data, error, loading, setWeek, retry: () => setRetry((n) => n + 1) };
}

/** Lưới để vẽ theo chế độ đang chọn; null khi chưa có dữ liệu. */
export function useEcoGrid(data: EcologyTerrain | null, mode: EcoMode): TerrainGrid | null {
  return useMemo(() => {
    if (!data?.bbox) return null;
    const cells = mode === "crowding" ? data.crowding : data.cells;
    if (!cells || cells.length === 0) return null;
    return { bbox: data.bbox, cells };
  }, [data, mode]);
}

interface StatusProps {
  data: EcologyTerrain | null;
  error: string | null;
  loading: boolean;
  mode: EcoMode;
  onMode: (m: EcoMode) => void;
  onWeek: (w: string) => void;
  onRetry: () => void;
  spaceId: string | null;
}

/** Hộp nổi góc dưới-trái bản đồ: thanh trượt tuần, chọn độ thích nghi / độ đông, chú thích màu. */
export function EcoTerrainStatus({ data, error, loading, mode, onMode, onWeek, onRetry, spaceId }: StatusProps) {
  const weeks = data?.weeks ?? [];
  const serverIdx = data?.week ? weeks.indexOf(data.week) : weeks.length - 1;
  const [idx, setIdx] = useState<number | null>(null);
  const shownIdx = idx ?? serverIdx;

  // Thanh trượt: chờ người dùng thả tay một chút rồi mới tải tuần mới.
  useEffect(() => {
    if (idx == null) return;
    const t = window.setTimeout(() => {
      const w = weeks[idx];
      if (w && w !== data?.week) onWeek(w);
    }, 250);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idx]);

  const hasCells = !!data?.bbox && (mode === "crowding" ? data.crowding : data.cells)?.length;
  const stale = !!data && (data.stale || (spaceId != null && data.space_id != null && data.space_id !== spaceId));

  return (
    <div className="terrain-status eco-terrain-status small" aria-label="Lớp địa hình sinh thái">
      {error ? (
        <span className="terrain-error" role="status">
          Không tải được địa hình sinh thái: {error}{" "}
          <button type="button" onClick={onRetry}>
            Thử lại
          </button>
        </span>
      ) : data === null ? (
        <span className="muted">Đang tải địa hình sinh thái…</span>
      ) : !hasCells && weeks.length === 0 ? (
        <span className="muted">{data.reason ?? "Chưa có địa hình sinh thái."}</span>
      ) : (
        <div className="eco-terrain-box">
          <div className="eco-mode" role="group" aria-label="Tô theo">
            <button
              type="button"
              className={`chip${mode === "fitness" ? " active" : ""}`}
              aria-pressed={mode === "fitness"}
              onClick={() => onMode("fitness")}
            >
              Chỗ dễ sống
            </button>
            <button
              type="button"
              className={`chip${mode === "crowding" ? " active" : ""}`}
              aria-pressed={mode === "crowding"}
              onClick={() => onMode("crowding")}
            >
              Độ đông
            </button>
          </div>
          {weeks.length > 0 && (
            <label className="eco-week">
              <span>
                Tuần <strong>{weeks[shownIdx] ?? data.week ?? "—"}</strong>
                {loading && <span className="muted"> · đang tải…</span>}
              </span>
              <input
                type="range"
                min={0}
                max={Math.max(0, weeks.length - 1)}
                step={1}
                value={Math.max(0, shownIdx)}
                disabled={weeks.length < 2}
                onChange={(e) => setIdx(Number(e.target.value))}
                aria-label="Chọn tuần của địa hình sinh thái"
              />
            </label>
          )}
          {hasCells ? (
            <div className="terrain-legend" aria-label="Chú thích: thấp đến cao">
              <div className="legend-label">{mode === "crowding" ? "Độ đông creative giống" : "Độ dễ sống của creative mới"}</div>
              <div className="legend-ramp" style={{ background: TERRAIN_GRADIENT }} />
              <div className="legend-range">
                <span>thấp</span>
                <span>cao</span>
              </div>
            </div>
          ) : (
            <div className="muted">{data.reason ?? "Tuần này chưa có dữ liệu."}</div>
          )}
          {stale && <div className="terrain-error">Phân tích cũ hơn bản đồ hiện tại; chạy lại <code>ms ecology fit</code>.</div>}
        </div>
      )}
    </div>
  );
}
