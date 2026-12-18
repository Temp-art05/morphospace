import { useEffect, useMemo, useRef, useState } from "react";
import createScatterplot from "regl-scatterplot";
import type { MapPoint, TerrainResponse } from "../api";
import TerrainLayer, { type TerrainGrid } from "./TerrainLayer";

type Scatterplot = ReturnType<typeof createScatterplot>;

interface Props {
  points: MapPoint[];
  selectedId: string | null;
  highlightIds: string[];
  onSelect: (id: string | null) => void;
  terrain?: TerrainResponse | null;
  showTerrain?: boolean;
  ecoTerrain?: TerrainGrid | null; // lớp địa hình sinh thái (P13), vẽ trên lớp dự báo
  showEcoTerrain?: boolean;
}

const FALLBACK_COLOR = "#888888";

function cleanColor(c: string): string {
  if (/^#[0-9a-fA-F]{6}$/.test(c)) return c.toLowerCase();
  if (/^#[0-9a-fA-F]{8}$/.test(c)) return c.slice(0, 7).toLowerCase();
  if (/^#[0-9a-fA-F]{3}$/.test(c)) return ("#" + c[1] + c[1] + c[2] + c[2] + c[3] + c[3]).toLowerCase();
  return FALLBACK_COLOR;
}

function normalize(points: MapPoint[]) {
  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  // Giữ tỉ lệ khung: dùng cùng một thang cho x và y, chừa lề 5 %.
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const half = Math.max(maxX - minX, maxY - minY, 1e-9) / 2 / 0.95;
  return points.map((p) => [(p.x - cx) / half, (p.y - cy) / half] as const);
}

/** Bản đồ tán xạ WebGL: mỗi điểm là một creative, màu do server tính. */
export default function MapView({
  points,
  selectedId,
  highlightIds,
  onSelect,
  terrain = null,
  showTerrain = false,
  ecoTerrain = null,
  showEcoTerrain = false,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const plotRef = useRef<Scatterplot | null>(null);
  const onSelectRef = useRef(onSelect);
  const pointsRef = useRef<MapPoint[]>(points);
  const [ready, setReady] = useState(false);
  const [unsupported, setUnsupported] = useState(false);
  const [hover, setHover] = useState<{ idx: number; x: number; y: number } | null>(null);

  onSelectRef.current = onSelect;
  pointsRef.current = points;

  const indexById = useMemo(() => {
    const m = new Map<string, number>();
    points.forEach((p, i) => m.set(p.id, i));
    return m;
  }, [points]);

  // Tạo scatterplot một lần.
  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    let plot: Scatterplot;
    try {
      const { width, height } = wrap.getBoundingClientRect();
      plot = createScatterplot({
        canvas,
        width: Math.max(1, width),
        height: Math.max(1, height),
        pointSize: 6,
        pointSizeSelected: 4,
        pointOutlineWidth: 2,
        pointColorActive: "#ff3b30",
        opacityInactiveScale: 0.35,
        backgroundColor: [0, 0, 0, 0],
        lassoColor: "#2563eb",
      });
    } catch {
      setUnsupported(true);
      return;
    }
    if (!plot.isSupported) {
      setUnsupported(true);
    }
    plotRef.current = plot;

    const subSelect = plot.subscribe("select", ({ points: idxs }) => {
      if (idxs.length === 1) {
        const p = pointsRef.current[idxs[0]];
        if (p) onSelectRef.current(p.id);
      }
    });
    const subDeselect = plot.subscribe("deselect", () => onSelectRef.current(null));
    const subOver = plot.subscribe("pointOver", (idx) => {
      const pos = plot.getScreenPosition(idx);
      if (pos) setHover({ idx, x: pos[0], y: pos[1] });
    });
    const subOut = plot.subscribe("pointOut", () => setHover(null));

    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r && r.width > 0 && r.height > 0) {
        void plot.set({ width: r.width, height: r.height });
      }
    });
    ro.observe(wrap);
    setReady(true);

    return () => {
      ro.disconnect();
      plot.unsubscribe(subSelect);
      plot.unsubscribe(subDeselect);
      plot.unsubscribe(subOver);
      plot.unsubscribe(subOut);
      plot.destroy();
      plotRef.current = null;
      setReady(false);
    };
  }, []);

  // Vẽ lại khi dữ liệu đổi. Mỗi màu khác nhau là một hạng mục (valueA).
  useEffect(() => {
    const plot = plotRef.current;
    if (!plot || !ready) return;
    setHover(null);
    if (points.length === 0) {
      void plot.clear();
      return;
    }
    const palette: string[] = [];
    const colorIdx = new Map<string, number>();
    const valueA = new Float32Array(points.length);
    points.forEach((p, i) => {
      const c = cleanColor(p.color);
      let k = colorIdx.get(c);
      if (k === undefined) {
        k = palette.length;
        palette.push(c);
        colorIdx.set(c, k);
      }
      valueA[i] = k;
    });
    const xy = normalize(points);
    const x = new Float32Array(points.length);
    const y = new Float32Array(points.length);
    xy.forEach(([px, py], i) => {
      x[i] = px;
      y[i] = py;
    });
    void (async () => {
      await plot.set({
        colorBy: "valueA",
        pointColor: palette.length === 1 ? [palette[0], palette[0]] : palette,
      });
      await plot.draw({ x, y, valueA }, { zDataType: "categorical", transition: false });
      applySelection();
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, ready]);

  const applySelection = () => {
    const plot = plotRef.current;
    if (!plot) return;
    const idxs: number[] = [];
    for (const id of highlightIds) {
      const i = indexById.get(id);
      if (i !== undefined) idxs.push(i);
    }
    if (selectedId) {
      const i = indexById.get(selectedId);
      if (i !== undefined && !idxs.includes(i)) idxs.push(i);
    }
    if (idxs.length > 0) plot.select(idxs, { preventEvent: true });
    else plot.deselect({ preventEvent: true });
  };

  useEffect(() => {
    if (ready && plotRef.current?.get("isPointsDrawn")) applySelection();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId, highlightIds, indexById, ready]);

  const zoomToHighlights = () => {
    const plot = plotRef.current;
    if (!plot) return;
    const idxs = highlightIds.map((id) => indexById.get(id)).filter((i): i is number => i !== undefined);
    if (idxs.length > 0) void plot.zoomToPoints(idxs, { padding: 0.3, transition: true });
    else void plot.zoomToOrigin({ transition: true });
  };

  const hovered = hover ? points[hover.idx] : null;

  return (
    <div className="map-wrap" ref={wrapRef}>
      <TerrainLayer plot={ready ? plotRef.current : null} points={points} terrain={terrain} visible={showTerrain} />
      <TerrainLayer
        plot={ready ? plotRef.current : null}
        points={points}
        terrain={ecoTerrain}
        visible={showEcoTerrain}
        normalize
      />
      <canvas ref={canvasRef} className="map-canvas" aria-label="Bản đồ creative: bấm vào một điểm để xem chi tiết" />
      {unsupported && (
        <div className="map-overlay">Trình duyệt không hỗ trợ WebGL nên không vẽ được bản đồ.</div>
      )}
      {hovered && hover && (
        <div className="map-tip" style={{ left: hover.x + 12, top: hover.y + 12 }}>
          <div>
            <strong>{hovered.kind === "video" ? "Video" : "Ảnh"}</strong> · {hovered.source ?? "—"}
          </div>
          <div className="muted">
            Cụm {hovered.cluster == null || hovered.cluster < 0 ? "nhiễu" : hovered.cluster}
            {hovered.app_id ? ` · app ${hovered.app_id}` : ""}
            {hovered.advertiser ? ` · đối thủ ${hovered.advertiser}` : ""}
          </div>
        </div>
      )}
      <div className="map-tools">
        <button type="button" onClick={zoomToHighlights} aria-label="Phóng tới kết quả hoặc toàn bản đồ">
          {highlightIds.length > 0 ? "Phóng tới kết quả" : "Xem toàn bản đồ"}
        </button>
        {(selectedId || highlightIds.length > 0) && (
          <button type="button" onClick={() => onSelect(null)} aria-label="Bỏ chọn điểm">
            Bỏ chọn
          </button>
        )}
      </div>
    </div>
  );
}
