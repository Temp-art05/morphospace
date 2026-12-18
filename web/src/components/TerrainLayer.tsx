import { useEffect, useMemo, useRef } from "react";
import type createScatterplot from "regl-scatterplot";
import type { MapPoint } from "../api";

type Scatterplot = ReturnType<typeof createScatterplot>;

/** Lưới vẽ được: /api/terrain (điểm 0–1 + support) hoặc /api/ecology/terrain (giá trị bất kỳ, không support). */
export interface TerrainGrid {
  bbox: [number, number, number, number] | null;
  cells: (number | null)[][];
  support?: number[][];
}

interface Props {
  plot: Scatterplot | null;
  points: MapPoint[];
  terrain: TerrainGrid | null;
  visible: boolean;
  /** true: kéo giãn min–max của lưới về 0–1 trước khi tô màu (khi giá trị không nằm sẵn trong 0–1). */
  normalize?: boolean;
}

/** Thang màu kiểu viridis (thấp → cao). Dùng chung cho chú thích. */
export const TERRAIN_STOPS: [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

export const TERRAIN_GRADIENT = `linear-gradient(to right, ${TERRAIN_STOPS.map(
  ([r, g, b], i) => `rgb(${r},${g},${b}) ${Math.round((i / (TERRAIN_STOPS.length - 1)) * 100)}%`,
).join(", ")})`;

const MAX_ALPHA = 0.55; // độ đục tối đa của lớp địa hình
const SUPPORT_FULL = 1.0; // support ≥ ngưỡng này ⇒ đục đầy đủ

function ramp(t: number): [number, number, number] {
  const v = Math.min(1, Math.max(0, t)) * (TERRAIN_STOPS.length - 1);
  const i = Math.min(TERRAIN_STOPS.length - 2, Math.floor(v));
  const f = v - i;
  const a = TERRAIN_STOPS[i];
  const b = TERRAIN_STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Ảnh nhỏ cols×rows pixel, mỗi pixel là một ô lưới (hàng 0 = ymin). */
function buildImage(t: TerrainGrid, normalize: boolean): HTMLCanvasElement | null {
  const rows = t.cells.length;
  const cols = rows > 0 ? t.cells[0].length : 0;
  if (!t.bbox || rows === 0 || cols === 0) return null;
  const off = document.createElement("canvas");
  off.width = cols;
  off.height = rows;
  const ctx = off.getContext("2d");
  if (!ctx) return null;
  const img = ctx.createImageData(cols, rows);
  let lo = 0;
  let span = 1;
  if (normalize) {
    let mn = Infinity;
    let mx = -Infinity;
    for (const row of t.cells)
      for (const v of row ?? [])
        if (v != null && Number.isFinite(v)) {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
    if (Number.isFinite(mn)) {
      lo = mn;
      span = mx - mn > 1e-12 ? mx - mn : 1;
    }
  }
  for (let gy = 0; gy < rows; gy++) {
    const row = t.cells[gy] ?? [];
    const sup = t.support?.[gy] ?? [];
    for (let gx = 0; gx < cols; gx++) {
      const s = row[gx];
      if (s == null || !Number.isFinite(s)) continue; // để trong suốt
      const w = sup[gx];
      const k = w == null || !Number.isFinite(w) ? 1 : Math.min(1, Math.max(0, w / SUPPORT_FULL));
      const [r, g, b] = ramp(normalize ? (s - lo) / span : s);
      const o = (gy * cols + gx) * 4;
      img.data[o] = r;
      img.data[o + 1] = g;
      img.data[o + 2] = b;
      img.data[o + 3] = Math.round(255 * MAX_ALPHA * k);
    }
  }
  ctx.putImageData(img, 0, 0);
  return off;
}

/** Chỉ số các điểm có x/y nhỏ nhất, lớn nhất (để suy phép biến đổi dữ liệu → màn hình). */
function extremes(points: MapPoint[]) {
  if (points.length === 0) return null;
  let iMinX = 0,
    iMaxX = 0,
    iMinY = 0,
    iMaxY = 0;
  points.forEach((p, i) => {
    if (p.x < points[iMinX].x) iMinX = i;
    if (p.x > points[iMaxX].x) iMaxX = i;
    if (p.y < points[iMinY].y) iMinY = i;
    if (p.y > points[iMaxY].y) iMaxY = i;
  });
  return { iMinX, iMaxX, iMinY, iMaxY };
}

/**
 * Lớp nền "Địa hình": canvas 2D nằm dưới canvas WebGL của scatter, vẽ lưới điểm dự báo.
 * Bám theo pan/zoom bằng cách suy phép affine (không xoay) từ vị trí màn hình của các điểm cực trị.
 */
export default function TerrainLayer({ plot, points, terrain, visible, normalize = false }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const image = useMemo(() => (terrain ? buildImage(terrain, normalize) : null), [terrain, normalize]);
  const ext = useMemo(() => extremes(points), [points]);

  const stateRef = useRef({ plot, points, terrain, visible, image, ext });
  stateRef.current = { plot, points, terrain, visible, image, ext };
  const rafRef = useRef(0);

  const draw = () => {
    rafRef.current = 0;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { plot: pl, points: pts, terrain: t, visible: vis, image: img, ext: ex } = stateRef.current;
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth;
    const cssH = canvas.clientHeight;
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!vis || !pl || !img || !ex || !t?.bbox || pts.length === 0) return;
    if (!pl.get("isPointsDrawn") || pl.get("points").length !== pts.length) return;

    let p0, p1, q0, q1;
    try {
      p0 = pl.getScreenPosition(ex.iMinX);
      p1 = pl.getScreenPosition(ex.iMaxX);
      q0 = pl.getScreenPosition(ex.iMinY);
      q1 = pl.getScreenPosition(ex.iMaxY);
    } catch {
      return;
    }
    if (!p0 || !p1 || !q0 || !q1) return;
    const dx = pts[ex.iMaxX].x - pts[ex.iMinX].x;
    const dy = pts[ex.iMaxY].y - pts[ex.iMinY].y;
    const EPS = 1e-12;
    // screen = a * raw + b (MapView dùng cùng một thang cho x và y, trục y màn hình lật).
    let ax = dx > EPS ? (p1[0] - p0[0]) / dx : NaN;
    let ay = dy > EPS ? (q1[1] - q0[1]) / dy : NaN;
    if (!Number.isFinite(ax) && Number.isFinite(ay)) ax = -ay;
    if (!Number.isFinite(ay) && Number.isFinite(ax)) ay = -ax;
    if (!Number.isFinite(ax) || !Number.isFinite(ay) || ax === 0 || ay === 0) return;
    const bx = p0[0] - ax * pts[ex.iMinX].x;
    const by = q0[1] - ay * pts[ex.iMinY].y;

    const [xmin, ymin, xmax, ymax] = t.bbox;
    const cw = (xmax - xmin) / img.width;
    const ch = (ymax - ymin) / img.height;
    // Pixel ảnh (u, v) → màn hình: X = ax*(xmin + u*cw) + bx, Y = ay*(ymin + v*ch) + by.
    ctx.setTransform(dpr * ax * cw, 0, 0, dpr * ay * ch, dpr * (ax * xmin + bx), dpr * (ay * ymin + by));
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0);
  };

  const schedule = () => {
    if (!rafRef.current) rafRef.current = requestAnimationFrame(draw);
  };

  // Theo camera và mỗi lần scatter vẽ lại (đổi dữ liệu, đổi kích thước).
  useEffect(() => {
    if (!plot) return;
    const subView = plot.subscribe("view", schedule);
    const subDraw = plot.subscribe("draw", schedule);
    return () => {
      plot.unsubscribe(subView);
      plot.unsubscribe(subDraw);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [plot]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(schedule);
    ro.observe(canvas);
    return () => {
      ro.disconnect();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(schedule, [plot, points, terrain, visible, image, ext]); // eslint-disable-line react-hooks/exhaustive-deps

  return <canvas ref={canvasRef} className="terrain-canvas" aria-hidden="true" />;
}
