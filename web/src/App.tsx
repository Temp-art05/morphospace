import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  fetchAxes,
  fetchPoints,
  fetchSimilar,
  fetchTerrain,
  type AxisDef,
  type PointsResponse,
  type SearchResult,
  type TerrainResponse,
} from "./api";
import AxisFilters, { activeFilters } from "./components/AxisFilters";
import ColorBy from "./components/ColorBy";
import CompetitorSummaryBox from "./components/CompetitorSummary";
import DynamicsPanel from "./components/DynamicsPanel";
import EcologyPanel from "./components/EcologyPanel";
import GeneratePanel from "./components/GeneratePanel";
import { EcoTerrainStatus, useEcoGrid, useEcoTerrain, type EcoMode } from "./components/EcoTerrain";
import SourceFilter from "./components/SourceFilter";
import DetailPanel from "./components/DetailPanel";
import InfoButton from "./components/InfoButton";
import MapView from "./components/MapView";
import SearchBox from "./components/SearchBox";
import { TERRAIN_GRADIENT } from "./components/TerrainLayer";
import AlertsPage from "./components/AlertsPage";
import DecidePage from "./components/DecidePage";
import JournalPage from "./components/JournalPage";
import AppWizard from "./components/AppWizard";
import { PAGES } from "./pages";
import Icon, { type IconName } from "./components/Icon";

type Ranges = Record<string, [number, number]>;

function MapPage({ nav }: { nav: ReactNode }) {
  const [colorBy, setColorBy] = useState("cluster");
  const [source, setSource] = useState<string | null>(null);
  const [axes, setAxes] = useState<AxisDef[]>([]);
  const [ranges, setRanges] = useState<Ranges>({});
  const [debouncedRanges, setDebouncedRanges] = useState<Ranges>({});
  const [data, setData] = useState<PointsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [highlight, setHighlight] = useState<{ source: "search" | "similar" | "void"; ids: string[] } | null>(
    null,
  );
  const [similarBusy, setSimilarBusy] = useState(false);
  const [similarError, setSimilarError] = useState<string | null>(null);
  const [highlightCluster, setHighlightCluster] = useState<number | null>(null);

  const [terrain, setTerrain] = useState<TerrainResponse | null>(null);
  const [terrainError, setTerrainError] = useState<string | null>(null);
  const [showTerrain, setShowTerrain] = useState(false);

  // Địa hình sinh thái (P13): tắt mặc định, chỉ tải khi bật.
  const [showEco, setShowEco] = useState(false);
  const [ecoMode, setEcoMode] = useState<EcoMode>("fitness");
  const eco = useEcoTerrain(showEco, reload);
  const ecoGrid = useEcoGrid(eco.data, ecoMode);

  // Địa hình dự báo: tải một lần (lỗi chỉ báo nhỏ, bản đồ vẫn dùng được).
  useEffect(() => {
    const ctrl = new AbortController();
    setTerrainError(null);
    fetchTerrain(ctrl.signal)
      .then((r) => setTerrain(r))
      .catch((e: Error) => {
        if (e.name === "AbortError") return;
        setTerrain(null);
        setTerrainError(e.message);
      });
    return () => ctrl.abort();
  }, [reload]);

  // Trục: tải một lần (lỗi không chặn bản đồ).
  useEffect(() => {
    fetchAxes()
      .then((r) => setAxes(r.axes))
      .catch(() => setAxes([]));
  }, [reload]);

  // Debounce bộ lọc trục.
  useEffect(() => {
    const t = window.setTimeout(() => setDebouncedRanges(ranges), 300);
    return () => window.clearTimeout(t);
  }, [ranges]);

  const filters = useMemo(() => activeFilters(debouncedRanges), [debouncedRanges]);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    fetchPoints(colorBy, filters, ctrl.signal, source)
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
  }, [colorBy, filters, source, reload]);

  const points = useMemo(() => data?.points ?? [], [data]);
  // Tô một cụm (từ khối "Vùng đang nóng") được ưu tiên hơn kết quả tìm/giống.
  const clusterIds = useMemo(
    () => (highlightCluster == null ? null : points.filter((p) => p.cluster === highlightCluster).map((p) => p.id)),
    [points, highlightCluster],
  );
  const highlightIds = useMemo(() => clusterIds ?? highlight?.ids ?? [], [clusterIds, highlight]);

  const similarReq = useRef(0);
  const onSimilar = useCallback(async (id: string) => {
    const req = ++similarReq.current;
    setSimilarBusy(true);
    setSimilarError(null);
    try {
      const r = await fetchSimilar(id);
      if (req !== similarReq.current) return;
      setHighlightCluster(null);
      setHighlight({ source: "similar", ids: r.results.map((x) => x.id) });
    } catch (e) {
      if (req === similarReq.current) setSimilarError((e as Error).message);
    } finally {
      if (req === similarReq.current) setSimilarBusy(false);
    }
  }, []);

  const onSearchResults = useCallback((results: SearchResult[] | null) => {
    if (results) setHighlightCluster(null);
    setHighlight(results ? { source: "search", ids: results.map((r) => r.id) } : null);
  }, []);

  const onSelect = useCallback((id: string | null) => {
    setSelectedId(id);
    setSimilarError(null);
    if (id === null) {
      setHighlight(null);
      setHighlightCluster(null);
    }
  }, []);

  const onHighlightCluster = useCallback((c: number | null) => {
    setHighlightCluster(c);
    if (c !== null) setHighlight(null);
  }, []);

  const isEmpty = !loading && !error && data !== null && (data.space === null || data.points.length === 0);
  const hasFilters = filters.length > 0;
  const terrainHasData = !!terrain && terrain.bbox !== null && terrain.cells.length > 0;
  const terrainStale =
    terrainHasData && !!data?.space && terrain?.space_id != null && terrain.space_id !== data.space.id;

  return (
    <div className="app">
      <header className="topbar">
        <h1>Morphospace</h1>
        <span className="subtitle">Bản đồ creative</span>
        {nav}
        {data?.space && (
          <span className="space-meta muted small">
            {data.space.n.toLocaleString("vi-VN")} creative · {data.space.method} · dựng{" "}
            {new Date(data.space.created_at).toLocaleString("vi-VN")}
          </span>
        )}
      </header>

      {error && (
        <div className="banner error" role="alert">
          <span>Lỗi API: {error}</span>
          <button type="button" onClick={() => setReload((n) => n + 1)} aria-label="Thử tải lại bản đồ">
            Thử lại
          </button>
        </div>
      )}

      <main className="layout">
        <section className="panel map-panel" aria-label="Bản đồ creative">
          <header className="panel-head">
            <h2>Bản đồ</h2>
            <InfoButton id="space.map" label="Bản đồ creative" />
            {clusterIds ? (
              <span className="muted small">
                Cụm {highlightCluster}: {clusterIds.length} creative
              </span>
            ) : highlight && (
              <span className="muted small">
                {highlight.source === "search"
                  ? "Kết quả tìm"
                  : highlight.source === "void"
                    ? "Creative mẫu của vùng trống"
                    : "Creative giống"}
                : {highlight.ids.length}
              </span>
            )}
            {loading && <span className="muted small">Đang tải…</span>}
            <span className="panel-head-right">
              <label className="toggle small">
                <input
                  type="checkbox"
                  checked={showTerrain}
                  onChange={(e) => setShowTerrain(e.target.checked)}
                  aria-label="Bật/tắt lớp địa hình dự báo"
                />
                Địa hình
              </label>
              <InfoButton id="predict.terrain" label="Địa hình dự báo" />
              <label className="toggle small">
                <input
                  type="checkbox"
                  checked={showEco}
                  onChange={(e) => setShowEco(e.target.checked)}
                  aria-label="Bật/tắt lớp địa hình sinh thái theo tuần"
                />
                Sinh thái
              </label>
              <InfoButton id="ecology.terrain" label="Địa hình sinh thái theo tuần" />
            </span>
          </header>
          <div className="map-area">
            <MapView
              points={points}
              selectedId={selectedId}
              highlightIds={highlightIds}
              onSelect={onSelect}
              terrain={terrain}
              showTerrain={showTerrain}
              ecoTerrain={ecoGrid}
              showEcoTerrain={showEco}
            />
            {showEco && (
              <EcoTerrainStatus
                data={eco.data}
                error={eco.error}
                loading={eco.loading}
                mode={ecoMode}
                onMode={setEcoMode}
                onWeek={eco.setWeek}
                onRetry={eco.retry}
                spaceId={data?.space?.id ?? null}
              />
            )}
            {showTerrain && (
              <div className="terrain-status small">
                {terrainError ? (
                  <span className="terrain-error" role="status">
                    Không tải được địa hình: {terrainError}
                  </span>
                ) : terrain === null ? (
                  <span className="muted">Đang tải địa hình…</span>
                ) : !terrainHasData ? (
                  <span className="muted">
                    {terrain.reason === "no_space" ? (
                      "Chưa có bản đồ"
                    ) : terrain.reason === "no_terrain" ? (
                      <>
                        Đã có mô hình nhưng chưa chấm điểm cho bản đồ này, chạy <code>ms predict score</code>
                      </>
                    ) : (
                      <>
                        Chưa có mô hình dự báo, chạy <code>ms predict train</code>
                      </>
                    )}
                  </span>
                ) : (
                  <div className="terrain-legend" aria-label="Chú thích địa hình: điểm dự báo thấp đến cao">
                    <div className="legend-label">Điểm dự báo</div>
                    <div className="legend-ramp" style={{ background: TERRAIN_GRADIENT }} />
                    <div className="legend-range">
                      <span>thấp</span>
                      <span>cao</span>
                    </div>
                    <div className="muted">Vùng mờ = ít dữ liệu</div>
                    {terrainStale && <div className="terrain-error">Địa hình dựng cho bản đồ khác; chạy lại dự báo.</div>}
                  </div>
                )}
              </div>
            )}
            {isEmpty && (
              <div className="map-overlay">
                {hasFilters && data?.space ? (
                  <p>Không creative nào khớp bộ lọc trục. Nới khoảng lọc hoặc bấm "Bỏ lọc".</p>
                ) : (
                  <div>
                    <p>
                      Chưa có bản đồ. Chạy <code>ms perceive run</code> rồi <code>ms space build</code>.
                    </p>
                    {data?.hint && <p className="muted small">{data.hint}</p>}
                  </div>
                )}
              </div>
            )}
            {loading && !data && <div className="map-overlay">Đang tải bản đồ…</div>}
          </div>
        </section>

        <aside className="sidebar">
          <SearchBox onResults={onSearchResults} />

          <section className="panel" aria-label="Tô màu và lọc">
            <header className="panel-head">
              <h2>Tô màu &amp; lọc</h2>
              <InfoButton id="space.points" label="Tô màu và lọc theo trục" />
            </header>
            <SourceFilter value={source} onChange={setSource} />
            <ColorBy value={colorBy} axes={axes} legend={data?.legend ?? null} onChange={setColorBy} />
            <details className="filters" open={hasFilters}>
              <summary>Lọc theo trục (0–1)</summary>
              <AxisFilters
                axes={axes}
                ranges={ranges}
                onChange={(name, r) => setRanges((prev) => ({ ...prev, [name]: r }))}
                onReset={() => setRanges({})}
              />
            </details>
          </section>

          <DynamicsPanel
            reload={reload}
            highlightCluster={highlightCluster}
            onHighlightCluster={onHighlightCluster}
            selectedId={selectedId}
            onSelectCreative={onSelect}
          />

          <EcologyPanel reload={reload} />

          <GeneratePanel
            reload={reload}
            onHighlight={(ids) => {
              setHighlightCluster(null);
              setHighlight(ids ? { source: "void", ids } : null);
            }}
          />

          <CompetitorSummaryBox reload={reload} />

          {selectedId ? (
            <DetailPanel
              id={selectedId}
              similarBusy={similarBusy}
              similarError={similarError}
              similarCount={highlight?.source === "similar" ? highlight.ids.length : null}
              onSimilar={onSimilar}
            />
          ) : (
            <section className="panel" aria-label="Chi tiết creative">
              <header className="panel-head">
                <h2>Chi tiết creative</h2>
                <InfoButton id="space.creative" label="Chi tiết creative" />
              </header>
              <p className="muted">Bấm vào một điểm trên bản đồ để xem creative, tag, trục và số liệu.</p>
            </section>
          )}
        </aside>
      </main>
    </div>
  );
}

type PageId = (typeof PAGES)[number]["id"];

const TAB_LABELS: Record<PageId, string> = {
  map: "Bản đồ",
  decide: "Quyết định",
  alerts: "Cảnh báo",
  journal: "Sổ quyết định",
  apps: "App mới",
};

const TAB_ICONS: Record<PageId, IconName> = {
  map: "map",
  decide: "decide",
  alerts: "bell",
  journal: "book",
  apps: "plusApp",
};

// Điều hướng bằng hash (#/decide…), vì server tĩnh không trả SPA fallback cho /decide.
function pageFromHash(hash: string): PageId {
  const found = PAGES.find((p) => p.path.startsWith("#") && p.path === hash);
  return found ? found.id : "map";
}

function TabBar({ current }: { current: PageId }) {
  return (
    <nav aria-label="Trang" className="tabs">
      {PAGES.map((p) => (
        <a
          key={p.id}
          href={p.path === "/" ? "#/" : p.path}
          className={`tab${p.id === current ? " active" : ""}`}
          aria-current={p.id === current ? "page" : undefined}
        >
          <Icon name={TAB_ICONS[p.id]} size={17} />
          {TAB_LABELS[p.id]}
        </a>
      ))}
    </nav>
  );
}

export default function App() {
  const [page, setPage] = useState<PageId>(() => pageFromHash(window.location.hash));

  useEffect(() => {
    const onHash = () => setPage(pageFromHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const nav = <TabBar current={page} />;
  if (page === "map") return <MapPage nav={nav} />;

  return (
    <div className="app">
      <header className="topbar">
        <h1>Morphospace</h1>
        <span className="subtitle">{TAB_LABELS[page]}</span>
        {nav}
      </header>
      <main className="page">
        <div className="page-inner">
          {page === "decide" ? (
            <DecidePage />
          ) : page === "alerts" ? (
            <AlertsPage />
          ) : page === "apps" ? (
            <AppWizard />
          ) : (
            <JournalPage />
          )}
        </div>
      </main>
    </div>
  );
}
