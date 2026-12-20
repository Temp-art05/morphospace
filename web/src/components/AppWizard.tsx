import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import {
  ApiError,
  appPackFileUrl,
  createApp,
  createAppPack,
  fetchAppCompetitors,
  fetchAppPack,
  fetchAppProfile,
  fetchAppRun,
  fetchApps,
  mediaThumbUrl,
  postAppCompetitors,
  postAppProfile,
  startAppRun,
  type AppImage,
  type AppRow,
  type AppsResponse,
  type CompetitorCand,
  type PackResponse,
  type Platform,
  type ProfileFields,
  type ProfileResponse,
  type RunResponse,
  type RunStepKey,
  type StepStatus,
} from "../api";
import CycleDiagram from "./CycleDiagram";
import InfoButton from "./InfoButton";

type WizStep = 1 | 2 | 3 | 4 | 5;

const WIZ_STEPS: { n: WizStep; label: string }[] = [
  { n: 1, label: "Thêm app" },
  { n: 2, label: "Hồ sơ" },
  { n: 3, label: "Đối thủ" },
  { n: 4, label: "Chạy" },
  { n: 5, label: "Kết quả" },
];

const LAST_APP_KEY = "morphospace.apps.last";
const MAX_IMAGES = 6;
const MAX_IMAGE_BYTES = 3 * 1024 * 1024;
const POLL_MS = 2000;

function readLastApp(): string | null {
  try {
    return window.localStorage.getItem(LAST_APP_KEY);
  } catch {
    return null;
  }
}

function writeLastApp(id: string | null) {
  try {
    if (id) window.localStorage.setItem(LAST_APP_KEY, id);
    else window.localStorage.removeItem(LAST_APP_KEY);
  } catch {
    /* bộ nhớ trình duyệt bị chặn: bỏ qua */
  }
}

/** Thông điệp lỗi cho người dùng: detail của API (+ hint nếu có). */
function errText(e: unknown): string {
  if (e instanceof ApiError) return e.hint ? `${e.detail} (${e.hint})` : e.detail;
  return e instanceof Error ? e.message : String(e);
}

function isAbort(e: unknown): boolean {
  return e instanceof Error && e.name === "AbortError";
}

function ErrorBanner({ msg, onRetry }: { msg: string; onRetry?: () => void }) {
  return (
    <div className="banner error" role="alert">
      <span>{msg}</span>
      {onRetry && (
        <button type="button" onClick={onRetry}>
          Thử lại
        </button>
      )}
    </div>
  );
}

function Hint({ children, hint }: { children: ReactNode; hint?: string | null }) {
  return (
    <div className="banner hint">
      <div>
        {children}
        {hint && <div className="hint-cmd">{hint}</div>}
      </div>
    </div>
  );
}

function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function fmtTime(s: string | null | undefined): string {
  if (!s) return "—";
  const d = new Date(s);
  return Number.isNaN(d.getTime()) ? s : d.toLocaleString("vi-VN");
}

// ───────────────────────── ① Thêm app ─────────────────────────

function readImage(file: File): Promise<AppImage> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => {
      const s = String(r.result ?? "");
      const i = s.indexOf(",");
      resolve({ name: file.name, data_b64: i >= 0 ? s.slice(i + 1) : s });
    };
    r.onerror = () => reject(new Error(`Không đọc được ảnh ${file.name}`));
    r.readAsDataURL(file);
  });
}

const RUN_LABEL: Record<string, string> = { running: "đang chạy", done: "xong", failed: "lỗi" };

function nextStepFor(a: AppRow): WizStep {
  if (a.profile_status !== "confirmed") return 2;
  if (a.n_selected === 0) return 3;
  if (a.last_run?.status === "done") return 5;
  return 4;
}

function AddStep({ onPick }: { onPick: (id: string, next: WizStep) => void }) {
  const [mode, setMode] = useState<"store" | "manual">("store");
  const [ref, setRef] = useState("");
  const [platform, setPlatform] = useState<"" | Platform>("");
  const [owned, setOwned] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<string[]>([]);

  const [list, setList] = useState<AppsResponse | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setListError(null);
    fetchApps(ctrl.signal)
      .then(setList)
      .catch((e) => {
        if (!isAbort(e)) setListError(errText(e));
      });
    return () => ctrl.abort();
  }, [reload]);

  const onFiles = (fl: FileList | null) => {
    setError(null);
    const picked = Array.from(fl ?? []);
    if (picked.length > MAX_IMAGES) setError(`Tối đa ${MAX_IMAGES} ảnh, đã lấy ${MAX_IMAGES} ảnh đầu.`);
    const big = picked.find((f) => f.size > MAX_IMAGE_BYTES);
    if (big) {
      setError(`Ảnh ${big.name} lớn hơn 3 MB.`);
      setFiles([]);
      return;
    }
    setFiles(picked.slice(0, MAX_IMAGES));
  };

  const canSubmit = mode === "store" ? ref.trim() !== "" : name.trim() !== "" && description.trim() !== "";

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit || busy) return;
    setBusy(true);
    setError(null);
    setMessages([]);
    try {
      const body =
        mode === "store"
          ? { ref: ref.trim(), owned, ...(platform ? { platform } : {}) }
          : {
              name: name.trim(),
              description: description.trim(),
              owned,
              ...(platform ? { platform } : {}),
              ...(files.length ? { images: await Promise.all(files.map(readImage)) } : {}),
            };
      const r = await createApp(body);
      setMessages(r.messages);
      setReload((n) => n + 1);
      onPick(r.app_id, 2);
    } catch (err) {
      setError(errText(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="panel" aria-label="Thêm app">
      <header className="panel-head">
        <h2>
          <span className="step-num">1</span>Thêm app</h2>
        <InfoButton id="app.add" label="Thêm app" />
      </header>

      <div className="wiz-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={mode === "store"}
          className={`chip${mode === "store" ? " active" : ""}`}
          onClick={() => setMode("store")}
        >
          Đã có trên store
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "manual"}
          className={`chip${mode === "manual" ? " active" : ""}`}
          onClick={() => setMode("manual")}
        >
          Chưa lên store
        </button>
      </div>

      <form className="wiz-form" onSubmit={submit}>
        {mode === "store" ? (
          <label className="wiz-field">
            <span>Link hoặc ID trên store</span>
            <input
              value={ref}
              onChange={(e) => setRef(e.target.value)}
              placeholder="https://apps.apple.com/…/id123456789 hoặc com.studio.game"
              autoFocus
            />
          </label>
        ) : (
          <>
            <label className="wiz-field">
              <span>Tên app</span>
              <input value={name} onChange={(e) => setName(e.target.value)} />
            </label>
            <label className="wiz-field">
              <span>Mô tả</span>
              <textarea rows={5} value={description} onChange={(e) => setDescription(e.target.value)} />
            </label>
            <label className="wiz-field">
              <span>Ảnh (tối đa {MAX_IMAGES}, mỗi ảnh ≤ 3 MB)</span>
              <input
                type="file"
                accept="image/png,image/jpeg,image/webp"
                multiple
                onChange={(e) => onFiles(e.target.files)}
              />
              {files.length > 0 && <span className="muted small">{files.map((f) => f.name).join(", ")}</span>}
            </label>
          </>
        )}
        <div className="wiz-row">
          <label className="wiz-inline">
            Nền tảng
            <select value={platform} onChange={(e) => setPlatform(e.target.value as "" | Platform)}>
              <option value="">Tự nhận</option>
              <option value="ios">iOS</option>
              <option value="android">Android</option>
            </select>
          </label>
          <label className="wiz-inline">
            <input type="checkbox" checked={owned} onChange={(e) => setOwned(e.target.checked)} />
            App của mình
          </label>
          <button type="submit" className="primary" disabled={!canSubmit || busy}>
            {busy ? "Đang thêm…" : "Thêm app"}
          </button>
        </div>
      </form>
      {error && <ErrorBanner msg={error} />}
      {messages.length > 0 && (
        <ul className="muted small">
          {messages.map((m, i) => (
            <li key={i}>{m}</li>
          ))}
        </ul>
      )}

      <h3>App đã thêm</h3>
      {listError ? (
        <ErrorBanner msg={`Không tải được danh sách app: ${listError}`} onRetry={() => setReload((n) => n + 1)} />
      ) : !list ? (
        <p className="muted small">Đang tải…</p>
      ) : list.items.length === 0 ? (
        <Hint hint={list.hint}>Chưa có app nào. Dán link store ở trên để bắt đầu.</Hint>
      ) : (
        <div className="wiz-scroll">
          <table className="metrics">
            <thead>
              <tr>
                <th></th>
                <th>App</th>
                <th>Thể loại</th>
                <th>Hồ sơ</th>
                <th>Đối thủ</th>
                <th>Lần chạy</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {list.items.map((a) => (
                <tr key={a.id}>
                  <td>
                    {a.icon_sha ? (
                      <img className="wiz-icon" src={mediaThumbUrl(a.icon_sha)} alt="" />
                    ) : (
                      <span className="wiz-icon" />
                    )}
                  </td>
                  <td>
                    <div>{a.name ?? a.id}</div>
                    <div className="muted">
                      {[a.platform, a.developer, a.owned ? "của mình" : null].filter(Boolean).join(" · ")}
                    </div>
                  </td>
                  <td>{a.genre_path ?? "—"}</td>
                  <td>{a.profile_status === "confirmed" ? "đã xác nhận" : a.profile_status === "draft" ? "nháp" : "—"}</td>
                  <td>{a.n_selected}</td>
                  <td>{a.last_run ? RUN_LABEL[a.last_run.status] ?? a.last_run.status : "—"}</td>
                  <td>
                    <button type="button" onClick={() => onPick(a.id, nextStepFor(a))}>
                      Tiếp tục
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// ───────────────────────── ② Hồ sơ ─────────────────────────

const FIELD_LABEL: Record<string, string> = {
  genre_path: "Thể loại",
  features: "Tính năng",
  audience: "Đối tượng",
  usp: "Điểm khác biệt (USP)",
  keywords: "Từ khoá",
  tone: "Giọng điệu",
  monetization_hint: "Kiếm tiền",
};

const AUD_LABEL: Record<string, string> = {
  segments: "Phân khúc",
  age_band: "Nhóm tuổi",
  interests: "Sở thích",
  motivations: "Động cơ",
  languages: "Ngôn ngữ",
};

const LIST_FIELDS = ["features", "usp", "keywords"] as const;
const AUD_LIST = ["segments", "interests", "motivations", "languages"] as const;
const DEFAULT_FIELDS = ["genre_path", "features", "audience", "usp", "keywords", "tone", "monetization_hint"];

/** Bản nháp form: trường danh sách giữ dạng chuỗi "a, b, c". */
interface Draft {
  genre_path: string;
  features: string;
  usp: string;
  keywords: string;
  tone: string;
  monetization_hint: string;
  audience: { segments: string; age_band: string; interests: string; motivations: string; languages: string };
}

const joinList = (v: unknown): string => (Array.isArray(v) ? v.map(String).join(", ") : v == null ? "" : String(v));
const splitList = (s: string): string[] =>
  s
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);
const sameList = (a: string[], b: unknown) =>
  Array.isArray(b) && a.length === b.length && a.every((x, i) => x === String(b[i]));

function toDraft(f: ProfileFields): Draft {
  const a = f.audience ?? ({} as ProfileFields["audience"]);
  return {
    genre_path: f.genre_path ?? "",
    features: joinList(f.features),
    usp: joinList(f.usp),
    keywords: joinList(f.keywords),
    tone: f.tone ?? "",
    monetization_hint: f.monetization_hint ?? "",
    audience: {
      segments: joinList(a.segments),
      age_band: a.age_band ?? "",
      interests: joinList(a.interests),
      motivations: joinList(a.motivations),
      languages: joinList(a.languages),
    },
  };
}

/** Chỉ các trường đã sửa (audience gửi cả cụm nếu có một mục con đổi). */
function diffEdits(orig: ProfileFields, d: Draft): Partial<ProfileFields> {
  const out: Partial<ProfileFields> = {};
  if (d.genre_path !== (orig.genre_path ?? "")) out.genre_path = d.genre_path;
  for (const k of LIST_FIELDS) {
    const v = splitList(d[k]);
    if (!sameList(v, orig[k])) out[k] = v;
  }
  if (d.tone !== (orig.tone ?? "")) out.tone = d.tone;
  if (d.monetization_hint !== (orig.monetization_hint ?? "")) out.monetization_hint = d.monetization_hint;
  const oa = orig.audience ?? ({} as ProfileFields["audience"]);
  const na = {
    segments: splitList(d.audience.segments),
    age_band: d.audience.age_band,
    interests: splitList(d.audience.interests),
    motivations: splitList(d.audience.motivations),
    languages: splitList(d.audience.languages),
  };
  const audChanged = na.age_band !== (oa.age_band ?? "") || AUD_LIST.some((k) => !sameList(na[k], oa[k]));
  if (audChanged) out.audience = na;
  return out;
}

function ConfidenceBar({ value }: { value: number | undefined }) {
  if (value == null || !Number.isFinite(value)) return <span className="muted small">độ tin: —</span>;
  const v = Math.max(0, Math.min(1, value));
  const cls = v < 0.5 ? "low" : v < 0.75 ? "mid" : "high";
  return (
    <span className="wiz-conf" title={`Độ tin cậy ${Math.round(v * 100)} %`}>
      <span className="wiz-conf-bar">
        <span className={`wiz-conf-fill ${cls}`} style={{ width: `${v * 100}%` }} />
      </span>
      <span className="muted small">{Math.round(v * 100)} %</span>
    </span>
  );
}

function ProfileStep({ appId, onNext }: { appId: string; onNext: () => void }) {
  const [data, setData] = useState<ProfileResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [busy, setBusy] = useState<"build" | "confirm" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    setData(null);
    fetchAppProfile(appId, ctrl.signal)
      .then((r) => {
        setData(r);
        setDraft(r.profile ? toDraft(r.profile.fields) : null);
      })
      .catch((e) => {
        if (!isAbort(e)) setError(errText(e));
      });
    return () => ctrl.abort();
  }, [appId, reload]);

  const build = async () => {
    setBusy("build");
    setActionError(null);
    try {
      await postAppProfile(appId, { action: "build" });
      setReload((n) => n + 1);
    } catch (e) {
      setActionError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const profile = data?.profile ?? null;
  const edits = useMemo(() => (profile && draft ? diffEdits(profile.fields, draft) : {}), [profile, draft]);
  const nEdits = Object.keys(edits).length;

  const confirm = async () => {
    setBusy("confirm");
    setActionError(null);
    try {
      await postAppProfile(appId, nEdits ? { action: "confirm", edits } : { action: "confirm" });
      onNext();
    } catch (e) {
      setActionError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const fields = data?.fields?.length ? data.fields : DEFAULT_FIELDS;
  const taxonomy = data?.taxonomy ?? [];

  const set = (k: keyof Omit<Draft, "audience">, v: string) => setDraft((d) => (d ? { ...d, [k]: v } : d));
  const setAud = (k: keyof Draft["audience"], v: string) =>
    setDraft((d) => (d ? { ...d, audience: { ...d.audience, [k]: v } } : d));

  const renderField = (f: string, d: Draft): ReactNode => {
    if (f === "genre_path") {
      const opts = taxonomy.includes(d.genre_path) || !d.genre_path ? taxonomy : [d.genre_path, ...taxonomy];
      return (
        <select value={d.genre_path} onChange={(e) => set("genre_path", e.target.value)}>
          {opts.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>
      );
    }
    if (f === "audience") {
      return (
        <div className="wiz-aud">
          {(Object.keys(AUD_LABEL) as (keyof Draft["audience"])[]).map((k) => (
            <label key={k} className="wiz-field">
              <span className="muted small">
                {AUD_LABEL[k]}
                {k !== "age_band" && " (cách nhau bằng dấu phẩy)"}
              </span>
              <input value={d.audience[k]} onChange={(e) => setAud(k, e.target.value)} />
            </label>
          ))}
        </div>
      );
    }
    if (f === "features" || f === "usp" || f === "keywords" || f === "tone" || f === "monetization_hint") {
      return (
        <input
          value={d[f]}
          onChange={(e) => set(f, e.target.value)}
          placeholder={(LIST_FIELDS as readonly string[]).includes(f) ? "cách nhau bằng dấu phẩy" : undefined}
        />
      );
    }
    return <span className="muted small">—</span>;
  };

  return (
    <section className="panel" aria-label="Hồ sơ app">
      <header className="panel-head">
        <h2>
          <span className="step-num">2</span>Hồ sơ app</h2>
        <InfoButton id="app.profile" label="Hồ sơ app" />
        {profile && (
          <span className="muted small">
            bản {profile.version} · {profile.status === "confirmed" ? "đã xác nhận" : "nháp"} · {profile.backend}
            {profile.model ? ` (${profile.model})` : ""}
          </span>
        )}
      </header>

      {error ? (
        <ErrorBanner msg={`Không tải được hồ sơ: ${error}`} onRetry={() => setReload((n) => n + 1)} />
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : !profile || !draft ? (
        <>
          <Hint hint={data.hint}>App chưa có hồ sơ. Bấm "Dựng hồ sơ" để máy đọc mô tả và ảnh rồi điền sẵn.</Hint>
          <button type="button" className="primary" onClick={build} disabled={busy !== null}>
            {busy === "build" ? "Đang dựng…" : "Dựng hồ sơ"}
          </button>
        </>
      ) : (
        <>
          <p className="muted small">Kiểm tra và sửa nếu cần. Thanh màu là độ tin cậy của máy; thấp thì nên xem kỹ.</p>
          <div className="wiz-profile">
            {fields.map((f) => (
              <div key={f} className="wiz-prow">
                <div className="wiz-plabel">
                  <strong>{FIELD_LABEL[f] ?? f}</strong>
                  <ConfidenceBar value={profile.confidence[f]} />
                </div>
                <div className="wiz-pinput">{renderField(f, draft)}</div>
              </div>
            ))}
          </div>
          <div className="wiz-row">
            <button type="button" className="primary" onClick={confirm} disabled={busy !== null}>
              {busy === "confirm" ? "Đang lưu…" : "Xác nhận"}
            </button>
            <span className="muted small">{nEdits ? `${nEdits} trường đã sửa` : "Chưa sửa gì"}</span>
            <button type="button" onClick={build} disabled={busy !== null}>
              {busy === "build" ? "Đang dựng…" : "Dựng lại"}
            </button>
          </div>
        </>
      )}
      {actionError && <ErrorBanner msg={actionError} />}
    </section>
  );
}

// ───────────────────────── ③ Đối thủ ─────────────────────────

const SOURCE_LABEL: Record<string, string> = { diandian: "Diandian", adlib: "Ad Library", similar: "Giống" };

function CompetitorsStep({ appId, onNext }: { appId: string; onNext: () => void }) {
  const [items, setItems] = useState<CompetitorCand[] | null>(null);
  const [hint, setHint] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState<"rank" | "select" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notes, setNotes] = useState<string[]>([]);

  const applyItems = useCallback((list: CompetitorCand[]) => {
    setItems(list);
    const sel = list.filter((c) => c.selected).map((c) => c.cand_key);
    // Chưa chọn ai ⇒ tick sẵn top 5 (danh sách đã sắp điểm giảm dần).
    setPicked(new Set(sel.length ? sel : list.slice(0, 5).map((c) => c.cand_key)));
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    setItems(null);
    fetchAppCompetitors(appId, ctrl.signal)
      .then((r) => {
        setHint(r.hint);
        applyItems(r.items);
      })
      .catch((e) => {
        if (!isAbort(e)) setError(errText(e));
      });
    return () => ctrl.abort();
  }, [appId, reload, applyItems]);

  const rank = async () => {
    setBusy("rank");
    setActionError(null);
    try {
      const r = await postAppCompetitors(appId, { action: "rank" });
      setNotes(r.notes);
      applyItems(r.items);
    } catch (e) {
      setActionError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const save = async () => {
    setBusy("select");
    setActionError(null);
    try {
      const r = await postAppCompetitors(appId, { action: "select", keys: Array.from(picked) });
      setNotes(r.notes);
      applyItems(r.items);
      onNext();
    } catch (e) {
      setActionError(errText(e));
    } finally {
      setBusy(null);
    }
  };

  const toggle = (k: string) =>
    setPicked((s) => {
      const n = new Set(s);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });

  return (
    <section className="panel" aria-label="Chọn đối thủ">
      <header className="panel-head">
        <h2>
          <span className="step-num">3</span>Chọn đối thủ</h2>
        <InfoButton id="app.competitors" label="Chọn đối thủ" />
        {items && items.length > 0 && <span className="muted small">đã tick {picked.size}/{items.length}</span>}
      </header>

      <div className="wiz-row">
        <button type="button" onClick={rank} disabled={busy !== null}>
          {busy === "rank" ? "Đang tìm…" : "Tìm đối thủ"}
        </button>
      </div>

      {error ? (
        <ErrorBanner msg={`Không tải được đối thủ: ${error}`} onRetry={() => setReload((n) => n + 1)} />
      ) : !items ? (
        <p className="muted small">Đang tải…</p>
      ) : items.length === 0 ? (
        <Hint hint={hint}>Chưa có ứng viên đối thủ. Bấm "Tìm đối thủ".</Hint>
      ) : (
        <>
          <div className="wiz-scroll">
            <table className="metrics">
              <thead>
                <tr>
                  <th>Chọn</th>
                  <th>App / nhà quảng cáo</th>
                  <th>Điểm</th>
                  <th>Nguồn</th>
                  <th>Số ad</th>
                </tr>
              </thead>
              <tbody>
                {items.map((c) => (
                  <tr key={c.cand_key} className={picked.has(c.cand_key) ? "selected" : undefined}>
                    <td>
                      <input
                        type="checkbox"
                        checked={picked.has(c.cand_key)}
                        onChange={() => toggle(c.cand_key)}
                        aria-label={`Chọn ${c.name ?? c.cand_key}`}
                      />
                    </td>
                    <td>
                      <div>{c.name ?? c.store_id ?? c.cand_key}</div>
                      {(c.advertiser || c.platform) && (
                        <div className="muted">{[c.advertiser, c.platform].filter(Boolean).join(" · ")}</div>
                      )}
                    </td>
                    <td
                      title={Object.entries(c.score_parts)
                        .map(([k, v]) => `${SOURCE_LABEL[k] ?? k}: ${Number(v).toFixed(2)}`)
                        .join(", ")}
                    >
                      {c.score.toFixed(2)}
                    </td>
                    <td>{c.sources.map((s) => SOURCE_LABEL[s] ?? s).join(", ") || "—"}</td>
                    <td>{c.n_ads}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="wiz-row">
            <button type="button" className="primary" onClick={save} disabled={busy !== null || picked.size === 0}>
              {busy === "select" ? "Đang lưu…" : "Lưu lựa chọn"}
            </button>
          </div>
        </>
      )}
      {notes.length > 0 && (
        <ul className="muted small">
          {notes.map((m, i) => (
            <li key={i}>{m}</li>
          ))}
        </ul>
      )}
      {actionError && <ErrorBanner msg={actionError} />}
    </section>
  );
}

// ───────────────────────── ④ Chạy ─────────────────────────

const STEP_STATUS: Record<StepStatus, string> = {
  pending: "chờ",
  running: "đang chạy",
  done: "xong",
  cached: "dùng lại",
  skipped: "bỏ qua",
  failed: "lỗi",
  blocked: "bị chặn",
};

function RunStep({ appId, onNext }: { appId: string; onNext: () => void }) {
  const [data, setData] = useState<RunResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [conflict, setConflict] = useState<string | null>(null);
  const [lastFrom, setLastFrom] = useState<RunStepKey | undefined>(undefined);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchAppRun(appId, ctrl.signal)
      .then((r) => {
        setData(r);
        setError(null);
      })
      .catch((e) => {
        if (!isAbort(e)) setError(errText(e));
      });
    return () => ctrl.abort();
  }, [appId, tick]);

  // Poll 2 s khi đang chạy; dọn timer khi rời trang.
  const running = !!data?.running;
  useEffect(() => {
    if (!running) return;
    const t = window.setTimeout(() => setTick((n) => n + 1), POLL_MS);
    return () => window.clearTimeout(t);
  }, [running, data]);

  const start = async (from?: RunStepKey, yes?: boolean) => {
    setBusy(true);
    setActionError(null);
    setConflict(null);
    setLastFrom(from);
    try {
      await startAppRun(appId, { ...(from ? { from } : {}), ...(yes ? { yes: true } : {}) });
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setConflict(e.detail);
      else setActionError(errText(e));
    } finally {
      setBusy(false);
      setTick((n) => n + 1);
    }
  };

  const steps = data?.steps ?? [];
  const current = steps.find((s) => s.status === "running")?.step_no ?? -1;
  const cycleSteps = steps.map((s) => ({ step: s.step_no, key: s.step, title: s.title }));
  const usd = steps.reduce((a, s) => a + (Number.isFinite(s.usd) ? s.usd : 0), 0);

  return (
    <section className="panel" aria-label="Chạy quy trình">
      <header className="panel-head">
        <h2>
          <span className="step-num">4</span>Chạy quy trình</h2>
        <InfoButton id="app.run" label="Chạy cả quy trình" />
        {data?.status && (
          <span className="muted small">
            {RUN_LABEL[data.status] ?? data.status}
            {usd > 0 && ` · ${usd.toFixed(2)} USD`}
          </span>
        )}
      </header>

      <div className="wiz-row">
        <button type="button" className="primary" onClick={() => start()} disabled={busy || running}>
          {busy ? "Đang gửi…" : "Chạy cả quy trình"}
        </button>
        {running && <span className="muted small">Quy trình đang chạy, tự cập nhật mỗi 2 giây…</span>}
        {data?.status === "done" && (
          <button type="button" onClick={onNext}>
            Xem kết quả →
          </button>
        )}
      </div>

      {conflict && (
        <div className="banner hint" role="status">
          <div>
            {running ? "Quy trình đang chạy, đợi xong rồi chạy lại." : conflict}
            {!running && (
              <div>
                <button type="button" onClick={() => start(lastFrom, true)} disabled={busy}>
                  Vẫn chạy
                </button>
              </div>
            )}
          </div>
        </div>
      )}
      {actionError && <ErrorBanner msg={actionError} />}

      {error && !data ? (
        <ErrorBanner msg={`Không tải được tiến độ: ${error}`} onRetry={() => setTick((n) => n + 1)} />
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : (
        <>
          {error && <p className="error-text small">Mất kết nối khi cập nhật: {error}</p>}
          {!data.run_id && <Hint hint={data.hint}>Chưa chạy lần nào. Bấm "Chạy cả quy trình".</Hint>}
          <CycleDiagram steps={cycleSteps} current={current} />
          <div className="wiz-scroll">
            <table className="metrics">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Bước</th>
                  <th>Trạng thái</th>
                  <th>Ghi chú</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {steps.map((s) => (
                  <tr key={s.step} className={s.status === "running" ? "selected" : undefined}>
                    <td>{s.step_no}</td>
                    <td>{s.title}</td>
                    <td>
                      <span className={`wiz-status ${s.status}`}>{STEP_STATUS[s.status] ?? s.status}</span>
                    </td>
                    <td className="muted">
                      {s.reason ?? ""}
                      {s.usd > 0 && ` (${s.usd.toFixed(2)} USD)`}
                    </td>
                    <td>
                      <button type="button" onClick={() => start(s.step)} disabled={busy || running}>
                        Chạy lại từ đây
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}

// ───────────────────────── ⑤ Kết quả ─────────────────────────

/** Chữ đậm **x** và `code` trong một dòng. */
function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) return <code key={i}>{part.slice(1, -1)}</code>;
    return part;
  });
}

/** Render markdown tối giản: #/##/###, đoạn văn, danh sách "-", bảng "|" để nguyên dạng. */
function SimpleMarkdown({ md }: { md: string }) {
  const out: ReactNode[] = [];
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  let i = 0;
  let k = 0;
  while (i < lines.length) {
    const line = lines[i];
    const t = line.trim();
    if (t === "") {
      i++;
      continue;
    }
    const h = /^(#{1,6})\s+(.*)$/.exec(t);
    if (h) {
      const level = Math.min(h[1].length, 3);
      const content = inline(h[2]);
      out.push(level === 1 ? <h2 key={k++}>{content}</h2> : level === 2 ? <h3 key={k++}>{content}</h3> : <h4 key={k++}>{content}</h4>);
      i++;
      continue;
    }
    if (t.startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(lines[i++]);
      out.push(
        <pre key={k++} className="wiz-md-table">
          {rows.join("\n")}
        </pre>,
      );
      continue;
    }
    if (/^[-*]\s+/.test(t)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) items.push(lines[i++].trim().replace(/^[-*]\s+/, ""));
      out.push(
        <ul key={k++}>
          {items.map((x, j) => (
            <li key={j}>{inline(x)}</li>
          ))}
        </ul>,
      );
      continue;
    }
    const para: string[] = [];
    while (i < lines.length) {
      const u = lines[i].trim();
      if (u === "" || /^#{1,6}\s/.test(u) || u.startsWith("|") || /^[-*]\s+/.test(u)) break;
      para.push(u);
      i++;
    }
    out.push(<p key={k++}>{inline(para.join(" "))}</p>);
  }
  return <div className="wiz-md">{out}</div>;
}

function PackStep({ appId }: { appId: string }) {
  const [data, setData] = useState<PackResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    fetchAppPack(appId, ctrl.signal)
      .then(setData)
      .catch((e) => {
        if (!isAbort(e)) setError(errText(e));
      });
    return () => ctrl.abort();
  }, [appId, reload]);

  const pack = async () => {
    setBusy(true);
    setActionError(null);
    try {
      await createAppPack(appId);
      setReload((n) => n + 1);
    } catch (e) {
      setActionError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const images = (data?.files ?? []).filter((f) => /\.(png|jpe?g|webp|gif)$/i.test(f.name));

  return (
    <section className="panel" aria-label="Kết quả">
      <header className="panel-head">
        <h2>
          <span className="step-num">5</span>Kết quả</h2>
        <InfoButton id="app.pack" label="Gói kết quả" />
        {data?.created_at && <span className="muted small">xuất lúc {fmtTime(data.created_at)}</span>}
      </header>

      <div className="wiz-row">
        <button type="button" className="primary" onClick={pack} disabled={busy}>
          {busy ? "Đang xuất…" : data?.path ? "Xuất lại gói" : "Xuất gói"}
        </button>
        {data?.path && (
          <span className="muted small">
            Thư mục: <code>{data.path}</code>
          </span>
        )}
      </div>
      {actionError && <ErrorBanner msg={actionError} />}

      {error ? (
        <ErrorBanner msg={`Không tải được gói: ${error}`} onRetry={() => setReload((n) => n + 1)} />
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : !data.path && data.files.length === 0 ? (
        <Hint hint={data.hint}>Chưa có gói kết quả. Chạy xong quy trình rồi bấm "Xuất gói".</Hint>
      ) : (
        <>
          {data.files.length > 0 && (
            <>
              <h3>Tệp trong gói</h3>
              <ul className="wiz-files">
                {data.files.map((f) => (
                  <li key={f.name}>
                    <a href={appPackFileUrl(appId, f.name)} target="_blank" rel="noreferrer">
                      {f.name}
                    </a>{" "}
                    <span className="muted small">{fmtBytes(f.bytes)}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
          {images.length > 0 && (
            <div className="wiz-gallery">
              {images.map((f) => (
                <a key={f.name} href={appPackFileUrl(appId, f.name)} target="_blank" rel="noreferrer">
                  <img src={appPackFileUrl(appId, f.name)} alt={f.name} loading="lazy" />
                </a>
              ))}
            </div>
          )}
          {data.report_md && (
            <>
              <h3>Báo cáo</h3>
              <SimpleMarkdown md={data.report_md} />
            </>
          )}
        </>
      )}
    </section>
  );
}

// ───────────────────────── Khung wizard ─────────────────────────

/** Trang "App mới": dán link → xác nhận hồ sơ → chọn đối thủ → chạy cả quy trình → lấy gói kết quả. */
export default function AppWizard() {
  const [appId, setAppId] = useState<string | null>(() => readLastApp());
  const [step, setStep] = useState<WizStep>(1);

  const pick = useCallback((id: string, next: WizStep) => {
    setAppId(id);
    writeLastApp(id);
    setStep(next);
  }, []);

  return (
    <div className="wiz">
      <section className="panel" aria-label="App mới">
        <header className="panel-head">
          <h2>App mới</h2>
          <InfoButton id="app.wizard" label="Nhập app và chạy quy trình một nút" />
          {appId && (
            <span className="muted small">
              App: <code>{appId}</code>
            </span>
          )}
        </header>
        <nav className="wiz-steps" aria-label="Các bước">
          {WIZ_STEPS.map((s) => (
            <button
              key={s.n}
              type="button"
              className={`chip${s.n === step ? " active" : ""}`}
              aria-current={s.n === step ? "step" : undefined}
              disabled={s.n !== 1 && !appId}
              onClick={() => setStep(s.n)}
            >
              {s.n}. {s.label}
            </button>
          ))}
        </nav>
      </section>

      {step === 1 || !appId ? (
        <AddStep onPick={pick} />
      ) : step === 2 ? (
        <ProfileStep key={appId} appId={appId} onNext={() => setStep(3)} />
      ) : step === 3 ? (
        <CompetitorsStep key={appId} appId={appId} onNext={() => setStep(4)} />
      ) : step === 4 ? (
        <RunStep key={appId} appId={appId} onNext={() => setStep(5)} />
      ) : (
        <PackStep key={appId} appId={appId} />
      )}
    </div>
  );
}
