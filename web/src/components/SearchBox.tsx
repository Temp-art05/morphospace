import { useState, type FormEvent } from "react";
import { ApiError, searchText, type SearchResult } from "../api";
import InfoButton from "./InfoButton";

interface Props {
  onResults: (results: SearchResult[] | null) => void;
}

/** Tìm creative bằng mô tả chữ (cần model text đã cài). */
export default function SearchBox({ onResults }: Props) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hint, setHint] = useState<{ detail: string; hint: string | null } | null>(null);
  const [count, setCount] = useState<number | null>(null);

  const run = async (e: FormEvent) => {
    e.preventDefault();
    const text = q.trim();
    if (!text) return;
    setBusy(true);
    setError(null);
    setHint(null);
    try {
      const res = await searchText(text);
      setCount(res.results.length);
      onResults(res.results);
    } catch (err) {
      setCount(null);
      if (err instanceof ApiError && err.status === 503) {
        setHint({ detail: err.detail, hint: err.hint });
      } else {
        setError((err as Error).message);
      }
    } finally {
      setBusy(false);
    }
  };

  const clear = () => {
    setQ("");
    setCount(null);
    setError(null);
    setHint(null);
    onResults(null);
  };

  return (
    <section className="panel search" aria-label="Tìm bằng chữ">
      <header className="panel-head">
        <h2>Tìm bằng chữ</h2>
        <InfoButton id="space.search" label="Tìm bằng chữ" />
      </header>
      <form className="search-form" onSubmit={run} role="search">
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="vd: cô gái cầm điện thoại, nền đỏ"
          aria-label="Mô tả creative cần tìm"
        />
        <button type="submit" disabled={busy || !q.trim()} aria-label="Tìm">
          {busy ? "…" : "Tìm"}
        </button>
        {count != null && (
          <button type="button" onClick={clear} aria-label="Xoá kết quả tìm">
            Xoá
          </button>
        )}
      </form>
      {count != null && <p className="muted small">{count} kết quả được tô sáng trên bản đồ.</p>}
      {error && (
        <p className="error-text small" role="alert">
          {error}
        </p>
      )}
      {hint && (
        <div className="banner hint" role="status">
          <div>
            <strong>Chưa tìm bằng chữ được.</strong> {hint.detail}
          </div>
          {hint.hint && <div className="hint-cmd">{hint.hint}</div>}
        </div>
      )}
    </section>
  );
}
