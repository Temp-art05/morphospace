import { useEffect, useState } from "react";
import { fetchCompetitorSummary, type CompetitorSummary } from "../api";
import InfoButton from "./InfoButton";

/** Tóm tắt đối thủ: số ad theo nguồn, tuổi thọ trung vị (Kaplan–Meier), độ chính xác mô hình tuổi thọ. */
export default function CompetitorSummaryBox({ reload }: { reload: number }) {
  const [data, setData] = useState<CompetitorSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    fetchCompetitorSummary(ctrl.signal)
      .then(setData)
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      });
    return () => ctrl.abort();
  }, [reload, retry]);

  return (
    <section className="panel" aria-label="Đối thủ">
      <header className="panel-head">
        <h2>Đối thủ</h2>
        <InfoButton id="competitor.summary" label="Tóm tắt đối thủ" />
      </header>
      {error ? (
        <p className="error-text small">
          Không tải được tóm tắt đối thủ: {error}{" "}
          <button type="button" onClick={() => setRetry((n) => n + 1)}>
            Thử lại
          </button>
        </p>
      ) : !data ? (
        <p className="muted small">Đang tải…</p>
      ) : data.sources.length === 0 ? (
        <p className="muted small">{data.hint ?? "Chưa có creative đối thủ."}</p>
      ) : (
        <>
          <table className="metrics">
            <thead>
              <tr>
                <th>Nguồn</th>
                <th>Ad</th>
                <th>Có file</th>
                <th>Sống (trung vị)</th>
              </tr>
            </thead>
            <tbody>
              {data.sources.map((s) => (
                <tr key={s.source}>
                  <td>{s.source}</td>
                  <td>{s.n_ads}</td>
                  <td>{s.with_file}</td>
                  <td>{s.km_median_days != null ? `${s.km_median_days} ngày` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            {data.model?.c_index != null
              ? `Mô hình tuổi thọ: C-index ${data.model.c_index.toFixed(3)} (0.5 = đoán mò)`
              : "Chưa train mô hình tuổi thọ: ms competitor longevity"}
          </p>
        </>
      )}
    </section>
  );
}
