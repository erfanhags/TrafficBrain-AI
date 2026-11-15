import { useCallback, useEffect, useMemo, useState } from "react";

import { API, WS_API } from "./api";
import { confidencePercent, plateText, summarizePlates } from "./plateMetrics";

type PlateRecord = {
  track_id?: string | number;
  plate?: string;
  plate_text?: string;
  text?: string;
  vehicle_type?: string;
  vehicle?: string;
  confidence?: number;
  ocr_confidence?: number;
  timestamp?: string;
  frame_number?: number;
  crop_url?: string;
};

function PlateRecognition() {
  const [records, setRecords] = useState<PlateRecord[]>([]);
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<PlateRecord | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdate, setLastUpdate] = useState<Date | null>(null);

  const loadData = useCallback(async () => {
    try {
      const platesResponse = await fetch(`${API}/api/plates`);
      if (!platesResponse.ok) throw new Error("Backend returned an error.");
      const platesData = await platesResponse.json();

      const items = Array.isArray(platesData)
        ? platesData
        : platesData.records ?? platesData.plates ?? platesData.items ?? [];

      setRecords(items);
      setLastUpdate(new Date());
      setError("");
    } catch {
      setError("ارتباط با سرور برقرار نشد. Backend را بررسی کن.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let fallbackTimer: number | undefined;
    let reconnectTimer: number | undefined;
    let socket: WebSocket | null = null;
    let disposed = false;

    const startFallback = () => {
      if (disposed || fallbackTimer !== undefined) return;
      loadData();
      fallbackTimer = window.setInterval(loadData, 3000);
    };

    const stopFallback = () => {
      if (fallbackTimer !== undefined) {
        window.clearInterval(fallbackTimer);
        fallbackTimer = undefined;
      }
    };

    const connect = () => {
      if (disposed) return;

      socket = new WebSocket(`${WS_API}/ws/plates`);

      socket.onopen = () => {
        stopFallback();
        setError("");
        loadData();
      };

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.type === "plate_snapshot") {
            setRecords(Array.isArray(payload.records) ? payload.records : []);
            setLastUpdate(new Date());
            setLoading(false);
          }
        } catch {
          console.error("Invalid plate WebSocket message.");
        }
      };

      socket.onerror = () => {
        startFallback();
      };

      socket.onclose = () => {
        if (disposed) return;
        startFallback();
        reconnectTimer = window.setTimeout(connect, 3000);
      };
    };

    connect();

    return () => {
      disposed = true;
      stopFallback();
      if (reconnectTimer !== undefined) {
        window.clearTimeout(reconnectTimer);
      }
      socket?.close();
    };
  }, [loadData]);

  const filteredRecords = useMemo(() => {
    const term = search.trim().toLowerCase();

    if (!term) return records;

    return records.filter((record) => {
      const plate = String(
        record.plate ?? record.plate_text ?? record.text ?? ""
      ).toLowerCase();

      const track = String(record.track_id ?? "").toLowerCase();
      const vehicle = String(
        record.vehicle_type ?? record.vehicle ?? ""
      ).toLowerCase();

      return (
        plate.includes(term) ||
        track.includes(term) ||
        vehicle.includes(term)
      );
    });
  }, [records, search]);

  const getPlate = (record: PlateRecord) =>
    plateText(record) || "نامشخص";

  const getConfidence = confidencePercent;

  const getCropUrl = (record: PlateRecord) => {
    if (record.crop_url) {
      return record.crop_url.startsWith("http")
        ? record.crop_url
        : `${API}${record.crop_url}`;
    }

    return `${API}/api/plates/${record.track_id}/crop`;
  };

  const formatTime = (value?: string) => {
    if (!value) return "—";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) return value;

    return date.toLocaleString();
  };

  const { total: totalPlates, unique: uniquePlates, averageConfidence } = summarizePlates(records);

  return (
    <div className="plate-page">
      <div className="plate-header">
        <div>
          <h2>Plate Recognition</h2>
          <p>مدیریت و بررسی پلاک‌های شناسایی‌شده</p>
          <small>
            {lastUpdate
              ? `آخرین بروزرسانی: ${lastUpdate.toLocaleTimeString()}`
              : "در حال اتصال..."}
          </small>
        </div>

        <button className="refresh-button" onClick={loadData}>
          بروزرسانی
        </button>
      </div>

      {error && (
        <div className="plate-error">
          {error}
        </div>
      )}

      <div className="plate-stats">
        <div className="plate-stat-card">
          <span>کل رکوردها</span>
          <h2>{totalPlates}</h2>
        </div>

        <div className="plate-stat-card">
          <span>پلاک‌های یکتا</span>
          <h2>{uniquePlates}</h2>
        </div>

        <div className="plate-stat-card">
          <span>میانگین اطمینان OCR</span>
          <h2>
            {Number(averageConfidence).toFixed(1)}
            %
          </h2>
        </div>

        <div className="plate-stat-card">
          <span>وضعیت ارتباط</span>
          <h2 className={error ? "status-offline" : "status-online"}>
            {error ? "Offline" : "Online"}
          </h2>
        </div>
      </div>

      <div className="plate-header">
        <h3>سوابق شناسایی پلاک</h3>

        <input
          className="plate-search"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          placeholder="جست‌وجوی پلاک، شناسه خودرو..."
        />
      </div>

      <div className="plate-table-wrapper">
        <table className="plate-table">
          <thead>
            <tr>
              <th>پلاک</th>
              <th>Track ID</th>
              <th>نوع خودرو</th>
              <th>اطمینان OCR</th>
              <th>زمان</th>
              <th>تصویر</th>
            </tr>
          </thead>

          <tbody>
            {loading ? (
              <tr>
                <td colSpan={6}>در حال دریافت اطلاعات...</td>
              </tr>
            ) : filteredRecords.length === 0 ? (
              <tr>
                <td colSpan={6}>
                  هیچ رکوردی پیدا نشد.
                </td>
              </tr>
            ) : (
              filteredRecords.map((record, index) => (
                <tr key={`${record.track_id ?? "plate"}-${index}`}>
                  <td>
                    <strong>{getPlate(record)}</strong>
                  </td>

                  <td>{record.track_id ?? "—"}</td>

                  <td>
                    {record.vehicle_type ?? record.vehicle ?? "—"}
                  </td>

                  <td>
                    {getConfidence(record).toFixed(1)}%
                  </td>

                  <td>{formatTime(record.timestamp)}</td>

                  <td>
                    <button
                      className="plate-view-button"
                      onClick={() => setSelected(record)}
                    >
                      مشاهده
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {selected && (
        <div
          className="plate-modal"
          onClick={() => setSelected(null)}
        >
          <div
            className="plate-modal-content"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="plate-header">
              <h3>جزئیات پلاک</h3>
              <button onClick={() => setSelected(null)}>
                بستن
              </button>
            </div>

            <img
              src={getCropUrl(selected)}
              alt="Detected license plate"
              onError={(event) => {
                event.currentTarget.style.display = "none";
              }}
            />

            <p>
              شماره پلاک: <strong>{getPlate(selected)}</strong>
            </p>

            <p>
              Track ID: {selected.track_id ?? "—"}
            </p>

            <p>
              اطمینان OCR: {getConfidence(selected).toFixed(1)}%
            </p>

            <p>
              زمان: {formatTime(selected.timestamp)}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

export default PlateRecognition;
