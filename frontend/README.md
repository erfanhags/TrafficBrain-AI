# TrafficBrain-AI frontend

React + TypeScript interface for traffic analysis and exported plate records.

See the [project README](../README.md) for Python/API setup. With the API running on `127.0.0.1:8000`:

```sh
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Node.js 24 is used for tests. Commands: `npm test`, `npm run build`, and `npm run lint`.

To change the backend address, copy `.env.example` to `.env.local` and set an absolute `VITE_API_URL`. HTTP and WebSocket connections use the same base address. Adjust the API CORS allowlist if you change the frontend origin.

Plate processing is started separately from Streamlit or `run_plate_pipeline.py`. The plate screen displays their exported results.
