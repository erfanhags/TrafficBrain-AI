"""Shared endpoints for exported plate records and local crop images."""
import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
router = APIRouter()


def load_plate_records():
    candidates = [
        ROOT_DIR / "output" / "plates" / "plate_records.json",
        ROOT_DIR / "output" / "plates" / "plate_events.json",
    ]

    records = []

    for path in candidates:
        if not path.exists():
            continue

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = data.get("records", data.get("events", []))

                if isinstance(items, dict):
                    items = list(items.values())

                if not isinstance(items, list):
                    items = []
            else:
                items = []

            records.extend(item for item in items if isinstance(item, dict))

        except (OSError, json.JSONDecodeError):
            continue

    unique = {}

    for record in records:
        track_id = str(record.get("track_id", "unknown"))
        plate_text = str(
            record.get("plate_text")
            or record.get("ocr_text")
            or ""
        )

        key = (track_id, plate_text, str(record.get("timestamp", "")))
        unique[key] = record

    result = []

    for record in unique.values():
        item = dict(record)
        track_id = str(item.get("track_id", ""))
        crop_path = (
            ROOT_DIR
            / "output"
            / "plates"
            / "crops"
            / f"track_{track_id}_latest.jpg"
        )

        item["crop_available"] = crop_path.is_file()
        item["crop_url"] = (
            f"/api/plates/{track_id}/crop"
            if crop_path.is_file()
            else None
        )

        result.append(item)

    result.sort(
        key=lambda item: str(item.get("timestamp", "")),
        reverse=True,
    )

    return result


@router.get("/api/plates")
def get_plates(search: str = ""):
    records = load_plate_records()

    if search.strip():
        query = search.strip().casefold()

        records = [
            record
            for record in records
            if query in str(record.get("plate_text", "")).casefold()
            or query in str(record.get("ocr_text", "")).casefold()
            or query in str(record.get("track_id", "")).casefold()
            or query in str(record.get("vehicle", "")).casefold()
        ]

    return {
        "total": len(records),
        "records": records,
    }


@router.get("/api/plates/{track_id}/crop")
def get_plate_crop(track_id: str):
    if not track_id.isdigit():
        raise HTTPException(status_code=400, detail="Invalid track ID.")

    crop_path = (
        ROOT_DIR
        / "output"
        / "plates"
        / "crops"
        / f"track_{track_id}_latest.jpg"
    )

    if not crop_path.is_file():
        raise HTTPException(status_code=404, detail="Plate crop not found.")

    return FileResponse(crop_path, media_type="image/jpeg")


@router.get("/api/plates/statistics")
def get_plate_statistics():
    records = load_plate_records()

    recognized = [
        record
        for record in records
        if record.get("plate_text") or record.get("ocr_text")
    ]

    unique_vehicles = {
        str(record.get("track_id"))
        for record in records
        if record.get("track_id") is not None
    }

    return {
        "total_records": len(records),
        "recognized_plates": len(recognized),
        "unique_vehicles": len(unique_vehicles),
        "available_crops": sum(
            bool(record.get("crop_available"))
            for record in records
        ),
    }


# Live plate updates over WebSocket
@router.websocket("/ws/plates")
async def plate_websocket(websocket: WebSocket):
    await websocket.accept()
    last_payload = None

    try:
        while True:
            try:
                records = load_plate_records()
            except Exception as exc:
                records = []

            payload = {
                "type": "plate_snapshot",
                "records": records,
                "count": len(records),
            }

            serialized = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                default=str
            )

            if serialized != last_payload:
                await websocket.send_text(serialized)
                last_payload = serialized

            await asyncio.sleep(1)

    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass
