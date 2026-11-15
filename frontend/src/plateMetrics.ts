interface PlateMetricRecord {
  plate?: unknown;
  plate_text?: unknown;
  text?: unknown;
  ocr_confidence?: number;
  confidence?: number;
}

export function plateText(record: PlateMetricRecord): string {
  const value = record.plate ?? record.plate_text ?? record.text;
  return typeof value === 'string' || typeof value === 'number' ? String(value).trim() : '';
}

export function confidencePercent(record: PlateMetricRecord): number {
  let value = Number(record.ocr_confidence ?? record.confidence ?? 0);
  if (!Number.isFinite(value)) return 0;
  // Tesseract OCR values are percentages; generic confidence may be 0..1.
  if (record.ocr_confidence === undefined && value <= 1) value *= 100;
  return Math.max(0, Math.min(100, value));
}

export function summarizePlates(records: PlateMetricRecord[]) {
  const unique = new Set(records.map(plateText).filter(Boolean)).size;
  const averageConfidence = records.length
    ? records.reduce((sum, record) => sum + confidencePercent(record), 0) / records.length
    : 0;
  return { total: records.length, unique, averageConfidence };
}
