import assert from 'node:assert/strict'
import test from 'node:test'
import { summarizePlates } from '../src/plateMetrics.ts'

test('plate average reflects each current record snapshot', () => {
  assert.deepEqual(summarizePlates([
    { plate_text: 'TEST1', ocr_confidence: 80 },
    { plate_text: 'TEST2', ocr_confidence: 60 },
  ]), { total: 2, unique: 2, averageConfidence: 70 })
  assert.equal(summarizePlates([{ plate_text: 'TEST1', confidence: 0.9 }]).averageConfidence, 90)
  assert.equal(summarizePlates([{ plate_text: 'TEST1', ocr_confidence: 0.9 }]).averageConfidence, 0.9)
})

test('empty, unknown and invalid confidence records stay finite', () => {
  assert.deepEqual(summarizePlates([]), { total: 0, unique: 0, averageConfidence: 0 })
  const result = summarizePlates([{ plate_text: '', ocr_confidence: NaN }, { plate_text: 'A', confidence: 200 }, { plate_text: 'A', confidence: -5 }])
  assert.equal(result.unique, 1)
  assert.equal(Number.isFinite(result.averageConfidence), true)
  assert.equal(result.averageConfidence, 100 / 3)
})

test('malformed or numeric plate labels cannot crash a snapshot', () => {
  const result = summarizePlates([
    { plate_text: 12345 }, { plate_text: { unexpected: true } }, { plate_text: '12345' },
  ])
  assert.equal(result.total, 3)
  assert.equal(result.unique, 1)
})
