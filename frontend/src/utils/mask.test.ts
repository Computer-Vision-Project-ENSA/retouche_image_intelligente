import { describe, expect, it } from 'vitest'
import {
  ADD,
  composeMask,
  defaultMargin,
  distanceMap,
  drawOverlay,
  ERASE,
  MAX_MARGIN,
  paintLine,
  repaint,
  type Stroke,
} from './mask'

const size = { width: 90, height: 70 }

function makeMask(...pixels: [number, number][]) {
  const mask = new Uint8Array(size.width * size.height)
  for (const [x, y] of pixels) mask[y * size.width + x] = 1
  return mask
}

const noEdits = () => new Uint8Array(size.width * size.height)

/** Slow but simple: compare each pixel with each pixel of the object. */
function enlargeSlowly(pixels: [number, number][], margin: number) {
  const mask = noEdits()
  for (let y = 0; y < size.height; y++) {
    for (let x = 0; x < size.width; x++) {
      const isNear = pixels.some(([a, b]) => (x - a) ** 2 + (y - b) ** 2 <= margin ** 2)
      if (isNear) mask[y * size.width + x] = 1
    }
  }
  return mask
}

describe('distanceMap', () => {
  it.each([
    ['one pixel', [[45, 35]]],
    ['two corners', [[0, 0], [89, 69]]],
    ['a scattered object', [[10, 60], [12, 58], [40, 5], [41, 30], [70, 31], [89, 0]]],
  ] as [string, [number, number][]][])('is exact for every margin: %s', (_, pixels) => {
    const map = distanceMap(makeMask(...pixels), size)
    for (let margin = 0; margin <= MAX_MARGIN; margin++) {
      expect(composeMask(size, map, margin, noEdits())).toEqual(enlargeSlowly(pixels, margin))
    }
  })

  it('is null for an empty mask', () => {
    expect(distanceMap(makeMask(), size)).toBeNull()
    expect(composeMask(size, null, 30, noEdits()).includes(1)).toBe(false)
  })
})

describe('brush', () => {
  const at = (mask: Uint8Array, x: number, y: number) => mask[y * size.width + x]

  it('is applied after the margin', () => {
    const map = distanceMap(makeMask([20, 20]), size)
    const edits = noEdits()
    paintLine(edits, size, { x: 20, y: 20 }, { x: 20, y: 20 }, { mode: ERASE, radius: 2 })
    paintLine(edits, size, { x: 60, y: 50 }, { x: 70, y: 50 }, { mode: ADD, radius: 3 })
    for (const margin of [0, 5, 30]) {
      const mask = composeMask(size, map, margin, edits)
      expect(at(mask, 20, 20)).toBe(0) // erased, even with a large margin
      expect(at(mask, 65, 53)).toBe(1) // added
    }
    // The margin does not enlarge what the brush added.
    expect(at(composeMask(size, map, 5, edits), 65, 54)).toBe(0)
  })

  it('may leave the photo without painting the other side', () => {
    const edits = noEdits()
    paintLine(edits, size, { x: 85, y: 10 }, { x: 120, y: 10 }, { mode: ADD, radius: 3 })
    expect(at(edits, 89, 10)).toBe(ADD)
    for (let y = 0; y < size.height; y++) expect(at(edits, 0, y)).toBe(0)
  })

  it('gives the previous layer again after an undo', () => {
    const strokes: Stroke[] = [
      { mode: ADD, radius: 6, points: [{ x: 10, y: 10 }, { x: 40, y: 30 }] },
      { mode: ERASE, radius: 4, points: [{ x: 25, y: 20 }] },
    ]
    const edits = noEdits()
    repaint(edits, size, strokes.slice(0, 1))
    const first = edits.slice()
    repaint(edits, size, strokes)
    expect(edits).not.toEqual(first)
    repaint(edits, size, strokes.slice(0, 1))
    expect(edits).toEqual(first)
  })
})

it('shows the same mask that is sent', () => {
  const map = distanceMap(makeMask([20, 20], [50, 40]), size)
  const edits = noEdits()
  paintLine(edits, size, { x: 70, y: 60 }, { x: 80, y: 60 }, { mode: ADD, radius: 5 })
  const pixels = new Uint32Array(size.width * size.height)
  drawOverlay(pixels, size, size, map, 7, edits, 9)
  expect(Array.from(pixels, (value) => (value === 9 ? 1 : 0))).toEqual(
    Array.from(composeMask(size, map, 7, edits)),
  )
})

it('uses a larger margin for a larger photo', () => {
  expect(defaultMargin({ width: 640, height: 480 })).toBe(5)
  expect(defaultMargin({ width: 768, height: 1024 })).toBe(5)
  expect(defaultMargin({ width: 4000, height: 3000 })).toBe(20)
  expect(defaultMargin({ width: 12000, height: 2000 })).toBe(30)
})
