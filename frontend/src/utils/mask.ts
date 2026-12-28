import type { Point, Size } from './coords'

/** Largest value of the "Marge" slider, in pixels of the original photo. */
export const MAX_MARGIN = 30
const FAR = MAX_MARGIN + 1

export const KEEP = 0
export const ADD = 1
export const ERASE = 2

/**
 * Distance from each pixel to the object, rounded up, for the area around the object.
 * Everything outside this area is further than MAX_MARGIN.
 *
 * It is calculated once per mask. Moving the slider only compares it with a number:
 * a pixel belongs to the enlarged mask when its distance is at most the margin.
 */
export type DistanceMap = {
  left: number
  top: number
  width: number
  height: number
  data: Uint8Array
}

export type Stroke = {
  mode: typeof ADD | typeof ERASE
  radius: number
  points: Point[]
}

/** 5 px up to 1024 px, then proportional: the edge of an object is wider in pixels. */
export function defaultMargin({ width, height }: Size) {
  const ratio = Math.max(1, Math.max(width, height) / 1024)
  return Math.min(MAX_MARGIN, Math.round(5 * ratio))
}

function findBounds(mask: Uint8Array, { width, height }: Size) {
  let left = width
  let right = -1
  let top = height
  let bottom = -1
  for (let y = 0; y < height; y++) {
    const row = mask.subarray(y * width, (y + 1) * width)
    const first = row.findIndex((value) => value !== 0)
    if (first < 0) continue
    let last = width - 1
    while (row[last] === 0) last--
    left = Math.min(left, first)
    right = Math.max(right, last)
    top = Math.min(top, y)
    bottom = y
  }
  return right < 0 ? null : { left, right, top, bottom }
}

// ROUND_UP[d * d] = distance rounded up, for all squares up to MAX_MARGIN.
const ROUND_UP = Uint8Array.from({ length: MAX_MARGIN ** 2 + 1 }, (_, square) =>
  Math.ceil(Math.sqrt(square)),
)

/** Exact distances (Felzenszwalb and Huttenlocher), in a time that follows the area. */
export function distanceMap(mask: Uint8Array, size: Size): DistanceMap | null {
  const bounds = findBounds(mask, size)
  if (!bounds) return null
  const left = Math.max(0, bounds.left - MAX_MARGIN)
  const top = Math.max(0, bounds.top - MAX_MARGIN)
  const width = Math.min(size.width, bounds.right + 1 + MAX_MARGIN) - left
  const height = Math.min(size.height, bounds.bottom + 1 + MAX_MARGIN) - top
  const data = new Uint8Array(width * height)

  // Step 1: distance to the object inside each column, going down, then up.
  for (let y = 0; y < height; y++) {
    const source = (y + top) * size.width + left
    const row = y * width
    for (let x = 0; x < width; x++) {
      const above = y > 0 ? data[row - width + x] : FAR
      data[row + x] = mask[source + x] ? 0 : Math.min(FAR, above + 1)
    }
  }
  for (let y = height - 2; y >= 0; y--) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const below = data[row + width + x] + 1
      if (below < data[row + x]) data[row + x] = below
    }
  }

  // Step 2: combine the columns of each row. Every column gives a parabola, and the
  // squared distance is the lowest one at each pixel.
  const centers = new Int32Array(width)
  const heights = new Int32Array(width)
  const starts = new Float64Array(width)
  for (let y = 0; y < height; y++) {
    const row = data.subarray(y * width, (y + 1) * width)
    let count = 0
    for (let x = 0; x < width; x++) {
      if (row[x] === FAR) continue
      const h = row[x] * row[x]
      let start = -Infinity
      while (count > 0) {
        const c = centers[count - 1]
        start = (h + x * x - heights[count - 1] - c * c) / (2 * (x - c))
        if (start > starts[count - 1]) break
        count--
        start = -Infinity
      }
      centers[count] = x
      heights[count] = h
      starts[count] = start
      count++
    }
    if (count === 0) continue
    let current = 0
    for (let x = 0; x < width; x++) {
      while (current + 1 < count && starts[current + 1] < x) current++
      const dx = x - centers[current]
      const square = dx * dx + heights[current]
      row[x] = square < ROUND_UP.length ? ROUND_UP[square] : FAR
    }
  }
  return { left, top, width, height, data }
}

/** Fill `row` with 1 where line `y` is selected: the margin first, then the brush. */
function selectRow(
  row: Uint8Array,
  y: number,
  map: DistanceMap | null,
  margin: number,
  edits: Uint8Array,
) {
  row.fill(0)
  if (map && y >= map.top && y < map.top + map.height) {
    const start = (y - map.top) * map.width
    for (let x = 0; x < map.width; x++) {
      if (map.data[start + x] <= margin) row[map.left + x] = 1
    }
  }
  const start = y * row.length
  for (let x = 0; x < row.length; x++) {
    const edit = edits[start + x]
    if (edit !== KEEP) row[x] = edit === ADD ? 1 : 0
  }
}

/** The final mask at the size of the photo, 1 on the pixels to erase. */
export function composeMask(
  size: Size,
  map: DistanceMap | null,
  margin: number,
  edits: Uint8Array,
) {
  const mask = new Uint8Array(size.width * size.height)
  for (let y = 0; y < size.height; y++) {
    const row = mask.subarray(y * size.width, (y + 1) * size.width)
    selectRow(row, y, map, margin, edits)
  }
  return mask
}

/** Draw the same mask in a smaller (or larger) picture, one colour per pixel. */
export function drawOverlay(
  pixels: Uint32Array,
  target: Size,
  size: Size,
  map: DistanceMap | null,
  margin: number,
  edits: Uint8Array,
  color: number,
) {
  const row = new Uint8Array(size.width)
  const columns = Int32Array.from({ length: target.width }, (_, x) =>
    Math.floor(((x + 0.5) * size.width) / target.width),
  )
  for (let y = 0; y < target.height; y++) {
    selectRow(row, Math.floor(((y + 0.5) * size.height) / target.height), map, margin, edits)
    const start = y * target.width
    for (let x = 0; x < target.width; x++) {
      pixels[start + x] = row[columns[x]] ? color : 0
    }
  }
}

/** Paint a thick line with round ends in `edits`. */
export function paintLine(
  edits: Uint8Array,
  { width, height }: Size,
  from: Point,
  to: Point,
  { mode, radius }: Pick<Stroke, 'mode' | 'radius'>,
) {
  const dx = to.x - from.x
  const dy = to.y - from.y
  const length = dx * dx + dy * dy
  const x1 = Math.max(0, Math.floor(Math.min(from.x, to.x) - radius))
  const x2 = Math.min(width - 1, Math.ceil(Math.max(from.x, to.x) + radius))
  const y1 = Math.max(0, Math.floor(Math.min(from.y, to.y) - radius))
  const y2 = Math.min(height - 1, Math.ceil(Math.max(from.y, to.y) + radius))
  for (let y = y1; y <= y2; y++) {
    for (let x = x1; x <= x2; x++) {
      // Closest point of the line, from 0 (start) to 1 (end).
      const along = length ? ((x - from.x) * dx + (y - from.y) * dy) / length : 0
      const t = Math.min(1, Math.max(0, along))
      const ex = x - from.x - t * dx
      const ey = y - from.y - t * dy
      if (ex * ex + ey * ey <= radius * radius) edits[y * width + x] = mode
    }
  }
}

/** Paint all strokes again, from an empty layer. Used by "Annuler". */
export function repaint(edits: Uint8Array, size: Size, strokes: Stroke[]) {
  edits.fill(KEEP)
  for (const stroke of strokes) {
    stroke.points.forEach((point, index) => {
      paintLine(edits, size, stroke.points[Math.max(0, index - 1)], point, stroke)
    })
  }
}
