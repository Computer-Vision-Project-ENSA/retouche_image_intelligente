/** A position in the window, in CSS pixels: `event.clientX`, `event.clientY`. */
export type Point = { x: number; y: number }

/** The part of `getBoundingClientRect()` that is needed here. */
export type Rect = { left: number; top: number; width: number; height: number }

/** Original size of the photo: `naturalWidth`, `naturalHeight`. */
export type Size = { width: number; height: number }

// Browsers round the size of the photo on the screen. A click this close to the
// edge, in CSS pixels, still belongs to the photo.
const EDGE_TOLERANCE = 0.5

/**
 * Turn a mouse position into a pixel of the original photo.
 *
 * `rect` is the box of the displayed photo. The photo keeps its proportions and is
 * centred in this box (`object-fit: contain`), so there can be empty bands around it.
 * Returns null for a click in a band, outside the box, or before the photo is loaded.
 *
 * The mouse and the box use the same unit, CSS pixels, and both move when the page is
 * scrolled. So neither `devicePixelRatio` nor the scroll position is needed.
 */
export function toImagePixel(mouse: Point, rect: Rect, original: Size): Point | null {
  const scale = Math.min(rect.width / original.width, rect.height / original.height)
  if (!Number.isFinite(scale) || scale <= 0) return null

  const x = pixelOnAxis(mouse.x - rect.left, rect.width, original.width, scale)
  const y = pixelOnAxis(mouse.y - rect.top, rect.height, original.height, scale)
  return x === null || y === null ? null : { x, y }
}

function pixelOnAxis(position: number, boxSize: number, size: number, scale: number) {
  const displayedSize = size * scale
  const band = (boxSize - displayedSize) / 2
  const inPhoto = position - band
  if (inPhoto < -EDGE_TOLERANCE || inPhoto > displayedSize + EDGE_TOLERANCE) return null

  const fraction = inPhoto / displayedSize
  return Math.min(Math.max(Math.floor(fraction * size), 0), size - 1)
}
