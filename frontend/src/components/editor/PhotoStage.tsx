import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react'
import type { Box } from '../../utils/api'
import { toImagePixel, type Point } from '../../utils/coords'
import { ADD, drawOverlay, ERASE, paintLine, type DistanceMap, type Stroke } from '../../utils/mask'
import type { Photo } from '../../utils/photo'

export type Tool = 'select' | 'add' | 'erase'

/** A shorter movement, in CSS pixels, is a click and not a box. */
const MIN_DRAG = 5
// Pink, half transparent. Written as ABGR, the order of the bytes in a canvas.
const OVERLAY_COLOR = 0x99_7f_2d_ff

type Props = {
  photo: Photo
  map: DistanceMap | null
  margin: number
  /** Brush layer. The current stroke is painted directly in it, to stay fast. */
  edits: Uint8Array
  /** A new list means that `edits` has changed. */
  strokes: Stroke[]
  tool: Tool
  brushSize: number
  disabled: boolean
  onSelect: (prompt: Point | Box) => void
  onStroke: (stroke: Stroke) => void
}

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

/** The photo, the coloured mask over it, and everything the mouse or the finger does. */
export function PhotoStage(props: Props) {
  const { photo, map, margin, edits, strokes, tool, brushSize, disabled } = props
  const stage = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const frame = useRef(0)
  const start = useRef<Point | null>(null)
  const stroke = useRef<Stroke | null>(null)
  const [box, setBox] = useState<{ from: Point; to: Point } | null>(null)
  const [cursor, setCursor] = useState<Point | null>(null)

  const draw = useCallback(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context) return
    // One canvas pixel per screen pixel, so that the edge of the mask is sharp.
    const width = Math.round(element.clientWidth * window.devicePixelRatio)
    const height = Math.round(element.clientHeight * window.devicePixelRatio)
    if (!width || !height) return // the page is hidden
    if (element.width !== width || element.height !== height) {
      element.width = width
      element.height = height
    }
    const image = context.createImageData(width, height)
    const pixels = new Uint32Array(image.data.buffer)
    drawOverlay(pixels, { width, height }, photo, map, margin, edits, OVERLAY_COLOR)
    context.putImageData(image, 0, 0)
  }, [photo, map, margin, edits])

  /** Draw at most once per screen refresh. */
  const drawSoon = useCallback(() => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(draw)
  }, [draw])

  useEffect(() => {
    drawSoon()
    return () => cancelAnimationFrame(frame.current)
  }, [drawSoon, strokes])

  useEffect(() => {
    const observer = new ResizeObserver(drawSoon)
    observer.observe(canvas.current!)
    return () => observer.disconnect()
  }, [drawSoon])

  const rect = () => stage.current!.getBoundingClientRect()
  const mouse = (event: PointerEvent): Point => ({ x: event.clientX, y: event.clientY })

  /** Position in the stage. A point outside is moved to the nearest edge. */
  function inStage(point: Point): Point {
    const { left, top, width, height } = rect()
    return { x: clamp(point.x - left, 0, width), y: clamp(point.y - top, 0, height) }
  }

  /** Same, as a pixel of the photo. */
  function nearestPixel(point: Point) {
    const { left, top } = rect()
    const inside = inStage(point)
    return toImagePixel({ x: inside.x + left, y: inside.y + top }, rect(), photo)
  }

  function paintTo(point: Point) {
    const current = stroke.current
    // The brush may leave the photo: do not move this point back to the edge.
    const { left, top, width } = rect()
    const scale = photo.width / width
    const next = { x: (point.x - left) * scale, y: (point.y - top) * scale }
    if (!current) return
    const last = current.points.at(-1) ?? next
    // Skip very small movements: they change nothing and slow down "Annuler".
    const isFirst = current.points.length === 0
    if (!isFirst && Math.hypot(next.x - last.x, next.y - last.y) < current.radius * 0.15) return
    current.points.push(next)
    paintLine(edits, photo, last, next, current)
    drawSoon()
  }

  function handleDown(event: PointerEvent) {
    if (disabled || !event.isPrimary || event.button !== 0) return
    const point = mouse(event)
    if (!toImagePixel(point, rect(), photo)) return
    event.currentTarget.setPointerCapture(event.pointerId)
    start.current = point
    if (tool === 'select') return
    stroke.current = {
      mode: tool === 'add' ? ADD : ERASE,
      radius: ((brushSize / 2) * photo.width) / rect().width,
      points: [],
    }
    paintTo(point)
  }

  function handleMove(event: PointerEvent) {
    if (!event.isPrimary) return
    if (tool !== 'select') setCursor(inStage(mouse(event)))
    if (stroke.current) {
      paintTo(mouse(event))
    } else if (start.current && isDrag(start.current, mouse(event))) {
      setBox({ from: inStage(start.current), to: inStage(mouse(event)) })
    }
  }

  function handleUp(event: PointerEvent) {
    if (!event.isPrimary || !start.current) return
    const from = start.current
    const to = mouse(event)
    if (stroke.current) {
      finishStroke()
      return
    }
    reset()
    const a = nearestPixel(from)
    const b = nearestPixel(to)
    if (!a || !b) return
    if (!isDrag(from, to)) {
      props.onSelect(a)
      return
    }
    // + 1: the last pixel is part of the box, so its size is never zero.
    props.onSelect({
      x1: Math.min(a.x, b.x),
      y1: Math.min(a.y, b.y),
      x2: Math.max(a.x, b.x) + 1,
      y2: Math.max(a.y, b.y) + 1,
    })
  }

  function finishStroke() {
    const done = stroke.current
    reset()
    if (done) props.onStroke(done)
  }

  function reset() {
    start.current = null
    stroke.current = null
    setBox(null)
  }

  return (
    <div
      ref={stage}
      className={`stage stage-${tool}`}
      style={{
        aspectRatio: `${photo.width} / ${photo.height}`,
        width: `min(100%, calc(68vh * ${photo.width / photo.height}))`,
      }}
      onPointerDown={handleDown}
      onPointerMove={handleMove}
      onPointerUp={handleUp}
      onPointerCancel={finishStroke}
      onPointerLeave={() => setCursor(null)}
    >
      <img src={photo.url} alt="Votre photo" draggable={false} />
      <canvas ref={canvas} />
      {box && (
        <div
          className="selection-box"
          style={{
            left: Math.min(box.from.x, box.to.x),
            top: Math.min(box.from.y, box.to.y),
            width: Math.abs(box.to.x - box.from.x),
            height: Math.abs(box.to.y - box.from.y),
          }}
        />
      )}
      {cursor && tool !== 'select' && !disabled && (
        <div
          className="brush-cursor"
          style={{ left: cursor.x, top: cursor.y, width: brushSize, height: brushSize }}
        />
      )}
    </div>
  )
}

function isDrag(from: Point, to: Point) {
  return Math.hypot(to.x - from.x, to.y - from.y) >= MIN_DRAG
}
