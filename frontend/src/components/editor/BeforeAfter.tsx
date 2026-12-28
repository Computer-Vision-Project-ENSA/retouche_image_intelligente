import { useRef, useState, type PointerEvent } from 'react'
import type { Photo } from '../../utils/photo'

type Props = { before: Photo; after: Photo }

/** Two pictures and a line to move between them: mouse, finger or arrow keys. */
export function BeforeAfter({ before, after }: Props) {
  const [position, setPosition] = useState(50)
  const slider = useRef<HTMLInputElement>(null)
  const isMoving = useRef(false)

  function moveTo(event: PointerEvent) {
    const { left, width } = event.currentTarget.getBoundingClientRect()
    const percent = ((event.clientX - left) / width) * 100
    setPosition(Math.round(Math.min(100, Math.max(0, percent))))
  }

  return (
    <div
      className="stage compare"
      style={{
        aspectRatio: `${after.width} / ${after.height}`,
        width: `min(100%, calc(68vh * ${after.width / after.height}))`,
      }}
      onPointerDown={(event) => {
        if (!event.isPrimary || event.button !== 0) return
        event.preventDefault() // keeps the focus on the slider
        event.currentTarget.setPointerCapture(event.pointerId)
        isMoving.current = true
        slider.current?.focus({ preventScroll: true })
        moveTo(event)
      }}
      onPointerMove={(event) => {
        if (isMoving.current) moveTo(event)
      }}
      onPointerUp={() => (isMoving.current = false)}
      onPointerCancel={() => (isMoving.current = false)}
    >
      <img src={after.url} alt="Photo après la retouche" draggable={false} />
      <img
        src={before.url}
        alt="Photo avant la retouche"
        draggable={false}
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      />
      <span className="compare-label compare-before">Avant</span>
      <span className="compare-label compare-after">Après</span>
      <input
        ref={slider}
        type="range"
        min={0}
        max={100}
        value={position}
        aria-label="Comparer avant et après"
        onChange={(event) => setPosition(Number(event.target.value))}
      />
      <div className="compare-line" style={{ left: `${position}%` }}>
        <span>↔</span>
      </div>
    </div>
  )
}
