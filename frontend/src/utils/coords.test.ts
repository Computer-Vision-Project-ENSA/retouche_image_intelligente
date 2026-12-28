import { describe, expect, it } from 'vitest'
import { toImagePixel, type Rect, type Size } from './coords'

const click = (x: number, y: number, rect: Rect, original: Size) =>
  toImagePixel({ x, y }, rect, original)

describe('toImagePixel', () => {
  it('gives the same position when the photo has its original size', () => {
    const rect = { left: 10, top: 20, width: 640, height: 480 }
    const original = { width: 640, height: 480 }
    expect(click(10, 20, rect, original)).toEqual({ x: 0, y: 0 })
    expect(click(110.9, 70.2, rect, original)).toEqual({ x: 100, y: 50 })
  })

  it('enlarges the position when the photo is displayed smaller', () => {
    const rect = { left: 100, top: 50, width: 800, height: 600 }
    const original = { width: 4000, height: 3000 }
    expect(click(500, 350, rect, original)).toEqual({ x: 2000, y: 1500 })
    expect(click(101, 51, rect, original)).toEqual({ x: 5, y: 5 })
  })

  it('ignores the side bands of a portrait photo', () => {
    // 300 x 600 on the screen, centred: bands of 250 px on the left and the right.
    const rect = { left: 0, top: 0, width: 800, height: 600 }
    const original = { width: 1500, height: 3000 }
    expect(click(100, 300, rect, original)).toBeNull()
    expect(click(249, 300, rect, original)).toBeNull()
    expect(click(551, 300, rect, original)).toBeNull()
    expect(click(250, 0, rect, original)).toEqual({ x: 0, y: 0 })
    expect(click(400, 300, rect, original)).toEqual({ x: 750, y: 1500 })
  })

  it('ignores the top and bottom bands of a wide photo', () => {
    const rect = { left: 0, top: 0, width: 600, height: 800 }
    const original = { width: 3000, height: 1500 }
    expect(click(300, 249, rect, original)).toBeNull()
    expect(click(300, 551, rect, original)).toBeNull()
    expect(click(300, 400, rect, original)).toEqual({ x: 1500, y: 750 })
  })

  it('stays inside the photo at the four corners', () => {
    const rect = { left: 30, top: 40, width: 400, height: 300 }
    const original = { width: 1600, height: 1200 }
    expect(click(30, 40, rect, original)).toEqual({ x: 0, y: 0 })
    expect(click(430, 40, rect, original)).toEqual({ x: 1599, y: 0 })
    expect(click(30, 340, rect, original)).toEqual({ x: 0, y: 1199 })
    expect(click(430, 340, rect, original)).toEqual({ x: 1599, y: 1199 })
  })

  it('gives the same pixel after the page is scrolled', () => {
    const original = { width: 1600, height: 1200 }
    const before = { left: 50, top: 200, width: 800, height: 600 }
    // Scrolled by 350 px: the box and the object move together, above the window top.
    const after = { ...before, top: -150 }
    const expected = click(250, 500, before, original)
    expect(expected).toEqual({ x: 400, y: 600 })
    expect(click(250, 150, after, original)).toEqual(expected)
  })

  it('ignores clicks outside the box, except for the rounding of the browser', () => {
    const rect = { left: 0, top: 0, width: 400, height: 300 }
    const original = { width: 1600, height: 1200 }
    expect(click(-1, 10, rect, original)).toBeNull()
    expect(click(401, 10, rect, original)).toBeNull()
    expect(click(-0.3, 10, rect, original)).toEqual({ x: 0, y: 40 })
    expect(click(400.3, 10, rect, original)).toEqual({ x: 1599, y: 40 })
  })

  it('finds every pixel again from its centre on the screen', () => {
    const original = { width: 97, height: 41 }
    for (const rect of [
      { left: 12.4, top: -33.7, width: 333.3, height: 500 },
      { left: 0, top: 7, width: 60, height: 20 },
    ]) {
      const scale = Math.min(rect.width / 97, rect.height / 41)
      const left = rect.left + (rect.width - 97 * scale) / 2
      const top = rect.top + (rect.height - 41 * scale) / 2
      for (let x = 0; x < 97; x++) {
        for (let y = 0; y < 41; y++) {
          const found = click(left + (x + 0.5) * scale, top + (y + 0.5) * scale, rect, original)
          expect(found).toEqual({ x, y })
        }
      }
    }
  })

  it('returns null while the photo is not loaded', () => {
    const rect = { left: 0, top: 0, width: 400, height: 300 }
    expect(click(10, 10, rect, { width: 0, height: 0 })).toBeNull()
    expect(click(0, 0, { ...rect, width: 0, height: 0 }, { width: 10, height: 10 })).toBeNull()
  })
})
