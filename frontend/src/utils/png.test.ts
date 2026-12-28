import { expect, it } from 'vitest'
import { maskToPng } from './png'

it('writes a valid 1-bit PNG', async () => {
  const size = { width: 11, height: 3 }
  const mask = new Uint8Array(33)
  mask[0] = mask[9] = mask[32] = 1
  const buffer = await (await maskToPng(mask, size)).arrayBuffer()
  const bytes = new Uint8Array(buffer)
  const view = new DataView(buffer)
  expect(new TextDecoder().decode(bytes.subarray(1, 4))).toBe('PNG')
  expect([view.getUint32(16), view.getUint32(20)]).toEqual([11, 3])
  expect([bytes[24], bytes[25]]).toEqual([1, 0])
  // The end of a PNG is always the same, with this known checksum.
  const end = [0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82]
  expect([...bytes.subarray(-12)]).toEqual(end)
  const data = new Blob([bytes.slice(41, 41 + view.getUint32(33))])
  const lines = data.stream().pipeThrough(new DecompressionStream('deflate'))
  const unpacked = new Uint8Array(await new Response(lines).arrayBuffer())
  expect([...unpacked]).toEqual([0, 128, 64, 0, 0, 0, 0, 0, 32])
})
