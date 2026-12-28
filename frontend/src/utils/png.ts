import type { Size } from './coords'

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, index) => {
  let value = index
  for (let bit = 0; bit < 8; bit++) {
    value = value & 1 ? (value >>> 1) ^ 0xedb88320 : value >>> 1
  }
  return value
})

function chunk(type: string, data: Uint8Array) {
  const bytes = new Uint8Array(data.length + 12)
  const view = new DataView(bytes.buffer)
  view.setUint32(0, data.length)
  for (let i = 0; i < 4; i++) bytes[4 + i] = type.charCodeAt(i)
  bytes.set(data, 8)
  let crc = 0xffffffff
  for (let i = 4; i < data.length + 8; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]) & 255] ^ (crc >>> 8)
  }
  view.setUint32(data.length + 8, (crc ^ 0xffffffff) >>> 0)
  return bytes
}

/**
 * Write a mask as a black and white PNG (1 bit per pixel).
 *
 * A canvas could do it, but phones limit the size of a canvas, and some browsers
 * slightly change its pixels to protect privacy. The mask must stay exact.
 */
export async function maskToPng(mask: Uint8Array, { width, height }: Size) {
  const lineLength = 1 + Math.ceil(width / 8) // the first byte is the PNG filter: none
  const lines = new Uint8Array(lineLength * height)
  for (let y = 0; y < height; y++) {
    const line = y * lineLength + 1
    for (let x = 0; x < width; x++) {
      if (mask[y * width + x]) lines[line + (x >> 3)] |= 128 >> (x & 7)
    }
  }
  const stream = new Blob([lines]).stream().pipeThrough(new CompressionStream('deflate'))
  const packed = new Uint8Array(await new Response(stream).arrayBuffer())

  const header = new Uint8Array(13)
  const view = new DataView(header.buffer)
  view.setUint32(0, width)
  view.setUint32(4, height)
  header[8] = 1 // 1 bit per pixel, and grey levels (byte 9 stays 0)
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])
  return new Blob(
    [signature, chunk('IHDR', header), chunk('IDAT', packed), chunk('IEND', new Uint8Array())],
    { type: 'image/png' },
  )
}

/** Read a mask in PNG: 1 where the picture is bright. */
export async function pngToMask(png: Blob): Promise<Size & { mask: Uint8Array }> {
  const picture = await createImageBitmap(png)
  const { width, height } = picture
  const mask = new Uint8Array(width * height)
  // Read bands of 512 lines: a full-size canvas is too large for some phones.
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = Math.min(512, height)
  const context = canvas.getContext('2d', { willReadFrequently: true })!
  for (let top = 0; top < height; top += canvas.height) {
    const lines = Math.min(canvas.height, height - top)
    context.drawImage(picture, 0, -top)
    const { data } = context.getImageData(0, 0, width, lines)
    for (let i = 0; i < width * lines; i++) mask[top * width + i] = data[i * 4] > 127 ? 1 : 0
  }
  picture.close()
  return { width, height, mask }
}
