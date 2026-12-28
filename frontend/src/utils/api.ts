import type { Point, Size } from './coords'
import { pngToMask } from './png'

export type Box = { x1: number; y1: number; x2: number; y2: number }

/** An error whose message can be shown to the user. */
export class UserError extends Error {}

async function post(url: string, body: FormData, signal: AbortSignal) {
  let response: Response
  try {
    response = await fetch(url, { method: 'POST', body, signal })
  } catch (error) {
    if (signal.aborted) throw error
    throw new UserError('Le serveur ne répond pas. Vérifiez votre connexion.')
  }
  if (response.ok) return response
  const detail = await response.json().then(
    (json) => json?.detail,
    () => null,
  )
  throw new UserError(
    typeof detail === 'string' ? detail : 'Une erreur est survenue. Réessayez dans un instant.',
  )
}

/** Find the object under a click or in a box. Returns 1 on its pixels. */
export async function segment(
  photo: Blob,
  size: Size,
  prompt: Point | Box,
  signal: AbortSignal,
) {
  const body = new FormData()
  body.append('file', photo, 'photo')
  for (const [name, value] of Object.entries(prompt)) body.append(name, String(value))
  const { mask: base64 } = await (await post('/api/segment', body, signal)).json()
  const bytes = Uint8Array.from(atob(base64), (letter) => letter.charCodeAt(0))
  const result = await pngToMask(new Blob([bytes], { type: 'image/png' }))
  if (result.width !== size.width || result.height !== size.height) {
    // The server and the browser did not turn the photo the same way.
    throw new UserError("L'orientation de cette photo n'est pas prise en charge.")
  }
  return result.mask
}

/** Fill the white pixels of the mask. */
export async function inpaint(photo: Blob, mask: Blob, signal: AbortSignal) {
  const body = new FormData()
  body.append('file', photo, 'photo')
  body.append('mask', mask, 'mask.png')
  const response = await post('/api/inpaint', body, signal)
  return {
    blob: await response.blob(),
    isFallback: (response.headers.get('X-Model') ?? '').includes('fallback'),
  }
}
