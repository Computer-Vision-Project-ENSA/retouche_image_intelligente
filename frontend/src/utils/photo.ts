import { UserError } from './api'
import type { Size } from './coords'

// The same limits as the server (backend/app/services/images.py).
export const MAX_FILE_BYTES = 15 * 1024 * 1024
export const MAX_PIXELS = 25_000_000
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png']

export type Photo = Size & { blob: Blob; url: string; name: string }

/** Return the problem of this file, or null if it can be sent. */
export function checkFile(file: Pick<File, 'type' | 'size'>) {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return 'Format non accepté : choisissez une image JPEG ou PNG.'
  }
  if (file.size > MAX_FILE_BYTES) return "L'image est trop lourde : 15 Mo au maximum."
  return null
}

/** Open a picture and read its original size. The caller must free `url`. */
export async function openPhoto(blob: Blob, name: string): Promise<Photo> {
  const url = URL.createObjectURL(blob)
  try {
    const image = new Image()
    image.src = url
    await image.decode().catch(() => {
      throw new UserError('Cette image est illisible ou abîmée.')
    })
    const { naturalWidth: width, naturalHeight: height } = image
    if (width * height > MAX_PIXELS) {
      throw new UserError("L'image est trop grande : 25 mégapixels au maximum.")
    }
    return { blob, url, name, width, height }
  } catch (error) {
    URL.revokeObjectURL(url)
    throw error
  }
}

/**
 * Make sure that a result can be sent again to erase another object.
 *
 * A result is a PNG, which can be heavier than the limit even if the first photo was a
 * small JPEG. Only in this case, it is converted to a JPEG of high quality.
 */
export async function makeSendable(photo: Photo): Promise<Photo> {
  if (photo.blob.size <= MAX_FILE_BYTES) return photo
  const image = new Image()
  image.src = photo.url
  await image.decode()
  const canvas = document.createElement('canvas')
  canvas.width = photo.width
  canvas.height = photo.height
  canvas.getContext('2d')?.drawImage(image, 0, 0)
  for (const quality of [0.95, 0.9, 0.8]) {
    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', quality)
    })
    if (blob && blob.size <= MAX_FILE_BYTES) return openPhoto(blob, photo.name)
  }
  throw new UserError('Cette photo est trop lourde pour continuer. Téléchargez le résultat.')
}
