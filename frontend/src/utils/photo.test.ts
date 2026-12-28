import { expect, it } from 'vitest'
import { checkFile, MAX_FILE_BYTES } from './photo'

it('checks the type and the weight before sending', () => {
  expect(checkFile({ type: 'image/jpeg', size: MAX_FILE_BYTES })).toBeNull()
  expect(checkFile({ type: 'image/png', size: 10 })).toBeNull()
  expect(checkFile({ type: 'image/gif', size: 10 })).toMatch('JPEG ou PNG')
  expect(checkFile({ type: 'image/png', size: MAX_FILE_BYTES + 1 })).toMatch('15 Mo')
})
