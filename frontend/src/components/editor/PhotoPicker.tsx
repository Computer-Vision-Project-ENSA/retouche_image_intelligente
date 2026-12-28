import { useRef, useState, type DragEvent } from 'react'
import { ACCEPTED_TYPES } from '../../utils/photo'

type Props = { disabled: boolean; onFile: (file: File) => void }

/** First screen: choose a photo with a button, or drop it. */
export function PhotoPicker({ disabled, onFile }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [isOver, setIsOver] = useState(false)

  function drop(event: DragEvent) {
    event.preventDefault()
    setIsOver(false)
    const file = event.dataTransfer.files[0]
    if (file && !disabled) onFile(file)
  }

  return (
    <div
      className={`drop-zone ${isOver ? 'drop-zone-over' : ''}`}
      onDragOver={(event) => {
        event.preventDefault()
        setIsOver(true)
      }}
      onDragLeave={() => setIsOver(false)}
      onDrop={drop}
    >
      <p className="drop-title">Déposez votre photo ici</p>
      <p>JPEG ou PNG, 15 Mo et 25 mégapixels au maximum</p>
      <button className="primary-button" disabled={disabled} onClick={() => input.current?.click()}>
        Choisir une photo
      </button>
      <input
        ref={input}
        type="file"
        accept={ACCEPTED_TYPES.join(',')}
        aria-label="Choisir une photo"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0]
          event.target.value = '' // so that the same file can be chosen again
          if (file) onFile(file)
        }}
      />
      <p className="drop-privacy">Votre photo n'est pas conservée sur le serveur.</p>
    </div>
  )
}
