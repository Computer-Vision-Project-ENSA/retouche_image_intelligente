import { useRef, useState } from 'react'
import { inpaint, segment, UserError, type Box } from '../../utils/api'
import type { Point } from '../../utils/coords'
import {
  composeMask,
  defaultMargin,
  distanceMap,
  repaint,
  type DistanceMap,
  type Stroke,
} from '../../utils/mask'
import { checkFile, makeSendable, openPhoto, type Photo } from '../../utils/photo'
import { maskToPng } from '../../utils/png'
import { BeforeAfter } from './BeforeAfter'
import './Editor.css'
import { MaskTools } from './MaskTools'
import { PhotoPicker } from './PhotoPicker'
import { PhotoStage, type Tool } from './PhotoStage'

type Busy = 'open' | 'segment' | 'inpaint'

const BUSY_MESSAGES: Record<Busy, string> = {
  open: 'Ouverture de la photo…',
  segment: "Recherche de l'objet…",
  inpaint: "Effacement de l'objet… Une grande photo demande plus de temps.",
}

/** A second click this soon, in milliseconds, is a double click. */
const DOUBLE_CLICK = 400

/** The brush layer of one photo, and the strokes painted in it. */
type Brush = { edits: Uint8Array; strokes: Stroke[] }
const emptyBrush = (photo: Photo): Brush => ({
  edits: new Uint8Array(photo.width * photo.height),
  strokes: [],
})

export function Editor() {
  const [original, setOriginal] = useState<Photo | null>(null)
  const [photo, setPhoto] = useState<Photo | null>(null)
  const [result, setResult] = useState<(Photo & { isFallback: boolean }) | null>(null)
  const [map, setMap] = useState<DistanceMap | null>(null)
  const [brush, setBrush] = useState<Brush>({ edits: new Uint8Array(), strokes: [] })
  const [margin, setMargin] = useState(5)
  const [tool, setTool] = useState<Tool>('select')
  const [brushSize, setBrushSize] = useState(30)
  const [busy, setBusy] = useState<Busy | null>(null)
  const [error, setError] = useState('')
  const job = useRef<AbortController | null>(null)
  const lastSelection = useRef(-Infinity)

  /** Run one task. Starting another one cancels it. */
  async function run(kind: Busy, task: (signal: AbortSignal) => Promise<void>) {
    job.current?.abort()
    const controller = new AbortController()
    job.current = controller
    setBusy(kind)
    setError('')
    try {
      await task(controller.signal)
    } catch (problem) {
      if (controller.signal.aborted) return
      if (!(problem instanceof UserError)) console.error(problem)
      setError(
        problem instanceof UserError
          ? problem.message
          : 'Une erreur est survenue. Réessayez dans un instant.',
      )
    } finally {
      if (job.current === controller) setBusy(null)
    }
  }

  function cancel() {
    job.current?.abort()
    job.current = null
    setBusy(null)
  }

  /** Start on a photo with an empty mask. */
  function startOn(next: Photo) {
    setPhoto(next)
    setResult(null)
    setMap(null)
    setBrush(emptyBrush(next))
    setMargin(defaultMargin(next))
    setTool('select')
  }

  function openFile(file: File) {
    const problem = checkFile(file)
    if (problem) {
      setError(problem)
      return
    }
    void run('open', async (signal) => {
      const next = await openPhoto(file, file.name)
      if (signal.aborted) {
        URL.revokeObjectURL(next.url)
        return
      }
      setOriginal(next)
      startOn(next)
    })
  }

  function select(prompt: Point | Box) {
    const now = performance.now()
    if (!photo || now - lastSelection.current < DOUBLE_CLICK) return
    lastSelection.current = now
    void run('segment', async (signal) => {
      const mask = await segment(photo.blob, photo, prompt, signal)
      if (signal.aborted) return
      setMap(distanceMap(mask, photo))
      setBrush(emptyBrush(photo))
    })
  }

  function undo() {
    if (!photo) return
    const strokes = brush.strokes.slice(0, -1)
    repaint(brush.edits, photo, strokes)
    setBrush({ ...brush, strokes })
  }

  function erase() {
    if (!photo) return
    void run('inpaint', async (signal) => {
      // Let the browser show the spinner before the long calculation.
      await new Promise((resolve) => setTimeout(resolve, 30))
      const mask = composeMask(photo, map, margin, brush.edits)
      if (!mask.includes(1)) throw new UserError("Sélectionnez d'abord un objet à effacer.")
      const answer = await inpaint(photo.blob, await maskToPng(mask, photo), signal)
      const next = await openPhoto(answer.blob, photo.name)
      if (signal.aborted) {
        URL.revokeObjectURL(next.url)
        return
      }
      setResult({ ...next, isFallback: answer.isFallback })
    })
  }

  function continueFromResult() {
    if (!result) return
    void run('open', async (signal) => {
      const next = await makeSendable(result)
      if (signal.aborted) return
      if (photo && photo !== original) URL.revokeObjectURL(photo.url)
      if (next !== result) URL.revokeObjectURL(result.url)
      startOn(next)
    })
  }

  function changeSelection() {
    if (result) URL.revokeObjectURL(result.url)
    setResult(null)
    setError('')
  }

  function newPhoto() {
    cancel()
    for (const old of [original, photo, result]) if (old) URL.revokeObjectURL(old.url)
    setOriginal(null)
    setPhoto(null)
    setResult(null)
    setMap(null)
    setBrush({ edits: new Uint8Array(), strokes: [] })
    setError('')
  }

  const isErasing = busy === 'inpaint'
  const hasMask = map !== null || brush.strokes.length > 0

  return (
    <main
      className="editor"
      // A photo dropped beside the drop zone must not replace the whole page.
      onDragOver={(event) => event.preventDefault()}
      onDrop={(event) => event.preventDefault()}
    >
      <h1>
        {result ? 'Votre photo ' : 'Effacez '}
        <span>{result ? 'retouchée.' : 'un objet.'}</span>
      </h1>
      <p className="editor-help">{helpText(photo, result, tool, hasMask)}</p>

      {!photo && <PhotoPicker disabled={busy !== null} onFile={openFile} />}

      {photo && (
        <div className="stage-area">
          {result && original ? (
            <BeforeAfter before={original} after={result} />
          ) : (
            <PhotoStage
              photo={photo}
              map={map}
              margin={margin}
              edits={brush.edits}
              strokes={brush.strokes}
              tool={tool}
              brushSize={brushSize}
              disabled={isErasing || (busy !== null && tool !== 'select')}
              onSelect={select}
              onStroke={(stroke) =>
                setBrush((current) => ({ ...current, strokes: [...current.strokes, stroke] }))
              }
            />
          )}
          {busy && (
            <div className={`busy ${isErasing ? 'busy-blocking' : ''}`}>
              <span className="spinner" />
              <span role="status">{BUSY_MESSAGES[busy]}</span>
              {busy !== 'open' && (
                <button className="tool-button" onClick={cancel}>
                  Arrêter
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {error && (
        <p className="editor-error" role="alert">
          {error}
        </p>
      )}

      {photo && !result && (
        <>
          <MaskTools
            tool={tool}
            margin={margin}
            brushSize={brushSize}
            hasMap={map !== null}
            canUndo={brush.strokes.length > 0}
            disabled={busy !== null}
            onTool={setTool}
            onMargin={setMargin}
            onBrushSize={setBrushSize}
            onUndo={undo}
          />
          <div className="editor-actions">
            <button
              className="primary-button"
              disabled={!hasMask || busy !== null}
              onClick={erase}
            >
              Effacer l'objet
            </button>
            <button className="secondary-button" disabled={isErasing} onClick={newPhoto}>
              Nouvelle photo
            </button>
          </div>
        </>
      )}

      {result && (
        <>
          {result.isFallback && (
            <p className="editor-help">
              Le modèle principal n'était pas disponible : le résultat peut être plus flou.
            </p>
          )}
          <div className="editor-actions">
            <a className="primary-button" href={result.url} download={resultName(result.name)}>
              Télécharger
            </a>
            <button
              className="secondary-button"
              disabled={busy !== null}
              onClick={continueFromResult}
            >
              Effacer un autre objet
            </button>
            <button className="secondary-button" disabled={busy !== null} onClick={changeSelection}>
              Corriger la sélection
            </button>
            <button className="secondary-button" disabled={busy !== null} onClick={newPhoto}>
              Nouvelle photo
            </button>
          </div>
        </>
      )}
    </main>
  )
}

function helpText(photo: Photo | null, result: Photo | null, tool: Tool, hasMask: boolean) {
  if (!photo) return 'Choisissez une photo, puis montrez ce qui doit disparaître.'
  if (result) return 'Déplacez la ligne pour comparer avant et après.'
  if (tool === 'add') return 'Peignez sur ce qui doit aussi être effacé.'
  if (tool === 'erase') return 'Peignez sur ce qui doit être gardé.'
  if (hasMask) return 'La zone rose sera effacée. Corrigez-la si besoin, puis effacez.'
  return "Cliquez sur l'objet, ou tracez un rectangle autour : c'est plus précis."
}

function resultName(name: string) {
  return `${name.replace(/\.[^.]+$/, '')}-retouche.png`
}
