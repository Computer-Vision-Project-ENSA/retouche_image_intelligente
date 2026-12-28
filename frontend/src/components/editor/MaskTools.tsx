import { MAX_MARGIN } from '../../utils/mask'
import type { Tool } from './PhotoStage'

const TOOLS: { id: Tool; label: string }[] = [
  { id: 'select', label: 'Sélectionner' },
  { id: 'add', label: 'Pinceau : ajouter' },
  { id: 'erase', label: 'Pinceau : retirer' },
]

type Props = {
  tool: Tool
  margin: number
  brushSize: number
  hasMap: boolean
  canUndo: boolean
  disabled: boolean
  onTool: (tool: Tool) => void
  onMargin: (margin: number) => void
  onBrushSize: (size: number) => void
  onUndo: () => void
}

/** Tools to correct the mask before erasing. */
export function MaskTools(props: Props) {
  const { tool, margin, brushSize, disabled } = props
  return (
    <div className="tools">
      <div className="tool-group" role="group" aria-label="Outils">
        {TOOLS.map(({ id, label }) => (
          <button
            key={id}
            className="tool-button"
            aria-pressed={tool === id}
            disabled={disabled}
            onClick={() => props.onTool(id)}
          >
            {label}
          </button>
        ))}
        <button
          className="tool-button"
          disabled={disabled || !props.canUndo}
          onClick={props.onUndo}
        >
          ↶ Annuler le trait
        </button>
      </div>
      <label className="tool-slider">
        <span>Marge : {margin} px</span>
        <input
          type="range"
          min={0}
          max={MAX_MARGIN}
          value={margin}
          disabled={disabled || !props.hasMap}
          onChange={(event) => props.onMargin(Number(event.target.value))}
        />
      </label>
      {tool !== 'select' && (
        <label className="tool-slider">
          <span>Taille du pinceau : {brushSize}</span>
          <input
            type="range"
            min={6}
            max={120}
            value={brushSize}
            disabled={disabled}
            onChange={(event) => props.onBrushSize(Number(event.target.value))}
          />
        </label>
      )}
    </div>
  )
}
