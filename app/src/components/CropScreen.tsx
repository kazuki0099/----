import { useEffect, useRef, useState } from 'react'

interface CropScreenProps {
  imageDataUrl: string
  // optional MediaPipe-suggested crop (hand bbox) in the source image's natural
  // pixel coords; if given, the crop frame starts here instead of centered.
  suggestedCrop?: { sx: number; sy: number; size: number }
  // crop rect in the SOURCE image's natural pixel coordinates (always square)
  onConfirm: (crop: { sx: number; sy: number; size: number }) => void
  onCancel: () => void
}

interface ImgLayout {
  // displayed image bounds within the container (px), plus natural size
  x: number
  y: number
  w: number
  h: number
  naturalW: number
  naturalH: number
}

interface Box {
  x: number
  y: number
  size: number
}

const HANDLE = 28 // px touch target for the resize corner

// Manual square-crop step: lets the user frame the palm tightly themselves
// before analysis. Auto hand-detection fails most often when the hand is small
// in the frame or surrounded by skin-toned background; cropping to the palm
// gives the downstream pipeline a large, clean region and greatly cuts down on
// "couldn't detect" retakes.
export function CropScreen({ imageDataUrl, suggestedCrop, onConfirm, onCancel }: CropScreenProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const imgRef = useRef<HTMLImageElement>(null)
  const [layout, setLayout] = useState<ImgLayout | null>(null)
  const [box, setBox] = useState<Box>({ x: 0, y: 0, size: 0 })
  const drag = useRef<
    | null
    | { mode: 'move' | 'resize'; pointerX: number; pointerY: number; orig: Box }
  >(null)

  function computeLayout() {
    const container = containerRef.current
    const img = imgRef.current
    if (!container || !img || !img.naturalWidth) return
    const cw = container.clientWidth
    const ch = container.clientHeight
    const scale = Math.min(cw / img.naturalWidth, ch / img.naturalHeight)
    const w = img.naturalWidth * scale
    const h = img.naturalHeight * scale
    const x = (cw - w) / 2
    const y = (ch - h) / 2
    const lay: ImgLayout = { x, y, w, h, naturalW: img.naturalWidth, naturalH: img.naturalHeight }
    setLayout(lay)
    if (suggestedCrop) {
      // map the MediaPipe-suggested crop (natural coords) into display coords
      setBox(
        clampBox(
          {
            x: x + suggestedCrop.sx * scale,
            y: y + suggestedCrop.sy * scale,
            size: suggestedCrop.size * scale,
          },
          lay
        )
      )
    } else {
      const size = Math.min(w, h) * 0.8
      setBox({ x: x + (w - size) / 2, y: y + (h - size) / 2, size })
    }
  }

  useEffect(() => {
    const onResize = () => computeLayout()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  function clampBox(b: Box, lay: ImgLayout): Box {
    const minSize = 40
    let size = Math.max(minSize, Math.min(b.size, lay.w, lay.h))
    let x = Math.min(Math.max(b.x, lay.x), lay.x + lay.w - size)
    let y = Math.min(Math.max(b.y, lay.y), lay.y + lay.h - size)
    return { x, y, size }
  }

  function pointerPos(e: React.PointerEvent): { px: number; py: number } {
    const rect = containerRef.current!.getBoundingClientRect()
    return { px: e.clientX - rect.left, py: e.clientY - rect.top }
  }

  function onPointerDown(e: React.PointerEvent) {
    if (!layout) return
    const { px, py } = pointerPos(e)
    const handleX = box.x + box.size
    const handleY = box.y + box.size
    const onHandle = Math.abs(px - handleX) <= HANDLE && Math.abs(py - handleY) <= HANDLE
    drag.current = {
      mode: onHandle ? 'resize' : 'move',
      pointerX: px,
      pointerY: py,
      orig: box,
    }
    ;(e.target as Element).setPointerCapture(e.pointerId)
  }

  function onPointerMove(e: React.PointerEvent) {
    if (!drag.current || !layout) return
    const { px, py } = pointerPos(e)
    const dx = px - drag.current.pointerX
    const dy = py - drag.current.pointerY
    const orig = drag.current.orig
    if (drag.current.mode === 'move') {
      setBox(clampBox({ ...orig, x: orig.x + dx, y: orig.y + dy }, layout))
    } else {
      const delta = Math.max(dx, dy)
      setBox(clampBox({ ...orig, size: orig.size + delta }, layout))
    }
  }

  function onPointerUp() {
    drag.current = null
  }

  function confirm() {
    if (!layout) return
    const scale = layout.naturalW / layout.w
    const sx = (box.x - layout.x) * scale
    const sy = (box.y - layout.y) * scale
    const size = box.size * scale
    onConfirm({ sx, sy, size })
  }

  return (
    <div className="flex h-full flex-col bg-black text-white">
      <div className="px-4 pt-4 text-center">
        <p className="text-sm font-semibold">手のひらの範囲を確認</p>
        <p className="mt-1 text-xs text-white/50">
          自動で手のひらに枠を合わせました。ズレている場合は枠をドラッグして移動、右下の角で拡大・縮小できます。
        </p>
      </div>

      <div
        ref={containerRef}
        className="relative flex-1 touch-none overflow-hidden"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        <img
          ref={imgRef}
          src={imageDataUrl}
          alt="captured"
          onLoad={computeLayout}
          className="pointer-events-none absolute inset-0 h-full w-full object-contain"
        />

        {layout && (
          <>
            {/* dark overlay outside the crop box (4 rectangles) */}
            <div className="pointer-events-none absolute inset-0">
              <div
                className="absolute bg-black/60"
                style={{ left: 0, top: 0, width: '100%', height: box.y }}
              />
              <div
                className="absolute bg-black/60"
                style={{ left: 0, top: box.y + box.size, width: '100%', bottom: 0 }}
              />
              <div
                className="absolute bg-black/60"
                style={{ left: 0, top: box.y, width: box.x, height: box.size }}
              />
              <div
                className="absolute bg-black/60"
                style={{ left: box.x + box.size, top: box.y, right: 0, height: box.size }}
              />
            </div>

            {/* crop frame */}
            <div
              className="pointer-events-none absolute border-2 border-fuchsia-400"
              style={{ left: box.x, top: box.y, width: box.size, height: box.size }}
            />
            {/* resize handle (bottom-right) */}
            <div
              className="pointer-events-none absolute rounded-full bg-fuchsia-400"
              style={{
                left: box.x + box.size - 10,
                top: box.y + box.size - 10,
                width: 20,
                height: 20,
              }}
            />
          </>
        )}
      </div>

      <div className="flex gap-3 bg-zinc-900 p-4">
        <button
          type="button"
          onClick={onCancel}
          className="flex-1 rounded-full bg-white/10 px-4 py-3 text-sm font-medium text-white/80"
        >
          戻る
        </button>
        <button
          type="button"
          onClick={confirm}
          className="flex-[2] rounded-full bg-fuchsia-500 px-4 py-3 text-sm font-semibold text-white shadow-lg shadow-fuchsia-500/30"
        >
          この範囲で診断する
        </button>
      </div>
    </div>
  )
}
