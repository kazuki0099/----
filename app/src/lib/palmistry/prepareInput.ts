import { UNET_INPUT_SIZE } from '../onnx/unet'

export interface CropBox {
  sx: number
  sy: number
  side: number
}

function centerCropBox(sourceWidth: number, sourceHeight: number): CropBox {
  const side = Math.min(sourceWidth, sourceHeight)
  return { sx: (sourceWidth - side) / 2, sy: (sourceHeight - side) / 2, side }
}

// Derives a square crop box centered on the detected hand (instead of blindly
// cropping the center of the frame), using the hand landmarks detected on the
// full, uncropped capture. This is a lightweight stand-in for the original
// pipeline's full homography rectification (code/rectification.py, not
// ported - see docs/poc-results.md): it only normalizes position/scale, not
// rotation/perspective, but it directly fixes the case where the hand isn't
// centered or doesn't fill the frame, which a naive center-crop gets wrong.
export function computeHandCropBox(
  landmarks: { x: number; y: number }[],
  sourceWidth: number,
  sourceHeight: number,
  marginFactor = 1.7
): CropBox {
  const xs = landmarks.map((l) => l.x * sourceWidth)
  const ys = landmarks.map((l) => l.y * sourceHeight)
  const minX = Math.min(...xs)
  const maxX = Math.max(...xs)
  const minY = Math.min(...ys)
  const maxY = Math.max(...ys)

  const centerX = (minX + maxX) / 2
  const centerY = (minY + maxY) / 2
  const bboxSize = Math.max(maxX - minX, maxY - minY)
  const maxSide = Math.min(sourceWidth, sourceHeight)
  const side = Math.min(bboxSize * marginFactor, maxSide)

  const sx = Math.min(Math.max(centerX - side / 2, 0), sourceWidth - side)
  const sy = Math.min(Math.max(centerY - side / 2, 0), sourceHeight - side)
  return { sx, sy, side }
}

// Crops `source` to `box` (defaults to a plain center-square crop), resizes it
// to UNET_INPUT_SIZE with NEAREST sampling (mirrors Image.NEAREST in
// tools.py/detection.py), and flips it horizontally (mirrors the
// cv2.flip(image, 1) convention used throughout code/rectification.py and
// code/measurement.py).
export function prepareUnetInput(
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  box: CropBox = centerCropBox(sourceWidth, sourceHeight)
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = UNET_INPUT_SIZE
  canvas.height = UNET_INPUT_SIZE
  const ctx = canvas.getContext('2d')!
  ctx.imageSmoothingEnabled = false
  ctx.translate(UNET_INPUT_SIZE, 0)
  ctx.scale(-1, 1)
  ctx.drawImage(source, box.sx, box.sy, box.side, box.side, 0, 0, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
  return canvas
}

// Same crop+flip as prepareUnetInput, but at a much higher resolution for
// display purposes. Upscaling the 256px UNet input for the result screen made
// the photo look soft/blurry; cropping straight from the original
// full-resolution capture keeps it sharp. Line coordinates computed in
// UNET_INPUT_SIZE space must be scaled by targetSize/UNET_INPUT_SIZE to line
// up with this crop (the same `box` must be used for both calls).
export function prepareDisplayCrop(
  source: CanvasImageSource,
  sourceWidth: number,
  sourceHeight: number,
  targetSize: number,
  box: CropBox = centerCropBox(sourceWidth, sourceHeight)
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = targetSize
  canvas.height = targetSize
  const ctx = canvas.getContext('2d')!
  ctx.imageSmoothingEnabled = true
  ctx.translate(targetSize, 0)
  ctx.scale(-1, 1)
  ctx.drawImage(source, box.sx, box.sy, box.side, box.side, 0, 0, targetSize, targetSize)
  return canvas
}
