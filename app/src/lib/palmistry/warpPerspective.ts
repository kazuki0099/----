import { invertMat3, applyHomography, type Mat3 } from './homography'

// Pure Canvas2D/JS equivalent of cv2.warpPerspective(image, H, size,
// borderMode=cv2.BORDER_REPLICATE): for each output pixel, maps backward
// through H^-1 to find the corresponding source pixel (bilinear-sampled,
// clamped to the source bounds to replicate edge pixels like OpenCV's
// BORDER_REPLICATE).
function sampleBilinearClamped(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  x: number,
  y: number
): [number, number, number, number] {
  const cx = Math.min(Math.max(x, 0), width - 1)
  const cy = Math.min(Math.max(y, 0), height - 1)
  const x0 = Math.floor(cx)
  const y0 = Math.floor(cy)
  const x1 = Math.min(x0 + 1, width - 1)
  const y1 = Math.min(y0 + 1, height - 1)
  const fx = cx - x0
  const fy = cy - y0
  const idx = (xx: number, yy: number) => (yy * width + xx) * 4

  const out: [number, number, number, number] = [0, 0, 0, 0]
  for (let c = 0; c < 4; c++) {
    const v00 = data[idx(x0, y0) + c]
    const v10 = data[idx(x1, y0) + c]
    const v01 = data[idx(x0, y1) + c]
    const v11 = data[idx(x1, y1) + c]
    const v0 = v00 * (1 - fx) + v10 * fx
    const v1 = v01 * (1 - fx) + v11 * fx
    out[c] = v0 * (1 - fy) + v1 * fy
  }
  return out
}

export function warpPerspective(
  source: HTMLCanvasElement,
  homography: Mat3,
  outWidth: number,
  outHeight: number
): HTMLCanvasElement {
  const srcCtx = source.getContext('2d')!
  const srcImage = srcCtx.getImageData(0, 0, source.width, source.height)
  const srcData = srcImage.data

  const out = document.createElement('canvas')
  out.width = outWidth
  out.height = outHeight
  const outCtx = out.getContext('2d')!
  const outImage = outCtx.createImageData(outWidth, outHeight)
  const outData = outImage.data

  const inv = invertMat3(homography)

  for (let y = 0; y < outHeight; y++) {
    for (let x = 0; x < outWidth; x++) {
      const [sx, sy] = applyHomography(inv, x, y)
      const [r, g, b, a] = sampleBilinearClamped(srcData, source.width, source.height, sx, sy)
      const di = (y * outWidth + x) * 4
      outData[di] = r
      outData[di + 1] = g
      outData[di + 2] = b
      outData[di + 3] = a
    }
  }

  outCtx.putImageData(outImage, 0, 0)
  return out
}
