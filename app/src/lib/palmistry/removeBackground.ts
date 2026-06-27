// Port of code/tools.py:12-26 remove_background(), using plain Canvas2D pixel
// manipulation instead of OpenCV.js (OpenCV.js is an ~11MB module whose WASM
// init proved unreliable/slow on mobile Safari in testing - this single
// HSV-threshold operation doesn't need it).
//
// Original: convert to HSV, inRange([0,20,80], [50,255,255]) -> mask, bitwise_and
// the source with itself under that mask, then re-threshold the masked result's
// green channel (THRESH_BINARY_INV, 10) and set the original image to white
// wherever that second threshold is 255. Net effect (worked out from the exact
// sequence of operations): a pixel keeps its original color only if its HSV is
// within range AND its (post-mask) green channel is > 10; otherwise it's set to
// white. H/S/V below use OpenCV's scale (H: 0-180, S/V: 0-255), matching the
// original's threshold constants.
function rgbToHsvCvScale(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255
  const gn = g / 255
  const bn = b / 255
  const max = Math.max(rn, gn, bn)
  const min = Math.min(rn, gn, bn)
  const delta = max - min

  let h = 0
  if (delta !== 0) {
    if (max === rn) h = 60 * (((gn - bn) / delta) % 6)
    else if (max === gn) h = 60 * ((bn - rn) / delta + 2)
    else h = 60 * ((rn - gn) / delta + 4)
  }
  if (h < 0) h += 360

  const s = max === 0 ? 0 : delta / max
  const v = max
  return [h / 2, s * 255, v * 255]
}

export async function removeBackground(source: HTMLCanvasElement): Promise<HTMLCanvasElement> {
  const width = source.width
  const height = source.height
  const ctx = source.getContext('2d')!
  const { data } = ctx.getImageData(0, 0, width, height)

  const out = document.createElement('canvas')
  out.width = width
  out.height = height
  const outCtx = out.getContext('2d')!
  const outImage = outCtx.createImageData(width, height)
  const outData = outImage.data

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i]
    const g = data[i + 1]
    const b = data[i + 2]
    const [h, s, v] = rgbToHsvCvScale(r, g, b)

    const inRange = h >= 0 && h <= 50 && s >= 20 && s <= 255 && v >= 80 && v <= 255
    const keep = inRange && g > 10

    if (keep) {
      outData[i] = r
      outData[i + 1] = g
      outData[i + 2] = b
    } else {
      outData[i] = 255
      outData[i + 1] = 255
      outData[i + 2] = 255
    }
    outData[i + 3] = 255
  }

  outCtx.putImageData(outImage, 0, 0)
  return out
}
