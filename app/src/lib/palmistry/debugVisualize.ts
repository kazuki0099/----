// Dev-only helper: renders a binary 0/1 mask (e.g. the UNet output mask, or the
// skeleton) to a small black/white data URL, so it can be eyeballed on the
// result screen to tell apart "the model isn't detecting these pixels at all"
// from "the pixels are there but get filtered/merged away downstream".
export function maskToDataUrl(mask: Uint8Array, width: number, height: number): string {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(width, height)
  for (let i = 0; i < mask.length; i++) {
    const v = mask[i] ? 255 : 0
    image.data[i * 4] = v
    image.data[i * 4 + 1] = v
    image.data[i * 4 + 2] = v
    image.data[i * 4 + 3] = 255
  }
  ctx.putImageData(image, 0, 0)
  return canvas.toDataURL('image/png')
}

// Dev-only helper: renders the UNet's raw per-pixel logits (model.py has no
// final activation) as a sigmoid-mapped grayscale heatmap, so we can see the
// model's continuous confidence everywhere - not just the post-0.03-threshold
// binary mask - to tell apart "no signal at all for this line" from "signal
// present but just below threshold".
export function probabilityMapToDataUrl(raw: Float32Array, width: number, height: number): string {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(width, height)
  for (let i = 0; i < raw.length; i++) {
    const prob = 1 / (1 + Math.exp(-raw[i]))
    const v = Math.round(prob * 255)
    image.data[i * 4] = v
    image.data[i * 4 + 1] = v
    image.data[i * 4 + 2] = v
    image.data[i * 4 + 3] = 255
  }
  ctx.putImageData(image, 0, 0)
  return canvas.toDataURL('image/png')
}
