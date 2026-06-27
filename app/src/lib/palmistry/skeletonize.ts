// Zhang-Suen thinning. Stand-in for skimage.morphology.skeletonize() used by
// code/classification.py:359. Validated against the Python reference output in
// docs/poc-results.md (PoC-4): 0.1465% pixel mismatch on a real UNet mask, with the
// JS version producing a slightly thicker skeleton. Operates on a flat row-major
// Uint8Array (0/1) of size width*height.

function neighbours(x: number, y: number, img: Uint8Array, width: number, height: number): number[] {
  const at = (yy: number, xx: number) =>
    yy >= 0 && yy < height && xx >= 0 && xx < width ? img[yy * width + xx] : 0
  return [
    at(y - 1, x),
    at(y - 1, x + 1),
    at(y, x + 1),
    at(y + 1, x + 1),
    at(y + 1, x),
    at(y + 1, x - 1),
    at(y, x - 1),
    at(y - 1, x - 1),
  ]
}

function transitions(n: number[]): number {
  let count = 0
  for (let i = 0; i < n.length; i++) {
    if (n[i] === 0 && n[(i + 1) % n.length] === 1) count++
  }
  return count
}

export function zhangSuenSkeletonize(input: Uint8Array, width: number, height: number): Uint8Array {
  const img = new Uint8Array(input)

  let changed = true
  while (changed) {
    changed = false

    const toWhiteStep1: number[] = []
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const idx = y * width + x
        if (img[idx] !== 1) continue
        const n = neighbours(x, y, img, width, height)
        const B = n.reduce((a, b) => a + b, 0)
        const A = transitions(n)
        const [P2, , P4, , P6, , P8] = n
        if (B >= 2 && B <= 6 && A === 1 && P2 * P4 * P6 === 0 && P4 * P6 * P8 === 0) {
          toWhiteStep1.push(idx)
        }
      }
    }
    for (const idx of toWhiteStep1) img[idx] = 0
    if (toWhiteStep1.length > 0) changed = true

    const toWhiteStep2: number[] = []
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const idx = y * width + x
        if (img[idx] !== 1) continue
        const n = neighbours(x, y, img, width, height)
        const B = n.reduce((a, b) => a + b, 0)
        const A = transitions(n)
        const [P2, , P4, , P6, , P8] = n
        if (B >= 2 && B <= 6 && A === 1 && P2 * P4 * P8 === 0 && P2 * P6 * P8 === 0) {
          toWhiteStep2.push(idx)
        }
      }
    }
    for (const idx of toWhiteStep2) img[idx] = 0
    if (toWhiteStep2.length > 0) changed = true
  }

  return img
}
