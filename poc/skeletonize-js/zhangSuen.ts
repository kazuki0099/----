// Zhang-Suen thinning, JS/TS port for browser use.
// skimage.morphology.skeletonize()'s default method implements the Zhang & Suen (1984)
// thinning algorithm (https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.skeletonize),
// which is what code/classification.py:359 relies on. This file is a from-scratch JS
// reimplementation of that same algorithm (not a transliteration of skimage's C/Cython
// internals), intended to be compared pixel-by-pixel against the Python reference output.

export type BinaryGrid = number[][] // rows x cols, values 0 or 1

function neighbours(x: number, y: number, img: BinaryGrid): number[] {
  const h = img.length
  const w = img[0].length
  const at = (yy: number, xx: number) => (yy >= 0 && yy < h && xx >= 0 && xx < w ? img[yy][xx] : 0)
  // P2..P9 clockwise starting north, as in the classic Zhang-Suen formulation
  return [
    at(y - 1, x), // P2 N
    at(y - 1, x + 1), // P3 NE
    at(y, x + 1), // P4 E
    at(y + 1, x + 1), // P5 SE
    at(y + 1, x), // P6 S
    at(y + 1, x - 1), // P7 SW
    at(y, x - 1), // P8 W
    at(y - 1, x - 1), // P9 NW
  ]
}

function transitions(n: number[]): number {
  let count = 0
  for (let i = 0; i < n.length; i++) {
    if (n[i] === 0 && n[(i + 1) % n.length] === 1) count++
  }
  return count
}

export function zhangSuenSkeletonize(input: BinaryGrid): BinaryGrid {
  const h = input.length
  const w = input[0].length
  const img: BinaryGrid = input.map((row) => row.slice())

  let changed = true
  while (changed) {
    changed = false

    // Step 1
    const toWhiteStep1: [number, number][] = []
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        if (img[y][x] !== 1) continue
        const n = neighbours(x, y, img)
        const B = n.reduce((a, b) => a + b, 0)
        const A = transitions(n)
        const [P2, P3, P4, P5, P6, P7, P8, P9] = n
        if (
          B >= 2 &&
          B <= 6 &&
          A === 1 &&
          P2 * P4 * P6 === 0 &&
          P4 * P6 * P8 === 0
        ) {
          toWhiteStep1.push([y, x])
        }
      }
    }
    for (const [y, x] of toWhiteStep1) img[y][x] = 0
    if (toWhiteStep1.length > 0) changed = true

    // Step 2
    const toWhiteStep2: [number, number][] = []
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        if (img[y][x] !== 1) continue
        const n = neighbours(x, y, img)
        const B = n.reduce((a, b) => a + b, 0)
        const A = transitions(n)
        const [P2, P3, P4, P5, P6, P7, P8, P9] = n
        if (
          B >= 2 &&
          B <= 6 &&
          A === 1 &&
          P2 * P4 * P8 === 0 &&
          P2 * P6 * P8 === 0
        ) {
          toWhiteStep2.push([y, x])
        }
      }
    }
    for (const [y, x] of toWhiteStep2) img[y][x] = 0
    if (toWhiteStep2.length > 0) changed = true
  }

  return img
}
