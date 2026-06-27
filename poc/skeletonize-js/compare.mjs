import { readFileSync } from 'fs'

// Inline JS port (compare.mjs runs under plain Node without a TS build step;
// logic is identical to zhangSuen.ts).
function neighbours(x, y, img) {
  const h = img.length
  const w = img[0].length
  const at = (yy, xx) => (yy >= 0 && yy < h && xx >= 0 && xx < w ? img[yy][xx] : 0)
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

function transitions(n) {
  let count = 0
  for (let i = 0; i < n.length; i++) {
    if (n[i] === 0 && n[(i + 1) % n.length] === 1) count++
  }
  return count
}

function zhangSuenSkeletonize(input) {
  const h = input.length
  const w = input[0].length
  const img = input.map((row) => row.slice())

  let changed = true
  while (changed) {
    changed = false

    const toWhiteStep1 = []
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        if (img[y][x] !== 1) continue
        const n = neighbours(x, y, img)
        const B = n.reduce((a, b) => a + b, 0)
        const A = transitions(n)
        const [P2, P3, P4, P5, P6, P7, P8, P9] = n
        if (B >= 2 && B <= 6 && A === 1 && P2 * P4 * P6 === 0 && P4 * P6 * P8 === 0) {
          toWhiteStep1.push([y, x])
        }
      }
    }
    for (const [y, x] of toWhiteStep1) img[y][x] = 0
    if (toWhiteStep1.length > 0) changed = true

    const toWhiteStep2 = []
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        if (img[y][x] !== 1) continue
        const n = neighbours(x, y, img)
        const B = n.reduce((a, b) => a + b, 0)
        const A = transitions(n)
        const [P2, P3, P4, P5, P6, P7, P8, P9] = n
        if (B >= 2 && B <= 6 && A === 1 && P2 * P4 * P8 === 0 && P2 * P6 * P8 === 0) {
          toWhiteStep2.push([y, x])
        }
      }
    }
    for (const [y, x] of toWhiteStep2) img[y][x] = 0
    if (toWhiteStep2.length > 0) changed = true
  }

  return img
}

const mask = JSON.parse(readFileSync('palm_lines_mask.json', 'utf-8'))
const pythonSkel = JSON.parse(readFileSync('skeleton_python.json', 'utf-8'))

const t0 = performance.now()
const jsSkel = zhangSuenSkeletonize(mask)
const t1 = performance.now()

let mismatch = 0
let jsOn = 0
let pyOn = 0
const h = mask.length
const w = mask[0].length
for (let y = 0; y < h; y++) {
  for (let x = 0; x < w; x++) {
    if (jsSkel[y][x] !== pythonSkel[y][x]) mismatch++
    if (jsSkel[y][x] === 1) jsOn++
    if (pythonSkel[y][x] === 1) pyOn++
  }
}

console.log('grid:', h, 'x', w, '=', h * w, 'pixels')
console.log('JS skeleton foreground pixels:', jsOn)
console.log('Python skeleton foreground pixels:', pyOn)
console.log('mismatched pixels:', mismatch, `(${(100 * mismatch / (h * w)).toFixed(4)}%)`)
console.log('JS thinning time (256x256, Node):', (t1 - t0).toFixed(2), 'ms')
