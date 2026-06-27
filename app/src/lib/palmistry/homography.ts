// Pure-JS homography (perspective transform) estimation - a lightweight
// stand-in for cv2.findHomography(..., cv2.RANSAC, ...) used by
// code/rectification.py, without depending on OpenCV.js (whose ~11MB WASM
// module proved unreliable on mobile Safari - see pipeline.ts history).
// Solved via ordinary least squares (DLT), with no RANSAC outlier rejection:
// unlike a general point-matching problem, here all 21 points come from a
// single hand-landmark detection, so there's no correspondence ambiguity to
// guard against.
export type Mat3 = [number, number, number, number, number, number, number, number, number]

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length
  const M = A.map((row, i) => [...row, b[i]])

  for (let col = 0; col < n; col++) {
    let pivotRow = col
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivotRow][col])) pivotRow = r
    }
    ;[M[col], M[pivotRow]] = [M[pivotRow], M[col]]

    const pivot = M[col][col]
    for (let c = col; c <= n; c++) M[col][c] /= pivot

    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const factor = M[r][col]
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c]
    }
  }

  return M.map((row) => row[n])
}

// Solves H (3x3, h8=1, row-major) such that for each i: dst[i] ~ H * [src[i], 1]
// (in homogeneous coordinates), via least squares over all correspondences.
export function computeHomography(src: [number, number][], dst: [number, number][]): Mat3 {
  const A: number[][] = []
  const b: number[] = []
  for (let i = 0; i < src.length; i++) {
    const [x, y] = src[i]
    const [u, v] = dst[i]
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y])
    b.push(u)
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y])
    b.push(v)
  }

  const AtA: number[][] = Array.from({ length: 8 }, () => new Array(8).fill(0))
  const Atb: number[] = new Array(8).fill(0)
  for (let i = 0; i < 8; i++) {
    for (let j = 0; j < 8; j++) {
      let s = 0
      for (let k = 0; k < A.length; k++) s += A[k][i] * A[k][j]
      AtA[i][j] = s
    }
    let s = 0
    for (let k = 0; k < A.length; k++) s += A[k][i] * b[k]
    Atb[i] = s
  }

  const h = solveLinearSystem(AtA, Atb)
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]
}

export function invertMat3(m: Mat3): Mat3 {
  const [m0, m1, m2, m3, m4, m5, m6, m7, m8] = m
  const det = m0 * (m4 * m8 - m5 * m7) - m1 * (m3 * m8 - m5 * m6) + m2 * (m3 * m7 - m4 * m6)
  return [
    (m4 * m8 - m5 * m7) / det,
    (m2 * m7 - m1 * m8) / det,
    (m1 * m5 - m2 * m4) / det,
    (m5 * m6 - m3 * m8) / det,
    (m0 * m8 - m2 * m6) / det,
    (m2 * m3 - m0 * m5) / det,
    (m3 * m7 - m4 * m6) / det,
    (m1 * m6 - m0 * m7) / det,
    (m0 * m4 - m1 * m3) / det,
  ]
}

export function applyHomography(m: Mat3, x: number, y: number): [number, number] {
  const w = m[6] * x + m[7] * y + m[8]
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w]
}
