// Port of code/classification.py's group() + backtrack() (lines 100-234).
// Builds a graph of the skeleton (nodes = endpoints/branch points, edges = traced
// pixel runs between them), enumerates every simple path between nodes via
// backtracking, and filters by length/smoothness - exactly mirroring the Python
// control flow and bookkeeping (not a "cleaned up" reimplementation), since the
// downstream feature extraction/classification was tuned against this exact
// algorithm's output.
import type { LinePoint } from './types'

type Point = readonly [number, number]

function key(y: number, x: number): string {
  return `${y}_${x}`
}

function parseKey(k: string): Point {
  const [y, x] = k.split('_').map(Number)
  return [y, x]
}

// Path enumeration over a graph with many degree>=3 nodes is combinatorial
// (classification.py's backtrack() has the same property) - on a noisy real-world
// skeleton (more branch points than the clean, rectified+background-removed
// images the original was tuned on) this can blow up to an impractical number of
// paths/recursive calls. These limits are a robustness addition not present in the
// original; they stop further exploration once enough candidates exist for
// classifyLines() to pick from, or once a time budget is exceeded.
const MAX_CANDIDATE_LINES = 3000
const TIME_BUDGET_MS = 8000

// Replicates classification.py:107-123 backtrack().
function backtrack(
  linesNode: string[][],
  temp: string[],
  graph: Map<string, Map<string, LinePoint[]>>,
  visitedNode: Map<string, boolean>,
  finishedNode: Map<string, boolean>,
  node: string,
  deadline: number
) {
  if (linesNode.length >= MAX_CANDIDATE_LINES || performance.now() > deadline) return
  let endPt = true
  for (const nextNode of graph.get(node)!.keys()) {
    if (linesNode.length >= MAX_CANDIDATE_LINES || performance.now() > deadline) break
    if (!visitedNode.get(nextNode)) {
      endPt = false
      temp.push(nextNode)
      visitedNode.set(nextNode, true)
      finishedNode.set(nextNode, true)
      backtrack(linesNode, temp, graph, visitedNode, finishedNode, nextNode, deadline)
      temp.pop()
      visitedNode.set(nextNode, false)
    }
  }
  if (endPt) {
    linesNode.push([...temp])
  }
}

// Replicates classification.py:129-234 group(). `img` is the skeletonized binary
// mask (flat, row-major, 0/1) of size width*height.
export function group(img: Uint8Array, width: number, height: number): LinePoint[][] {
  const at = (y: number, x: number) => img[y * width + x]

  // (1)-1 find all nodes (endpoints: degree 1, branch points: degree >= 3)
  const count = new Int32Array(width * height)
  const nodes: Point[] = []

  for (let j = 1; j < height - 1; j++) {
    for (let i = 1; i < width - 1; i++) {
      if (at(j, i) === 0) continue
      let nonzero = 0
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (at(j + dy, i + dx) !== 0) nonzero++
        }
      }
      const degree = nonzero - 1
      count[j * width + i] = degree
      if (degree === 1 || degree >= 3) nodes.push([j, i])
    }
  }

  // sort nodes to traverse from upper-left to lower-right
  nodes.sort((a, b) => a[0] + a[1] - (b[0] + b[1]))

  // (1)-2 save all connections
  const graph = new Map<string, Map<string, LinePoint[]>>()
  for (const node of nodes) graph.set(key(...node), new Map())

  const notVisited = new Uint8Array(width * height).fill(1)

  for (const node of nodes) {
    let [y, x] = node
    notVisited[y * width + x] = 0

    // snapshot of available directions from this node, in 3x3 raster order
    const nextPos: [number, number][] = []
    for (let dy = 0; dy <= 2; dy++) {
      for (let dx = 0; dx <= 2; dx++) {
        const ny = y + dy - 1
        const nx = x + dx - 1
        if (ny < 0 || ny >= height || nx < 0 || nx >= width) continue
        if (count[ny * width + nx] !== 0 && notVisited[ny * width + nx] !== 0) {
          nextPos.push([dy, dx])
        }
      }
    }
    if (nextPos.length === 0) continue

    for (const [dy0, dx0] of nextPos) {
      ;[y, x] = node
      let nextY = y + dy0 - 1
      let nextX = x + dx0 - 1
      let dy = dy0
      let dx = dx0
      if (dx === 0 || (dy === 0 && dx === 1)) {
        dy = 2 - dy
        dx = 2 - dx
      }
      const tempLine: LinePoint[] = [
        [y, x, 0, 0],
        [nextY, nextX, dy - 1, dx - 1],
      ]

      if (count[nextY * width + nextX] === 1 || count[nextY * width + nextX] >= 3) {
        notVisited[nextY * width + nextX] = 1
        const startKey = key(tempLine[0][0], tempLine[0][1])
        const endKey = key(tempLine[tempLine.length - 1][0], tempLine[tempLine.length - 1][1])
        graph.get(startKey)!.set(endKey, tempLine)
        graph.get(endKey)!.set(startKey, [...tempLine].reverse())
        continue
      }

      while (true) {
        const cur = tempLine[tempLine.length - 1]
        const cy = cur[0]
        const cx = cur[1]
        notVisited[cy * width + cx] = 0

        let found: [number, number] | null = null
        for (let ddy = 0; ddy <= 2 && !found; ddy++) {
          for (let ddx = 0; ddx <= 2 && !found; ddx++) {
            const ny = cy + ddy - 1
            const nx = cx + ddx - 1
            if (ny < 0 || ny >= height || nx < 0 || nx >= width) continue
            if (count[ny * width + nx] !== 0 && notVisited[ny * width + nx] !== 0) {
              found = [ny, nx]
            }
          }
        }
        if (!found) break

        nextY = found[0]
        nextX = found[1]
        let ndy = nextY - cy
        let ndx = nextX - cx
        if (ndx === -1 || (ndy === -1 && ndx === 0)) {
          ndy = -ndy
          ndx = -ndx
        }
        tempLine.push([nextY, nextX, ndy, ndx])
        notVisited[nextY * width + nextX] = 0

        if (count[nextY * width + nextX] === 1 || count[nextY * width + nextX] >= 3) {
          const startKey = key(tempLine[0][0], tempLine[0][1])
          const endKey = key(tempLine[tempLine.length - 1][0], tempLine[tempLine.length - 1][1])
          graph.get(startKey)!.set(endKey, tempLine)
          graph.get(endKey)!.set(startKey, [...tempLine].reverse())
          notVisited[nextY * width + nextX] = 1
          break
        }
      }
    }
    notVisited[node[0] * width + node[1]] = 1
  }

  // (2) find all possible lines by graph backtracking
  const linesNode: string[][] = []
  const visitedNode = new Map<string, boolean>()
  const finishedNode = new Map<string, boolean>()
  for (const node of nodes) {
    visitedNode.set(key(...node), false)
    finishedNode.set(key(...node), false)
  }

  const deadline = performance.now() + TIME_BUDGET_MS
  for (const node of nodes) {
    const k = key(...node)
    if (!finishedNode.get(k)) {
      const temp = [k]
      visitedNode.set(k, true)
      finishedNode.set(k, true)
      backtrack(linesNode, temp, graph, visitedNode, finishedNode, k, deadline)
    }
    if (linesNode.length >= MAX_CANDIDATE_LINES || performance.now() > deadline) break
  }

  // (3) filter lines with length, direction criteria
  const lines: LinePoint[][] = []
  for (const lineNodeKeys of linesNode) {
    const numNode = lineNodeKeys.length
    if (numNode === 1) continue
    let wrong = false
    const line: LinePoint[] = []
    let prev: Point | null = null
    let cur = parseKey(lineNodeKeys[0])
    for (let i = 1; i < numNode; i++) {
      const nxt = parseKey(lineNodeKeys[i])
      if (
        prev &&
        (cur[0] - prev[0]) * (nxt[0] - cur[0]) + (cur[1] - prev[1]) * (nxt[1] - cur[1]) < 0
      ) {
        wrong = true
        break
      }
      const segment = graph.get(key(...cur))!.get(key(...nxt))!
      line.push(...segment)
      prev = cur
      cur = nxt
    }
    if (wrong || line.length < 10) continue
    lines.push(line)
  }

  return lines
}

// Not present in the original classification.py: backtrack() enumerates every
// simple path through the node graph, so two candidates that connect the same
// pair of endpoints (e.g. via a small loop/branch near one end) end up as
// separate entries with near/exactly-identical coordinates. classify.ts's
// nearest-cluster-center search treated these as distinct choices, but they
// look like the same line when drawn - confirmed via debugClassifiedInfo
// (heart/head/life all resolving to matching start/end coordinates even after
// fixing classify.ts's index-exclusion off-by-one). Deduping by endpoint pair
// (keeping the longest path per pair) removes this redundancy before
// classification.
export function dedupeLinesByEndpoints(lines: LinePoint[][]): LinePoint[][] {
  const best = new Map<string, LinePoint[]>()
  for (const line of lines) {
    const a = key(line[0][0], line[0][1])
    const b = key(line[line.length - 1][0], line[line.length - 1][1])
    const pairKey = a < b ? `${a}|${b}` : `${b}|${a}`
    const existing = best.get(pairKey)
    if (!existing || line.length > existing.length) best.set(pairKey, line)
  }
  return [...best.values()]
}
