// Removes small connected components (4-connectivity) from a binary 0/1 mask.
// The UNet mask occasionally contains tiny noise specks (a few stray pixels
// from background-removal/JPEG artifacts) that, once skeletonized, surface as
// short bogus line candidates unrelated to any real palm crease. Stripping
// components below `minSize` pixels before skeletonization filters these out.
export function removeSmallComponents(
  mask: Uint8Array,
  width: number,
  height: number,
  minSize: number
): Uint8Array {
  const out = new Uint8Array(mask)
  const visited = new Uint8Array(mask.length)
  const stack: number[] = []

  for (let start = 0; start < out.length; start++) {
    if (out[start] === 0 || visited[start]) continue

    stack.length = 0
    stack.push(start)
    visited[start] = 1
    const component = [start]

    while (stack.length > 0) {
      const idx = stack.pop()!
      const x = idx % width
      const y = (idx - x) / width
      const neighbors = [
        x > 0 ? idx - 1 : -1,
        x < width - 1 ? idx + 1 : -1,
        y > 0 ? idx - width : -1,
        y < height - 1 ? idx + width : -1,
      ]
      for (const n of neighbors) {
        if (n >= 0 && out[n] === 1 && !visited[n]) {
          visited[n] = 1
          stack.push(n)
          component.push(n)
        }
      }
    }

    if (component.length < minSize) {
      for (const idx of component) out[idx] = 0
    }
  }

  return out
}
