// The default 'onnxruntime-web' entry bundles the JSEP/WebGPU-capable
// threaded wasm build, which has a much larger memory footprint and has been
// observed to throw "RangeError: Out of memory" during session creation on
// iOS Safari. 'onnxruntime-web/wasm' is the plain CPU-wasm-only build
// (no JSEP/WebGPU), which is smaller and avoids that failure - we only ever
// use the 'wasm' execution provider here anyway.
import * as ort from 'onnxruntime-web/wasm'

export const UNET_INPUT_SIZE = 256
export const MASK_THRESHOLD = 0.03 // matches code/detection.py post-processing threshold

// Avoid spinning up a pthread worker pool backed by a large growable
// SharedArrayBuffer, which adds further memory pressure on iOS Safari.
ort.env.wasm.numThreads = 1

let sessionPromise: Promise<ort.InferenceSession> | null = null

function loadSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = fetch('/model/model.onnx')
      .then((r) => r.arrayBuffer())
      .then((buf) => ort.InferenceSession.create(buf, { executionProviders: ['wasm'] }))
  }
  return sessionPromise
}

// canvas must already be UNET_INPUT_SIZE x UNET_INPUT_SIZE, RGB, [0,255].
function canvasToCHWFloat32(canvas: HTMLCanvasElement): Float32Array {
  const ctx = canvas.getContext('2d')!
  const { data } = ctx.getImageData(0, 0, UNET_INPUT_SIZE, UNET_INPUT_SIZE)
  const plane = UNET_INPUT_SIZE * UNET_INPUT_SIZE
  const chw = new Float32Array(3 * plane)
  for (let i = 0; i < plane; i++) {
    chw[i] = data[i * 4] / 255
    chw[plane + i] = data[i * 4 + 1] / 255
    chw[2 * plane + i] = data[i * 4 + 2] / 255
  }
  return chw
}

// Runs the UNet (ONNX) on a 256x256 canvas and returns the raw per-pixel
// logits (model.py's UNet.forward has no final activation - code/detection.py
// thresholds these logits directly at 0.03, not a sigmoid-ed probability).
export async function runUnetRaw(canvas: HTMLCanvasElement): Promise<Float32Array> {
  const session = await loadSession()
  const chw = canvasToCHWFloat32(canvas)
  const inputTensor = new ort.Tensor('float32', chw, [1, 3, UNET_INPUT_SIZE, UNET_INPUT_SIZE])
  const feeds: Record<string, ort.Tensor> = { [session.inputNames[0]]: inputTensor }
  const results = await session.run(feeds)
  return results[session.outputNames[0]].data as Float32Array
}

// Runs the UNet and returns a binary mask (0/1, row-major,
// UNET_INPUT_SIZE*UNET_INPUT_SIZE) thresholded the same way as
// code/detection.py:10 (`x > 0.03`).
export async function runUnetMask(canvas: HTMLCanvasElement): Promise<Uint8Array> {
  const output = await runUnetRaw(canvas)
  const mask = new Uint8Array(UNET_INPUT_SIZE * UNET_INPUT_SIZE)
  for (let i = 0; i < mask.length; i++) {
    mask[i] = output[i] > MASK_THRESHOLD ? 1 : 0
  }
  return mask
}
