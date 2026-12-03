const rows = 128, cols = 768
const buffer = new ArrayBuffer(rows * cols * 4)
const view = new Float32Array(buffer)
for (let i = 0; i < view.length; i++) view[i] = i / 8

function time(label: string, fn: () => any): void {
  for (let i = 0; i < 5; i++) fn()
  const t = performance.now()
  for (let i = 0; i < 20; i++) fn()
  console.log(label, ((performance.now() - t) / 20).toFixed(4))
}

time('per-row Array.from', () => {
  const encoded = new Float32Array(buffer)
  return Array.from({ length: rows }, (_, row) => Array.from(encoded.subarray(row * cols, (row + 1) * cols)))
})
time('flat then slice', () => {
  const encoded = new Float32Array(buffer)
  const flat = Array.from(encoded)
  return Array.from({ length: rows }, (_, row) => flat.slice(row * cols, (row + 1) * cols))
})
time('manual loops', () => {
  const encoded = new Float32Array(buffer)
  const result: number[][] = new Array(rows)
  for (let row = 0; row < rows; row++) {
    const out: number[] = new Array(cols)
    for (let col = 0; col < cols; col++) out[col] = encoded[row * cols + col]
    result[row] = out
  }
  return result
})
