import { add } from "affon:ops"
import { describe, expect, test } from "std:test"
import { Session, Tensor, program } from "affon:core"

describe("Program execution lifecycle", () => {
  test("supports optional deterministic disposal and safe child lifetimes", () => {
    const identity = program("lifetime_identity", p => p.argument("value", Tensor.f32([2])))
    const session = new Session()
    const value = session.tensor([1, 2])

    expect(value.disposed).toBe(false)
    expect(session.owns(value)).toBe(true)
    value[Symbol.dispose]()
    expect(value.disposed).toBe(true)
    expect(session.owns(value)).toBe(false)
    expect(() => session.compile(identity).run({ value })).toThrow("not a Tensor owned by this Session")

    const live = session.tensor([3, 4])
    session.dispose()
    expect(session.owns(live)).toBe(false)
    expect(() => add(live, live)).toThrow("Session has been disposed")
    expect(live.to_array()).toEqual([3, 4])
    live.dispose()
    expect(live.disposed).toBe(true)
  })

  test("recompiles Programs after a cached Executable is disposed", () => {
    const source = program("recompile_identity", p => p.argument("value", Tensor.f32([2])))
    const session = new Session()
    const first = session.compile(source)
    first.dispose()

    expect(first.disposed).toBe(true)
    const rejected = session.tensor([1, 2])
    expect(() => first.run({ value: rejected })).toThrow("Executable has been disposed")
    rejected.dispose()

    const second = session.compile(source)
    const value = session.tensor([3, 4])
    const result = second.run({ value })
    expect(second === first).toBe(false)
    expect(second.disposed).toBe(false)
    expect(result.to_array()).toEqual([3, 4])

    result.dispose()
    value.dispose()
    session.dispose()
    expect(second.disposed).toBe(true)
  })

  test("caches compiled executables by Program identity", () => {
    const first = program("same_name", p => {
      const value = p.argument("value", Tensor.f32([2]))
      add(value, value)
      return value
    })
    const second = program("same_name", p => {
      const value = p.argument("value", Tensor.f32([2]))
      return add(value, value)
    })
    expect(first.provenance === second.provenance).toBe(false)

    const session = new Session()
    const value = session.tensor([2, 3])
    const firstExecutable = session.compile(first)
    const secondExecutable = session.compile(second)
    const firstResult = firstExecutable.run({ value })
    const secondResult = secondExecutable.run({ value })

    expect(firstExecutable === secondExecutable).toBe(false)
    expect(firstResult.to_array()).toEqual([2, 3])
    expect(secondResult.to_array()).toEqual([4, 6])

    firstResult.dispose()
    secondResult.dispose()
    value.dispose()
    session.dispose()
  })

  test("recycles tensor slots so a long dispose loop keeps working", () => {
    // Handles used to be allocated monotonically, so a resident process that
    // disposed every result still hit "Tensor capacity exhausted" after
    // 16384 tensors. Stay past that cap and keep checking values.
    const session = new Session()
    try {
      for (let round = 0; round < 20000; round++) {
        const value = session.tensor([round % 7, round % 5])
        if (round % 2500 === 0) expect(value.to_array()).toEqual([round % 7, round % 5])
        value.dispose()
      }
    } finally { session.dispose() }
  })

  test("recycles executable slots across compile and dispose", () => {
    const session = new Session()
    try {
      const source = program("recycled_compile", p => add(p.argument("value", Tensor.f32([2])), p.argument("other", Tensor.f32([2]))))
      const value = session.tensor([1, 2])
      const other = session.tensor([3, 4])
      for (let round = 0; round < 5000; round++) {
        const executable = session.compile(source)
        if (round % 1000 === 0) {
          const result = executable.run({ value, other })
          expect(result.to_array()).toEqual([4, 6])
          result.dispose()
        }
        executable.dispose()
      }
      value.dispose(); other.dispose()
    } finally { session.dispose() }
  })

  test("rejects a stale Tensor wrapper after its slot is reused", () => {
    // Recycling makes this the soundness guard: without a generation stamp the
    // disposed wrapper would resolve to whichever live tensor took its handle.
    const session = new Session()
    try {
      const first = session.tensor([1, 2])
      const second = session.tensor([9, 9])
      first.dispose()
      const replacement = session.tensor([3, 4])
      expect(replacement.to_array()).toEqual([3, 4])
      expect(second.to_array()).toEqual([9, 9])
      expect(() => first.to_array()).toThrow("Tensor has been disposed")
      expect(() => first.item()).toThrow("Tensor has been disposed")
      expect(() => add(first, second)).toThrow("tensor is not owned by a Session")
      replacement.dispose(); second.dispose()
    } finally { session.dispose() }
  })

  test("rejects a stale Executable wrapper after its slot is reused", () => {
    const session = new Session()
    try {
      const source = program("stale_executable", p => add(p.argument("value", Tensor.f32([2])), p.argument("other", Tensor.f32([2]))))
      const value = session.tensor([1, 2])
      const other = session.tensor([3, 4])
      const first = session.compile(source)
      first.dispose()
      const replacement = session.compile(source)
      expect(replacement.run({ value, other }).to_array()).toEqual([4, 6])
      expect(() => first.run({ value, other })).toThrow("Executable has been disposed")
      value.dispose(); other.dispose()
    } finally { session.dispose() }
  })

})
