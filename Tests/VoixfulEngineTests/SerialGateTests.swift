// SerialGate semantics — FIFO order, mutual exclusion under many concurrent
// callers, release on throw, and cancellation of a queued waiter (it leaves
// the queue without owning the gate; nothing leaks, nobody deadlocks).

import XCTest
@testable import VoixfulEngine

/// Lock-protected recorder shared across tasks.
private final class Recorder: @unchecked Sendable {
    private let lock = NSLock()
    private var _order: [Int] = []
    private var _inFlight = 0
    private var _maxInFlight = 0

    var order: [Int] { lock.lock(); defer { lock.unlock() }; return _order }
    var maxInFlight: Int { lock.lock(); defer { lock.unlock() }; return _maxInFlight }
    func enter(_ id: Int) {
        lock.lock(); _order.append(id); _inFlight += 1
        _maxInFlight = max(_maxInFlight, _inFlight); lock.unlock()
    }
    func exit() { lock.lock(); _inFlight -= 1; lock.unlock() }
}

private struct Boom: Error {}

/// An engine-shaped actor: per-call state on the actor, reset at the top of
/// the body and checked after a suspension — corrupted if bodies interleave.
private actor Probe {
    let gate = SerialGate()
    var state = 0
    func run(_ rec: Recorder, id: Int) async throws -> Int {
        try await gate.withLock {
            self.assertIsolated()          // body runs on the caller's actor
            rec.enter(id)
            defer { rec.exit() }
            state = id
            await Task.yield()
            try? await Task.sleep(for: .milliseconds(1))
            return state                    // == id unless another body ran inside
        }
    }
}

final class SerialGateTests: XCTestCase {

    func testMutualExclusionUnderManyConcurrentCallers() async throws {
        let probe = Probe()
        let rec = Recorder()
        let results = try await withThrowingTaskGroup(of: (Int, Int).self) { group in
            for id in 1...64 {
                group.addTask { (id, try await probe.run(rec, id: id)) }
            }
            var out: [(Int, Int)] = []
            for try await r in group { out.append(r) }
            return out
        }
        XCTAssertEqual(results.count, 64)
        XCTAssertEqual(rec.maxInFlight, 1, "two gated bodies ran at once")
        for (id, seen) in results { XCTAssertEqual(seen, id, "body \(id) saw another body's state") }
    }

    func testFIFOOrder() async throws {
        let gate = SerialGate()
        let rec = Recorder()
        try await gate.acquire()           // hold it while the waiters queue up
        var tasks: [Task<Void, Error>] = []
        for id in 1...10 {
            tasks.append(Task {
                try await gate.withLock { rec.enter(id); rec.exit() }
            })
            // Let task `id` reach the queue before starting `id + 1`.
            try await Task.sleep(for: .milliseconds(5))
        }
        await gate.release()
        for t in tasks { try await t.value }
        XCTAssertEqual(rec.order, Array(1...10), "waiters must be admitted in arrival order")
    }

    func testReleaseOnThrow() async throws {
        let gate = SerialGate()
        do {
            _ = try await gate.withLock { () async throws -> Int in throw Boom() }
            XCTFail("expected throw")
        } catch is Boom {}
        // The gate is free again: this would hang if the throw leaked it.
        let v = try await gate.withLock { 7 }
        XCTAssertEqual(v, 7)
    }

    func testCancelledWaiterLeavesQueueWithoutLeakingTheGate() async throws {
        let gate = SerialGate()
        let rec = Recorder()
        try await gate.acquire()

        let first = Task { try await gate.withLock { rec.enter(1); rec.exit() } }
        try await Task.sleep(for: .milliseconds(5))
        let doomed = Task { try await gate.withLock { rec.enter(2); rec.exit() } }
        try await Task.sleep(for: .milliseconds(5))
        let third = Task { try await gate.withLock { rec.enter(3); rec.exit() } }
        try await Task.sleep(for: .milliseconds(5))

        doomed.cancel()                    // cancelled while queued
        do {
            try await doomed.value         // returns promptly, without the gate
            XCTFail("a cancelled waiter must throw")
        } catch is CancellationError {}

        await gate.release()
        try await first.value
        try await third.value
        XCTAssertEqual(rec.order, [1, 3], "cancelled waiter must not run; others keep FIFO order")
        // Not leaked: the gate is free.
        let v = try await gate.withLock { 1 }
        XCTAssertEqual(v, 1)
    }

    func testAlreadyCancelledCallerDoesNoWork() async throws {
        let gate = SerialGate()
        let rec = Recorder()
        let t = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await gate.withLock { rec.enter(1); rec.exit() }
        }
        do { try await t.value; XCTFail("expected CancellationError") } catch is CancellationError {}
        XCTAssertTrue(rec.order.isEmpty)
        let v = try await gate.withLock { 2 }   // free
        XCTAssertEqual(v, 2)
    }

    /// A waiter cancelled AFTER the gate was handed to it owns the gate; withLock
    /// must still release it (it throws instead of running the body).
    func testCancelRacingHandoffNeverLeaks() async throws {
        let gate = SerialGate()
        for _ in 0..<200 {
            try await gate.acquire()
            let waiter = Task { try await gate.withLock { () } }
            await Task.yield()
            await gate.release()
            waiter.cancel()
            _ = try? await waiter.value
            // Hangs here if a cancel/handoff race leaked ownership.
            try await gate.withLock { () }
        }
    }

    func testIgnoringCancellationAlwaysRuns() async throws {
        let gate = SerialGate()
        let rec = Recorder()
        try await gate.acquire()
        let t = Task { await gate.withLockIgnoringCancellation { rec.enter(1); rec.exit() } }
        try await Task.sleep(for: .milliseconds(5))
        t.cancel()
        await gate.release()
        await t.value
        XCTAssertEqual(rec.order, [1], "a reset gated with IgnoringCancellation must still run")
    }
}
