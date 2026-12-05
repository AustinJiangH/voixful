// Serializes whole async operations on an engine actor.
//
// Actors are reentrant: while one `transcribe` is suspended in an
// `InferenceFunction.run`, a second call can enter the same actor. Engines that
// keep per-call decode state on the actor (prediction LSTM state, K/V caches,
// streaming encoder caches) would then have that state reset or advanced
// mid-pass by the other call. Wrapping the body in a `SerialGate` makes the
// second call wait until the first one has returned.
//
// Rule for engines (see .claude/skills/add-backend/SKILL.md): every public
// per-call entry point of an engine actor runs its body under the engine's
// gate — `transcribe` always, and any streaming `start`/`feed`/`finish` — even
// when the engine keeps no per-call state on the actor today.

/// FIFO async mutex. `acquire()` suspends until the gate is free.
///
/// Cancellation: a cancellable `acquire()` throws `CancellationError` if the
/// task is already cancelled, or if it is cancelled while queued — the waiter
/// leaves the queue without ever owning the gate, so nothing leaks and the
/// remaining waiters keep their FIFO order. A waiter that was handed the gate
/// before its cancellation was processed simply owns it (and must release it);
/// `withLock` checks cancellation right after acquiring for that case.
public actor SerialGate {
    private var busy = false
    private var waiters: [(id: UInt64, continuation: CheckedContinuation<Void, Error>)] = []
    private var nextID: UInt64 = 0

    public init() {}

    /// Wait for the gate. With `cancellable` (default) a cancelled task never
    /// takes ownership: it throws `CancellationError` instead, whether it was
    /// cancelled before calling or while queued. With `cancellable: false` the
    /// call always ends owning the gate and never throws.
    public func acquire(cancellable: Bool = true) async throws {
        if cancellable { try Task.checkCancellation() }
        guard busy else { busy = true; return }
        let id = nextID
        nextID &+= 1
        if cancellable {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { waiters.append((id, $0)) }
            } onCancel: {
                // Runs on the cancelling thread; hop onto the gate. It is
                // ordered after the append above (we hold the actor until we
                // suspend), and is a no-op if `release()` already handed us
                // the gate.
                Task { await self.cancelWaiter(id) }
            }
        } else {
            try await withCheckedThrowingContinuation { waiters.append((id, $0)) }
        }
        // Ownership was handed to us by release(); `busy` stays true.
    }

    public func release() {
        if waiters.isEmpty {
            busy = false
        } else {
            waiters.removeFirst().continuation.resume()
        }
    }

    private func cancelWaiter(_ id: UInt64) {
        guard let i = waiters.firstIndex(where: { $0.id == id }) else { return }
        waiters.remove(at: i).continuation.resume(throwing: CancellationError())
    }

    /// Run `body` holding the gate, on the CALLER's isolation (the engine
    /// actor), releasing on return or throw. Cancellation-aware: a task that
    /// is cancelled before or while waiting, or that is cancelled by the time
    /// it is admitted, throws `CancellationError` without running `body` — so
    /// a superseded pass does no work and resets no shared state.
    public func withLock<T>(
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async throws -> T {
        try await acquire()
        do {
            try Task.checkCancellation()
            let result = try await body()
            await release()
            return result
        } catch {
            await release()
            throw error
        }
    }

    /// `withLock` for operations that must run even in a cancelled task (a
    /// streaming reset, a synthesis that handles cancellation itself): waits
    /// its FIFO turn regardless of cancellation and always runs `body`.
    public func withLockIgnoringCancellation<T>(
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async rethrows -> T {
        try? await acquire(cancellable: false)   // never throws when not cancellable
        do {
            let result = try await body()
            await release()
            return result
        } catch {
            await release()
            throw error
        }
    }
}
