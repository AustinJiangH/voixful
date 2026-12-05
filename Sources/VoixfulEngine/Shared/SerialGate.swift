// Serializes whole async operations on an engine actor.
//
// Actors are reentrant: while one `transcribe` is suspended in an
// `InferenceFunction.run`, a second call can enter the same actor. Engines that
// keep per-call decode state on the actor (the SALM backends' K/V caches) would
// then have that state overwritten mid-decode. Wrapping the body in a
// `SerialGate` makes the second call wait until the first one has returned.

/// FIFO async mutex. `acquire()` suspends until the gate is free.
public actor SerialGate {
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    public init() {}

    public func acquire() async {
        guard busy else { busy = true; return }
        await withCheckedContinuation { waiters.append($0) }
        // Ownership was handed to us by release(); `busy` stays true.
    }

    public func release() {
        if waiters.isEmpty {
            busy = false
        } else {
            waiters.removeFirst().resume()
        }
    }

}
