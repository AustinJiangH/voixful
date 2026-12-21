// Test scratch space. Every temp file or folder a test needs lives under one
// parent, `<temp>/voixful-tests/`, and is removed when the test ends (pass,
// fail or throw). Tests must use this instead of
// `FileManager.default.temporaryDirectory` / `NSTemporaryDirectory()`.

import XCTest
import Foundation

enum TestScratch {
    /// Children older than this are leftovers of crashed or killed runs.
    static let staleAge: TimeInterval = 24 * 60 * 60

    /// `<temp>/voixful-tests/`. The first access in a process creates it and
    /// prunes stale children (Swift runs a static initializer exactly once).
    static let root: URL = {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("voixful-tests", isDirectory: true)
        try? fm.createDirectory(at: root, withIntermediateDirectories: true)
        pruneStale(in: root)
        return root
    }()

    /// Delete direct children of `root` last modified more than `staleAge` ago.
    /// Never touches anything newer or outside `root`. Other test processes may
    /// be pruning at the same time, so every failure is ignored.
    private static func pruneStale(in root: URL) {
        let fm = FileManager.default
        let cutoff = Date().addingTimeInterval(-staleAge)
        guard let children = try? fm.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.contentModificationDateKey],
            options: []) else { return }
        for child in children {
            guard child.deletingLastPathComponent().standardizedFileURL.path
                    == root.standardizedFileURL.path,
                  let modified = try? child.resourceValues(
                    forKeys: [.contentModificationDateKey]).contentModificationDate,
                  modified < cutoff else { continue }
            try? fm.removeItem(at: child)
        }
    }

    /// A fresh unique path under `root` (nothing is created there).
    static func uniqueURL(prefix: String, ext: String = "") -> URL {
        var name = "\(prefix)-\(UUID().uuidString)"
        if !ext.isEmpty { name += ".\(ext)" }
        return root.appendingPathComponent(name)
    }
}

extension XCTestCase {
    /// A unique file URL under `<temp>/voixful-tests/`, removed when this test
    /// ends. The file itself is not created.
    func scratchFile(_ prefix: String, ext: String = "") -> URL {
        let url = TestScratch.uniqueURL(prefix: prefix, ext: ext)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    /// A newly created unique folder under `<temp>/voixful-tests/`, removed
    /// (with its contents) when this test ends.
    func scratchDirectory(_ prefix: String, ext: String = "") throws -> URL {
        let url = TestScratch.uniqueURL(prefix: prefix, ext: ext)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}
