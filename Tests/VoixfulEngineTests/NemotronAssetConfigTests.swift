// `NemotronAssetConfig` — the English (no sidecar) vs multilingual
// (`nemotron.json`) asset contract. Pure file parsing; no Core AI model needed.

import XCTest
@testable import VoixfulEngine

final class NemotronAssetConfigTests: XCTestCase {

    private func tempAsset() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nemotron-cfg-\(UUID().uuidString).aimodel")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testMissingSidecarIsEnglish() throws {
        let cfg = try NemotronAssetConfig.load(modelURL: try tempAsset())
        XCTAssertEqual(cfg, .englishDefault)
        XCTAssertEqual(cfg.blankId, 1024)
        XCTAssertFalse(cfg.hasLanguagePrompt)
        XCTAssertNil(cfg.autoPromptSlot)
    }

    func testMultilingualSidecar() throws {
        let asset = try tempAsset()
        let json = """
        {"language_prompt": true, "blank_id": 13087, "num_prompts": 128,
         "cache_last_channel_shape": [1, 24, 56, 1024],
         "cache_last_time_shape": [1, 24, 1024, 8],
         "prompt_dictionary": {"auto": 101, "en-US": 0, "de-DE": 9}}
        """
        try json.write(to: asset.appendingPathComponent("nemotron.json"), atomically: true, encoding: .utf8)
        let cfg = try NemotronAssetConfig.load(modelURL: asset)
        XCTAssertTrue(cfg.hasLanguagePrompt)
        XCTAssertEqual(cfg.blankId, 13087)
        XCTAssertEqual(cfg.cacheLastChannelShape, [1, 24, 56, 1024])
        XCTAssertEqual(cfg.autoPromptSlot, 101)
        XCTAssertEqual(try cfg.promptSlot(for: .deDE), 9)
        // Not in the asset's own table -> error, never another checkpoint's slot.
        XCTAssertThrowsError(try cfg.promptSlot(for: .jaJP))
    }

    func testOutOfRangeSlotRejectedAtLoad() throws {
        let asset = try tempAsset()
        let json = """
        {"language_prompt": true, "blank_id": 13087, "num_prompts": 128,
         "prompt_dictionary": {"auto": 101, "en-US": 128}}
        """
        try json.write(to: asset.appendingPathComponent("nemotron.json"), atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try NemotronAssetConfig.load(modelURL: asset))
    }
}
