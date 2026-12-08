// Cohere Transcribe 2 times words when its asset carries the alignment heads
// (`encode_ts_<F>` + `cohere2_alignment.json`; see Cohere2Alignment.swift).
// Request it with `attributeOptions: [.audioTimeRange]` on the transcriber.

import VoixfulEngine
import VoixfulFullContext

extension Cohere2Engine: WordTimestampingEngine {}
