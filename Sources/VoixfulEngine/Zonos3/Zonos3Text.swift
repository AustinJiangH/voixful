// ZONOS3 text planning: what each generation gets to read.
//
// The model was trained on single utterances: several sentences in ONE
// generation drift into invented sentences and loops, and a word or two alone
// runs on into words the text does not have. So a request is planned as
//
//   collapse line breaks (upstream `collapse_line_breaks`, applied even with
//   normalization off) -> sentences -> very short sentences merged into a
//   neighbour -> any piece still over the token limit hard-split on grapheme
//   boundaries (preferring whitespace / punctuation) by TOKEN count
//
// and every piece is one generation, capped in frames by its length
// (`frameCap`). All of it is pure and unit-tested without an asset.

import Foundation

public enum Zonos3Text {
    // MARK: line breaks

    /// Upstream's `zyphra_textnorm.collapse_line_breaks`: every whitespace run that contains anything but plain
    /// spaces (a line break, a tab, …) becomes one space; runs of plain spaces and single-line text are untouched.
    public static func collapseLineBreaks(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        var run = String.UnicodeScalarView()
        var runHasBreak = false
        func flush() {
            if runHasBreak { out.append(" ") } else { out.append(contentsOf: run) }
            run = String.UnicodeScalarView()
            runHasBreak = false
        }
        for s in text.unicodeScalars {
            if s.properties.isWhitespace {
                run.append(s)
                if s != " " { runHasBreak = true }
            } else {
                if !run.isEmpty { flush() }
                out.append(s)
            }
        }
        if !run.isEmpty { flush() }
        return String(out)
    }

    // MARK: sentences

    /// Sentence enders that need whitespace (or the end of the text) after them.
    static let spacedEnders: Set<Character> = [".", "!", "?", "…", "؟", "۔", "।", "॥"]
    /// Full-width / CJK enders: a sentence ends here whatever follows.
    static let fullWidthEnders: Set<Character> = ["。", "！", "？", "｡", "．"]
    /// Closing quotes and brackets that stay with the sentence they close.
    static let closers: Set<Character> = ["\"", "'", "”", "’", "»", "›", ")", "]", "}", "」", "』", "）", "》", "〉", "】",
                                          "〕", "〗", "〙", "〛", "｣", "］", "｝"]
    /// Opening quotes / brackets stripped from a word before the abbreviation check.
    static let openers: Set<Character> = ["\"", "'", "“", "‘", "«", "‹", "(", "[", "{", "「", "『", "（", "《", "〈", "【"]
    /// Words that end in a period without ending the sentence (lowercased, period dropped). Words with inner
    /// periods whose parts are all one or two letters ("e.g", "U.S", "z.B", "Ph.D") and single letters (initials)
    /// are abbreviations too. Kept free of ordinary words in the languages the model speaks ("mar", "est", "col",
    /// "sept", "ave", "sig" are words in es / fr / it / pt …): those that are also abbreviations only count before a
    /// number (`numberAbbreviations`).
    static let abbreviations: Set<String> = [
        "mr", "mrs", "ms", "mx", "dr", "prof", "sr", "sra", "srta", "jr", "st", "mt", "vs", "eg", "ie", "cf",
        "inc", "ltd", "corp", "approx", "dept", "lt", "sgt", "capt", "cmdr", "gov", "mme", "mlle", "bzw", "usw",
        "ggf", "evtl", "dra", "uds", "blvd",
    ]
    /// Abbreviations only before a number ("No. 5", "Fig. 3", "Mar. 5", "ca. 20"), so "He said no. Then…" and
    /// "Fuimos al mar. Luego…" still split.
    static let numberAbbreviations: Set<String> = [
        "no", "nos", "nr", "fig", "figs", "vol", "p", "pp", "art", "ch", "sec", "pt", "ft", "ca", "approx", "est",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "av", "ave",
    ]

    /// Split `text` into sentences: after `. ! ? …` (and Arabic / Devanagari enders) followed by whitespace, after
    /// full-width `。！？` always; closing quotes / brackets stay with their sentence; a period is not an end in a
    /// number ("3.5"), after an abbreviation ("Dr.", "e.g.", initials) or before a lowercase continuation.
    /// Text without any ender is one sentence. Pieces are trimmed; empty ones dropped.
    public static func sentences(_ text: String) -> [String] {
        let chars = Array(text)
        let n = chars.count
        var out: [String] = []
        var start = 0
        var i = 0
        func emit(_ end: Int) {
            let s = String(chars[start..<end]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !s.isEmpty { out.append(s) }
            start = end
        }
        while i < n {
            let c = chars[i]
            guard spacedEnders.contains(c) || fullWidthEnders.contains(c) else { i += 1; continue }
            var j = i + 1
            var fullWidth = fullWidthEnders.contains(c)
            var onlyPeriods = c == "."
            while j < n, spacedEnders.contains(chars[j]) || fullWidthEnders.contains(chars[j]) || closers.contains(chars[j]) {
                if fullWidthEnders.contains(chars[j]) { fullWidth = true }
                if spacedEnders.contains(chars[j]) && chars[j] != "." { onlyPeriods = false }
                j += 1
            }
            let atEnd = j == n
            if atEnd || fullWidth {
                emit(j)
            } else if chars[j].isWhitespace {
                if !(onlyPeriods && j == i + 1 && periodContinues(chars, period: i, next: j)) &&
                    !continuesLowercase(chars, from: j) {
                    emit(j)
                }
            }
            i = j
        }
        if start < n { emit(n) }
        return out
    }

    /// The word before the period at `period` makes it an abbreviation.
    static func periodContinues(_ chars: [Character], period: Int, next: Int) -> Bool {
        var a = period
        while a > 0 && !chars[a - 1].isWhitespace { a -= 1 }
        var word = Array(chars[a..<period])
        while let f = word.first, openers.contains(f) { word.removeFirst() }
        guard !word.isEmpty else { return false }
        if word.count == 1 && word[0].isLetter { return true }          // an initial: "J. R. Tolkien"
        if word.contains(".") {
            // "e.g.", "U.S.", "z.B.", "Ph.D." — not "a.b@c.org." or "2.0." (a sentence can end in those)
            let parts = word.split(separator: ".")
            return !parts.isEmpty && parts.allSatisfy { $0.count <= 2 && $0.allSatisfy(\.isLetter) }
        }
        let w = String(word).lowercased()
        if abbreviations.contains(w) { return true }
        if numberAbbreviations.contains(w) {
            var k = next
            while k < chars.count && chars[k].isWhitespace { k += 1 }
            return k < chars.count && chars[k].isNumber
        }
        return false
    }

    /// The next word is all lowercase ("… etc. and so on", "Wait... what"): not a new sentence. A word with a
    /// capital inside ("iPhone", "eBay") starts one.
    static func continuesLowercase(_ chars: [Character], from: Int) -> Bool {
        var k = from
        while k < chars.count && (chars[k].isWhitespace || openers.contains(chars[k])) { k += 1 }
        guard k < chars.count && chars[k].isLowercase else { return false }
        while k < chars.count && !chars[k].isWhitespace {
            if chars[k].isUppercase { return false }
            k += 1
        }
        return true
    }

    /// The text has something to read out: a letter or a digit (a request of only punctuation / symbols has not).
    public static func hasSpeakableContent(_ text: String) -> Bool {
        text.contains { $0.isLetter || $0.isNumber }
    }

    // MARK: planning

    /// A "very short" sentence: at most two words and four tokens ("Yes.", "Okay, thanks.", "是的。") — upstream's
    /// short-text rule (`registries/short_text.json`: max_words 2, a few tokens next to a filler sentence).
    public static func isShort(_ sentence: String, tokens: Int) -> Bool {
        sentence.split(whereSeparator: { $0.isWhitespace }).count <= 2 && tokens <= 4
    }

    /// Join two pieces: no space after a full-width ender / closer (CJK text has none), else one space.
    static func join(_ a: String, _ b: String) -> String {
        guard let last = a.last else { return b }
        let fw = fullWidthEnders.contains(last) || ("\u{3000}"..."\u{30FF}").contains(last) ||
            ("\u{FF00}"..."\u{FFEF}").contains(last)
        return fw ? a + b : a + " " + b
    }

    /// The generations for `text`: line breaks collapsed, one sentence per generation, a very short sentence (or one
    /// with no letters or digits, e.g. "…") merged into the next one (else the previous one) when the result fits,
    /// pieces over `maxTokens` hard-split.
    /// `tokens` counts a piece's text tokens (payload ids, no BOS/EOS).
    public static func plan(_ text: String, maxTokens: Int, tokens: (String) -> Int) -> [String] {
        let collapsed = collapseLineBreaks(text).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !collapsed.isEmpty else { return [] }
        var merged: [String] = []
        var pending: String? = nil          // short sentence(s) waiting for the next one
        for s in sentences(collapsed) {
            var candidate = pending.map { join($0, s) } ?? s
            if let p = pending, tokens(candidate) > maxTokens {
                merged.append(p)
                candidate = s
            }
            pending = nil
            if isShort(candidate, tokens: tokens(candidate)) || !hasSpeakableContent(candidate) {
                pending = candidate
            } else {
                merged.append(candidate)
            }
        }
        if let p = pending {
            if let last = merged.last, tokens(join(last, p)) <= maxTokens {
                merged[merged.count - 1] = join(last, p)
            } else {
                merged.append(p)
            }
        }
        return merged.flatMap { tokens($0) > maxTokens ? hardSplit($0, maxTokens: maxTokens, tokens: tokens) : [$0] }
    }

    /// Characters a hard split prefers to cut after.
    static func isBreak(_ c: Character) -> Bool {
        c.isWhitespace || c.isPunctuation || "，、；：,;:".contains(c)
    }

    /// Split `text` into pieces of at most `maxTokens` tokens on grapheme boundaries: each piece is the longest
    /// prefix that fits, cut back to its last whitespace / punctuation when that keeps at least half of it.
    public static func hardSplit(_ text: String, maxTokens: Int, tokens: (String) -> Int) -> [String] {
        var rest = Array(text)
        var out: [String] = []
        while !rest.isEmpty {
            if tokens(String(rest)) <= maxTokens {
                let s = String(rest).trimmingCharacters(in: .whitespaces)
                if !s.isEmpty { out.append(s) }
                break
            }
            // longest fitting prefix (token counts grow with the prefix, up to BPE merges at the cut)
            var lo = 1, hi = rest.count - 1
            while lo < hi {
                let mid = (lo + hi + 1) / 2
                if tokens(String(rest[0..<mid])) <= maxTokens { lo = mid } else { hi = mid - 1 }
            }
            var cut = lo
            if let b = (cut / 2..<cut).reversed().first(where: { isBreak(rest[$0]) }) { cut = b + 1 }
            let s = String(rest[0..<cut]).trimmingCharacters(in: .whitespaces)
            if !s.isEmpty { out.append(s) }
            rest.removeFirst(cut)
        }
        return out
    }

    // MARK: length cap

    /// Characters read out as whole words ("%" → "percent"), counted as this many extra bytes.
    static let symbolWords: Set<Character> = ["%", "$", "€", "£", "¥", "&", "@", "#", "+", "=", "§", "°"]
    static let extraBytesPerDigit = 4
    static let extraBytesPerSymbol = 5

    /// The UTF-8 byte length the speaking-rate condition measures, with ASCII digits and symbols counted as the
    /// words they are read as: the text is not normalized, so "555 0199" is spoken digit by digit — 8 bytes that
    /// take ~3 s (measured: 4.3 bytes/s, below the slowest rate edge, until digits counted 5 bytes each).
    public static func spokenBytes(_ text: String) -> Int {
        var n = text.utf8.count
        for c in text {
            if c.isASCII && c.isNumber { n += extraBytesPerDigit } else if symbolWords.contains(c) { n += extraBytesPerSymbol }
        }
        return n
    }

    /// Generated frames allowed for a piece of `utf8Bytes` bytes: what the slowest speech rate needs, plus a margin
    /// — `ceil(frameRate × bytes / slowestRate) + marginFrames`. A take that has not ended by then is running on.
    public static func frameCap(utf8Bytes: Int, slowestRate: Double, marginFrames: Int, frameRate: Double = 15) -> Int {
        Int((frameRate * Double(utf8Bytes) / slowestRate).rounded(.up)) + marginFrames
    }
}
