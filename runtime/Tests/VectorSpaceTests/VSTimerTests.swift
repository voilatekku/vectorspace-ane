// Copyright 2025-2026 VoilaTech K.K.
// SPDX-License-Identifier: Apache-2.0
//
//  VSTimerTests.swift
//  VectorSpaceTests
//
//  Pins the semantics of `VSTimer` (they are documented, not changed, in the public release).
//

import Foundation
import Testing
@testable import VectorSpace

@Suite("VSTimer semantics")
struct VSTimerTests {

    @Test("No tokens: derived quantities are nil")
    func empty() {
        let timer = VSTimer()
        #expect(timer.secondsToSecondToken == nil)
        #expect(timer.averageExtSeconds == nil)
        #expect(timer.tokensPerSecond == nil)
    }

    @Test("secondsToSecondToken is the time from the request to the FIRST delivered token")
    func timeToFirstToken() {
        let timer = VSTimer()
        timer.responseRequestedTime = 100.0
        timer.clockExtToken(at: 100.75)
        #expect(timer.secondsToSecondToken == 0.75)
        // One token is not enough for a rate.
        #expect(timer.averageExtSeconds == nil)
        timer.clockExtToken(at: 101.0)
        #expect(timer.secondsToSecondToken == 0.75, "later tokens do not change it")
    }

    @Test("Up to 13 tokens: the mean interval uses all tokens")
    func shortReply() {
        let timer = VSTimer()
        // 13 tokens: a slow first interval of 2 s, then 0.1 s each.
        var time = 10.0
        timer.clockExtToken(at: time)
        time += 2.0
        timer.clockExtToken(at: time)
        for _ in 0..<11 {
            time += 0.1
            timer.clockExtToken(at: time)
        }
        let expected = (2.0 + 11 * 0.1) / 12
        #expect(abs(timer.averageExtSeconds! - expected) < 1e-9)
        #expect(abs(timer.tokensPerSecond! - 1 / expected) < 1e-9)
    }

    @Test("More than 13 tokens: the first 10 tokens are excluded from the rate")
    func longReply() {
        let timer = VSTimer()
        var time = 0.0
        // 10 slow tokens (1 s apart), then 10 fast tokens (0.05 s apart).
        for _ in 0..<10 {
            time += 1.0
            timer.clockExtToken(at: time)
        }
        for _ in 0..<10 {
            time += 0.05
            timer.clockExtToken(at: time)
        }
        // Timestamps 11...20 remain: 9 intervals of 0.05 s.
        #expect(abs(timer.averageExtSeconds! - 0.05) < 1e-9)
        #expect(abs(timer.tokensPerSecond! - 20) < 1e-6)
    }

    @Test("The switch happens between 13 and 14 tokens")
    func boundary() {
        func timer(tokens: Int) -> VSTimer {
            let timer = VSTimer()
            // token i is delivered at i^2 seconds, so early intervals are short and late ones long.
            for i in 0..<tokens {
                timer.clockExtToken(at: Double(i * i))
            }
            return timer
        }
        // 13 tokens: (144 - 0) / 12
        #expect(timer(tokens: 13).averageExtSeconds == 12.0)
        // 14 tokens: timestamps 10...13 -> (169 - 100) / 3
        #expect(timer(tokens: 14).averageExtSeconds == 23.0)
    }

    @Test("Load and prefill durations are plain differences of the recorded stamps")
    func differences() {
        let timer = VSTimer()
        timer.startPrefillLoadTime = 1
        timer.endPrefillLoadTime = 4
        timer.responseRequestedTime = 10
        timer.prefillTokenTime = 12.5
        timer.endExtLoadTime = 12.5
        #expect(timer.prefillLoadSeconds == 3)
        #expect(timer.prefillTokenSeconds == 2.5)
        #expect(timer.extLoadSeconds == 0)
    }
}
