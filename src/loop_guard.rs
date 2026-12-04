//! UTF-8-safe trailing repetition loop detector for streaming model outputs.

use std::collections::VecDeque;

/// Details recorded when a model stream triggers repetition loop interruption.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopDetection {
    /// Length in Unicode scalar values (`char`s) of the repeating period.
    pub period_chars: usize,
    /// Number of consecutive identical trailing repeats detected.
    pub repeat_count: usize,
    /// Truncated sample of the repeating pattern for diagnostics.
    pub sample_snippet: String,
}

/// Sliding character-window detector for periodic and degenerate repetition loops.
#[derive(Debug, Clone)]
pub struct LoopDetector {
    window_chars: usize,
    threshold: usize,
    max_history: usize,
    buffer: VecDeque<char>,
}

impl LoopDetector {
    /// Creates a detector checking trailing periods up to `window_chars` repeated `threshold` times.
    pub fn new(window_chars: usize, threshold: usize) -> Self {
        let window_chars = window_chars.max(12);
        let threshold = threshold.max(2);
        let max_history = window_chars.saturating_mul(threshold).saturating_add(256);
        Self {
            window_chars,
            threshold,
            max_history,
            buffer: VecDeque::with_capacity(max_history.min(4096)),
        }
    }

    /// Appends `text` to the rolling buffer and returns a [`LoopDetection`] if triggered.
    pub fn push(&mut self, text: &str) -> Option<LoopDetection> {
        if text.is_empty() {
            return None;
        }
        for ch in text.chars() {
            if self.buffer.len() >= self.max_history {
                self.buffer.pop_front();
            }
            self.buffer.push_back(ch);
        }
        self.check_trailing_repeat()
    }

    fn check_trailing_repeat(&self) -> Option<LoopDetection> {
        const FORMATTING_RUN_THRESHOLD: usize = 256;
        let len = self.buffer.len();
        if len < self.threshold {
            return None;
        }

        // 1. Check short degenerate spam (period 1..12 repeated many times).
        let short_threshold = (self.threshold.saturating_mul(8)).max(32);
        let max_short_period = 11.min(self.window_chars);
        for period in 1..=max_short_period {
            let needed = period.saturating_mul(short_threshold);
            if len < needed {
                break;
            }
            if self.has_trailing_period(period, short_threshold)
                && !self.is_pure_formatting_tail(needed)
            {
                return Some(self.build_detection(period, short_threshold));
            }
        }

        // 2. Check full phrase/block repetition (period 12..=window_chars repeated `threshold` times).
        let max_period = self.window_chars.min(len / self.threshold);
        for period in 12..=max_period {
            let needed = period.saturating_mul(self.threshold);
            if self.has_trailing_period(period, self.threshold)
                && !self.is_pure_formatting_tail(needed)
            {
                return Some(self.build_detection(period, self.threshold));
            }
        }

        // 3. Still abort genuine runaway formatting spam (e.g. 256+ consecutive '-' or ' ').
        if len >= FORMATTING_RUN_THRESHOLD && self.is_pure_formatting_tail(FORMATTING_RUN_THRESHOLD)
        {
            for period in 1..=max_short_period {
                let repeats = (FORMATTING_RUN_THRESHOLD / period).max(self.threshold);
                let needed = period.saturating_mul(repeats);
                if needed <= len && self.has_trailing_period(period, repeats) {
                    return Some(self.build_detection(period, repeats));
                }
            }
        }

        None
    }

    fn is_pure_formatting_tail(&self, total: usize) -> bool {
        let len = self.buffer.len();
        if total == 0 || len < total {
            return false;
        }
        self.buffer
            .iter()
            .skip(len - total)
            .all(|&ch| is_formatting_char(ch))
    }

    fn has_trailing_period(&self, period: usize, repeats: usize) -> bool {
        let total = period * repeats;
        let start = self.buffer.len() - total;
        let tail_start = self.buffer.len() - period;

        for rep in 0..(repeats - 1) {
            let block_start = start + rep * period;
            for offset in 0..period {
                if self.buffer[block_start + offset] != self.buffer[tail_start + offset] {
                    return false;
                }
            }
        }
        true
    }

    fn build_detection(&self, period: usize, repeats: usize) -> LoopDetection {
        let start = self.buffer.len() - period;
        let sample_snippet: String = self.buffer.iter().skip(start).take(120).collect();
        LoopDetection {
            period_chars: period,
            repeat_count: repeats,
            sample_snippet,
        }
    }
}

fn is_formatting_char(ch: char) -> bool {
    matches!(
        ch,
        '-' | '='
            | '_'
            | '*'
            | ' '
            | '\t'
            | '#'
            | '~'
            | '.'
            | '·'
            | '+'
            | '|'
            | '─'
            | '═'
            | '━'
            | '│'
            | '┃'
            | '┌'
            | '┐'
            | '└'
            | '┘'
            | '├'
            | '┤'
            | '┬'
            | '┴'
            | '┼'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_normal_english_and_chinese_text() {
        let mut detector = LoopDetector::new(256, 4);
        assert!(
            detector
                .push("Here is a normal summary of your expenses.\n- Groceries: $42.00\n")
                .is_none()
        );
        assert!(
            detector
                .push("下面是整理后的中文清单：第一项采购蔬菜，第二项检查账单，第三项核对日程。")
                .is_none()
        );
        assert!(detector.push("Done.    \n\n").is_none());
    }

    #[test]
    fn detects_repeating_english_block_across_chunks() {
        let mut detector = LoopDetector::new(256, 4);
        assert!(detector.push("Starting analysis...\n").is_none());
        let phrase = "I need to verify the file path again. ";
        assert!(detector.push(phrase).is_none());
        assert!(detector.push(phrase).is_none());
        assert!(detector.push(phrase).is_none());
        let hit = detector
            .push(phrase)
            .expect("4th identical block should trigger loop");
        assert_eq!(hit.period_chars, phrase.chars().count());
        assert_eq!(hit.repeat_count, 4);
        assert!(hit.sample_snippet.contains("verify the file path"));
    }

    #[test]
    fn detects_repeating_chinese_phrase() {
        let mut detector = LoopDetector::new(256, 4);
        let phrase = "我需要重新检查一下当前目录中的文件列表。";
        for _ in 0..3 {
            assert!(detector.push(phrase).is_none());
        }
        let hit = detector
            .push(phrase)
            .expect("4th Chinese repeat should trigger");
        assert_eq!(hit.repeat_count, 4);
        assert!(hit.sample_snippet.contains("当前目录"));
    }

    #[test]
    fn detects_short_degenerate_spam() {
        let mut detector = LoopDetector::new(256, 4);
        assert!(detector.push("Normal prefix ").is_none());
        let spam = "ha ".repeat(32);
        let hit = detector
            .push(&spam)
            .expect("32 short repeats should trigger");
        assert!(hit.period_chars <= 3);
        assert_eq!(hit.repeat_count, 32);
    }

    #[test]
    fn allows_markdown_table_separators_and_padding() {
        let mut detector = LoopDetector::new(256, 4);
        let dashes = "-".repeat(90);
        let eqs = "=".repeat(64);
        let spaces = " ".repeat(50);
        let md = format!(
            "| Passive Immunity (maternal) | Active Immunity (vaccination) |\n\
             |{dashes}|{dashes}|\n\
             | Immediate protection{spaces}| Long-term memory |\n\
             {eqs}\n"
        );
        assert!(detector.push(&md).is_none());
    }

    #[test]
    fn still_detects_runaway_formatting_spam() {
        let mut detector = LoopDetector::new(256, 4);
        assert!(detector.push("Title\n").is_none());
        let spam = "-".repeat(260);
        let hit = detector
            .push(&spam)
            .expect("260 consecutive dashes should still trigger");
        assert_eq!(hit.period_chars, 1);
        assert_eq!(hit.repeat_count, 256);
    }

    #[test]
    fn still_detects_non_formatting_single_char_spam() {
        let mut detector = LoopDetector::new(256, 4);
        assert!(detector.push("成体保留").is_none());
        let spam = "鳃".repeat(32);
        let hit = detector
            .push(&spam)
            .expect("32 consecutive non-formatting chars should trigger");
        assert_eq!(hit.period_chars, 1);
        assert_eq!(hit.repeat_count, 32);
    }
}
