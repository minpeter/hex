//! Word-level diff between a Cohere Transcribe 2 verbatim transcript and its
//! clean transcript, producing inline UTF-8 byte ranges for removed fillers,
//! hesitations, and false starts.

use std::ops::Range;

/// Maximum DP cell count for exact LCS alignment so an unusually long
/// transcript stays instantaneous on the UI thread.
const MAX_DP_CELLS: usize = 250_000;

/// Rendered inline diff ready for Rune's `El::spans` and `El::strikes`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VerbatimDiff {
    /// Unified display text combining kept clean words and struck-through
    /// removed verbatim words in spoken order.
    pub text: String,
    /// Non-overlapping UTF-8 byte ranges in `text` that were removed between
    /// the verbatim and clean transcripts.
    pub removed: Vec<Range<usize>>,
    /// Number of verbatim tokens marked as removed.
    pub removed_words: usize,
}

#[derive(Clone, Copy, Debug)]
struct Token<'a> {
    raw: &'a str,
    space_before: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Op<'a> {
    Keep(&'a str, bool),
    Remove(&'a str, bool),
    Insert(&'a str, bool),
}

/// Computes an inline diff from `verbatim` to `clean`, returning `None` when
/// the two transcripts are identical (ignoring surrounding whitespace) or
/// either side is empty.
pub fn build(verbatim: &str, clean: &str) -> Option<VerbatimDiff> {
    let verbatim = verbatim.trim();
    let clean = clean.trim();
    if verbatim.is_empty() || clean.is_empty() || verbatim == clean {
        return None;
    }

    let v_tokens = tokenize(verbatim);
    let c_tokens = tokenize(clean);
    if v_tokens.is_empty() || c_tokens.is_empty() {
        return None;
    }

    let v_keys: Vec<String> = v_tokens.iter().map(|t| normalize_key(t.raw)).collect();
    let c_keys: Vec<String> = c_tokens.iter().map(|t| normalize_key(t.raw)).collect();

    // Trim matching prefix and suffix so long transcripts shrink before DP.
    let mut prefix = 0;
    while prefix < v_keys.len() && prefix < c_keys.len() && v_keys[prefix] == c_keys[prefix] {
        prefix += 1;
    }
    let mut v_end = v_keys.len();
    let mut c_end = c_keys.len();
    while v_end > prefix && c_end > prefix && v_keys[v_end - 1] == c_keys[c_end - 1] {
        v_end -= 1;
        c_end -= 1;
    }

    let mut ops = Vec::with_capacity(v_tokens.len().max(c_tokens.len()));
    for tok in &c_tokens[..prefix] {
        ops.push(Op::Keep(tok.raw, tok.space_before));
    }

    let v_mid = &v_tokens[prefix..v_end];
    let c_mid = &c_tokens[prefix..c_end];
    let v_mid_keys = &v_keys[prefix..v_end];
    let c_mid_keys = &c_keys[prefix..c_end];

    if v_mid.len().saturating_mul(c_mid.len()) <= MAX_DP_CELLS {
        align_lcs(v_mid, c_mid, v_mid_keys, c_mid_keys, &mut ops);
    } else {
        for tok in v_mid {
            ops.push(Op::Remove(tok.raw, tok.space_before));
        }
        for tok in c_mid {
            ops.push(Op::Insert(tok.raw, tok.space_before));
        }
    }

    for tok in &c_tokens[c_end..] {
        ops.push(Op::Keep(tok.raw, tok.space_before));
    }

    let diff = assemble(&ops);
    (!diff.removed.is_empty()).then_some(diff)
}

fn align_lcs<'a>(
    v_tokens: &[Token<'a>],
    c_tokens: &[Token<'a>],
    v_keys: &[String],
    c_keys: &[String],
    out: &mut Vec<Op<'a>>,
) {
    let n = v_tokens.len();
    let m = c_tokens.len();
    let cols = m + 1;
    let mut dp = vec![0_u32; (n + 1) * cols];

    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * cols + j] = if !v_keys[i].is_empty() && v_keys[i] == c_keys[j] {
                dp[(i + 1) * cols + (j + 1)] + 1
            } else {
                dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
            };
        }
    }

    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if !v_keys[i].is_empty() && v_keys[i] == c_keys[j] {
            // Prefer keeping the clean token's final casing and punctuation.
            out.push(Op::Keep(c_tokens[j].raw, c_tokens[j].space_before));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
            out.push(Op::Remove(v_tokens[i].raw, v_tokens[i].space_before));
            i += 1;
        } else {
            out.push(Op::Insert(c_tokens[j].raw, c_tokens[j].space_before));
            j += 1;
        }
    }
    while i < n {
        out.push(Op::Remove(v_tokens[i].raw, v_tokens[i].space_before));
        i += 1;
    }
    while j < m {
        out.push(Op::Insert(c_tokens[j].raw, c_tokens[j].space_before));
        j += 1;
    }
}

fn assemble(ops: &[Op<'_>]) -> VerbatimDiff {
    let mut text = String::new();
    let mut removed: Vec<Range<usize>> = Vec::new();
    let mut removed_words = 0_usize;
    let mut open_removed_start: Option<usize> = None;
    let mut open_removed_end: usize = 0;

    for &op in ops {
        match op {
            Op::Remove(tok, space_before) => {
                let needs_space = !text.is_empty()
                    && (space_before || (!is_cjk_token(tok) && !ends_with_cjk(&text)));
                if needs_space {
                    text.push(' ');
                }
                let start = text.len();
                text.push_str(tok);
                let end = text.len();
                if open_removed_start.is_none() {
                    open_removed_start = Some(start);
                }
                open_removed_end = end;
                removed_words += 1;
            }
            Op::Keep(tok, space_before) | Op::Insert(tok, space_before) => {
                if let Some(start) = open_removed_start.take() {
                    removed.push(start..open_removed_end);
                }
                let needs_space = !text.is_empty()
                    && (space_before || (!is_cjk_token(tok) && !ends_with_cjk(&text)));
                if needs_space {
                    text.push(' ');
                }
                text.push_str(tok);
            }
        }
    }
    if let Some(start) = open_removed_start.take() {
        removed.push(start..open_removed_end);
    }

    VerbatimDiff {
        text,
        removed,
        removed_words,
    }
}

/// Tokenizes whitespace-separated words (Latin, Hangul, Cyrillic, etc.) and
/// splits contiguous Han/Kana sequences per character so CJK transcripts diff
/// cleanly without striking out entire clauses.
fn tokenize(input: &str) -> Vec<Token<'_>> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut idx = 0;
    let mut pending_space = false;

    while idx < bytes.len() {
        let ch = input[idx..].chars().next().unwrap();
        if ch.is_whitespace() {
            pending_space = true;
            idx += ch.len_utf8();
            continue;
        }
        if is_cjk_script_char(ch) {
            let start = idx;
            idx += ch.len_utf8();
            // Attach immediately following CJK punctuation to this character
            // so a removed Japanese/Chinese filler takes its comma with it.
            while idx < bytes.len() {
                let next = input[idx..].chars().next().unwrap();
                if is_cjk_punct(next) {
                    idx += next.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(Token {
                raw: &input[start..idx],
                space_before: pending_space,
            });
            pending_space = false;
        } else {
            let start = idx;
            while idx < bytes.len() {
                let next = input[idx..].chars().next().unwrap();
                if next.is_whitespace() || is_cjk_script_char(next) {
                    break;
                }
                idx += next.len_utf8();
            }
            tokens.push(Token {
                raw: &input[start..idx],
                space_before: pending_space,
            });
            pending_space = false;
        }
    }
    tokens
}

fn is_cjk_script_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF // Hiragana & Katakana
            | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
    )
}

fn is_cjk_punct(c: char) -> bool {
    matches!(
        c,
        '、' | '。' | '，' | '．' | '！' | '？' | '；' | '：' | 'ー' | '「' | '」' | '『' | '』'
    )
}

fn is_cjk_token(tok: &str) -> bool {
    tok.chars()
        .next()
        .is_some_and(|c| is_cjk_script_char(c) || is_cjk_punct(c))
}

fn ends_with_cjk(text: &str) -> bool {
    text.chars()
        .last()
        .is_some_and(|c| is_cjk_script_char(c) || is_cjk_punct(c))
}

fn normalize_key(token: &str) -> String {
    let trimmed = token.trim_matches(|c: char| {
        c.is_ascii_punctuation()
            || is_cjk_punct(c)
            || matches!(c, '…' | '“' | '”' | '‘' | '’' | '—' | '–')
    });
    if trimmed.is_empty() {
        token.to_lowercase()
    } else {
        trimmed.to_lowercase()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn removed_slices(diff: &VerbatimDiff) -> Vec<&str> {
        diff.removed
            .iter()
            .map(|r| &diff.text[r.start..r.end])
            .collect()
    }

    #[test]
    fn marks_english_fillers_and_false_starts_inline() {
        let diff = build(
            "So um, I think, uh, we should ship the the new release tomorrow.",
            "I think we should ship the new release tomorrow.",
        )
        .expect("diff should be present");

        assert_eq!(
            diff.text,
            "So um, I think uh, we should ship the the new release tomorrow."
        );
        assert_eq!(removed_slices(&diff), vec!["So um,", "uh,", "the"]);
        assert_eq!(diff.removed_words, 4);
    }

    #[test]
    fn marks_korean_fillers_and_preserves_code_switching() {
        let diff = build(
            "음, 저기, 오늘 그 API 배포는, 어, 내일 아침에 진행하면 될 것 같아요.",
            "오늘 API 배포는 내일 아침에 진행하면 될 것 같아요.",
        )
        .expect("diff should be present");

        assert_eq!(removed_slices(&diff), vec!["음, 저기,", "그", "어,"]);
        assert_eq!(diff.removed_words, 4);
        assert!(diff.text.contains("API 배포는"));
    }

    #[test]
    fn marks_japanese_fillers_without_striking_the_whole_clause() {
        let diff = build("えーと、明日の会議は十時です。", "明日の会議は十時です。")
            .expect("diff should be present");

        assert_eq!(removed_slices(&diff), vec!["えーと、"]);
        assert!(diff.text.ends_with("明日の会議は十時です。"));
    }

    #[test]
    fn returns_none_when_clean_matches_verbatim_or_only_adds_text() {
        assert!(build("Ship it tomorrow.", "Ship it tomorrow.").is_none());
        assert!(build("  Ship it.  ", "Ship it.").is_none());
        assert!(build("", "Ship it.").is_none());
        assert!(build("Ship it", "Ship it tomorrow").is_none());
    }
}
