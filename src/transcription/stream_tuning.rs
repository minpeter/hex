//! The stream geometry Hex asks a Parakeet streaming model for: the env
//! overrides, else Labs › Faster live text, else the model's own default.
//!
//! A live stream's first words wait for its chunk plus lookahead. Both Parakeet
//! carry their training menus in GGUF metadata:
//! - buffered (`chunked_limited_with_rc`): `att_chunk_{chunk,right}_choices`,
//!   selected via [`StreamExtension::ParakeetBuffered`];
//! - cache-aware (`chunked_limited`): `att_context_size_choices`
//!   flat `[left, right]` pairs, selected via [`StreamExtension::ParakeetStream`]
//!   by `att_context_right` in encoder frames (`chunk_ms = (right + 1) * frame_ms`).

use std::path::Path;

use transcribe_cpp::{
    ParakeetBufferedStreamOptions, ParakeetStreamOptions, StreamExtension, StreamOptions,
};

use crate::transcription::gguf_header;

/// Faster live text targets 560 ms on buffered models.
const FASTER_TARGET_FRAMES: i32 = 7;
/// The shortest chunk the lab accepts on buffered models. A one-frame chunk
/// re-encodes its whole 5.6 s left context every 80 ms, which costs several
/// times more for the same words, so a menu without a chunk of 2 to 7 frames
/// keeps the default.
const FASTER_MIN_FRAMES: i32 = 2;
/// Preferred cache-aware `att_context_right` for Faster live text.
const FASTER_CACHE_AWARE_PREFERRED_MAX_RIGHT: i32 = 3;
const FASTER_CACHE_AWARE_FALLBACK_MAX_RIGHT: i32 = 6;
const FASTER_CACHE_AWARE_MIN_RIGHT: i32 = 2;
/// The encoder frame every shipped Parakeet streaming model uses. A file
/// whose header Hex cannot read still asks for the lab's tuple in these
/// frames; the native stream begin validates it against the model's real
/// menu, and the default geometry takes care of a model that has none.
const SHIPPED_FRAME_MS: i32 = 80;

/// What a model's GGUF says about its Parakeet streaming geometry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum StreamMenus {
    /// A buffered model's own chunk and right menus, in encoder frames.
    Buffered {
        /// Milliseconds per encoder frame, divided as the native resolver
        /// does (`subsampling_factor * hop_length * 1000 / sample_rate`).
        frame_ms: i32,
        chunk_frames: Vec<i32>,
        right_frames: Vec<i32>,
    },
    /// A cache-aware model's `att_context_size_choices` menu, reduced to its
    /// Cache-aware `att_context_right` choices in first-seen order.
    /// `(right + 1) * frame_ms` and its lookahead is `right * frame_ms`.
    CacheAware {
        frame_ms: i32,
        right_frames: Vec<i32>,
    },
    /// The header was read and carries no Parakeet streaming menus.
    NotBuffered,
}

impl StreamMenus {
    /// Reads the menus from the GGUF at `path`; `None` when its header cannot
    /// be read, which leaves the lab's request to the native probe.
    pub(crate) fn read(path: &Path) -> Option<Self> {
        gguf_header::read(path)
            .ok()
            .map(|header| Self::from_header(&header))
    }

    /// The menus `header` carries, as [`Self::read`] reads them.
    fn from_header(header: &gguf_header::GgufHeader) -> Self {
        Self::buffered(header)
            .or_else(|| Self::cache_aware(header))
            .unwrap_or(Self::NotBuffered)
    }

    /// Milliseconds per encoder frame, matching transcribe.cpp's integer math.
    fn frame_ms(header: &gguf_header::GgufHeader) -> Option<i32> {
        let scalar = |key: &str| header.u32s.get(key).copied().map(i64::from);
        let subsampling = scalar("stt.parakeet.encoder.subsampling_factor")?;
        let hop = scalar("stt.frontend.hop_length")?;
        let sample_rate = scalar("stt.frontend.sample_rate")?.max(1);
        let frame_ms = subsampling.checked_mul(hop)?.checked_mul(1_000)? / sample_rate;
        i32::try_from(frame_ms).ok().filter(|ms| *ms > 0)
    }

    /// The buffered menus, when the header has all of them.
    fn buffered(header: &gguf_header::GgufHeader) -> Option<Self> {
        let frame_ms = Self::frame_ms(header)?;
        let menu = |key: &str| {
            header
                .int32_arrays
                .get(key)
                .cloned()
                .filter(|frames| !frames.is_empty())
        };
        Some(Self::Buffered {
            frame_ms,
            chunk_frames: menu("stt.parakeet.encoder.att_chunk_chunk_choices")?,
            right_frames: menu("stt.parakeet.encoder.att_chunk_right_choices")?,
        })
    }

    /// The cache-aware menu (`att_context_size_choices`), when the header has
    /// valid `[left, right]` pairs and is not a non-cache-aware attention style.
    fn cache_aware(header: &gguf_header::GgufHeader) -> Option<Self> {
        if let Some(style) = header.string("stt.parakeet.encoder.att_context_style")
            && style != "chunked_limited"
        {
            return None;
        }
        let frame_ms = Self::frame_ms(header)?;
        let raw = header
            .int32_arrays
            .get("stt.parakeet.encoder.att_context_size_choices")?;
        let right_frames = parse_cache_aware_choices(raw)?;
        Some(Self::CacheAware {
            frame_ms,
            right_frames,
        })
    }

    /// Labs › Faster live text's `(chunk, right)` in milliseconds: `None`
    /// for a model with no buffered menu, or one whose menu has no chunk
    /// between [`FASTER_MIN_FRAMES`] and [`FASTER_TARGET_FRAMES`].
    fn faster(&self) -> Option<(i32, i32)> {
        let Self::Buffered {
            frame_ms,
            chunk_frames,
            right_frames,
        } = self
        else {
            return None;
        };
        let (chunk, right) = faster_frames(chunk_frames, right_frames)?;
        Some((chunk * frame_ms, right * frame_ms))
    }

    /// The effective `(att_context_right, chunk_ms)` a cache-aware model runs
    /// with under `options`, for diagnostics and runtime logging.
    pub(crate) fn cache_aware_geometry(&self, options: &StreamOptions) -> Option<(i32, i32)> {
        let Self::CacheAware {
            frame_ms,
            right_frames,
        } = self
        else {
            return None;
        };
        let default_right = *right_frames.first()?;
        let right = match &options.family {
            Some(StreamExtension::ParakeetStream(ext)) => ext
                .att_context_right
                .filter(|&r| r >= 0)
                .unwrap_or(default_right),
            None => default_right,
            _ => return None,
        };
        let chunk_ms = right.checked_add(1)?.checked_mul(*frame_ms)?;
        Some((right, chunk_ms))
    }
}

fn parse_cache_aware_choices(raw: &[i32]) -> Option<Vec<i32>> {
    if raw.is_empty() || !raw.len().is_multiple_of(2) {
        return None;
    }
    let mut rights = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        let (left, right) = (pair[0], pair[1]);
        if left < 0 || right < 0 {
            continue;
        }
        if !rights.contains(&right) {
            rights.push(right);
        }
    }
    (!rights.is_empty()).then_some(rights)
}

/// The selection rule for buffered models: the largest chunk menu entry from
/// [`FASTER_MIN_FRAMES`] to [`FASTER_TARGET_FRAMES`] frames, and the largest
/// right entry from 0 to [`FASTER_TARGET_FRAMES`]. Both must be in the model's
/// own menu, because the native stream begin rejects a tuple outside it.
fn faster_frames(chunk_choices: &[i32], right_choices: &[i32]) -> Option<(i32, i32)> {
    let chunk = chunk_choices
        .iter()
        .copied()
        .filter(|frames| (FASTER_MIN_FRAMES..=FASTER_TARGET_FRAMES).contains(frames))
        .max()?;
    let right = right_choices
        .iter()
        .copied()
        .filter(|frames| (0..=FASTER_TARGET_FRAMES).contains(frames))
        .max()?;
    Some((chunk, right))
}

/// The selection rule for cache-aware models: prefer the largest
/// `att_context_right` in
/// [`FASTER_CACHE_AWARE_MIN_RIGHT`]..=[`FASTER_CACHE_AWARE_PREFERRED_MAX_RIGHT`]
/// (e.g. `right = 3` -> 320 ms on KoASR Stream 0.6B), falling back to the
/// largest entry up to [`FASTER_CACHE_AWARE_FALLBACK_MAX_RIGHT`] (e.g.
/// `right = 6` -> 560 ms on English Nemotron `[13, 6, 1, 0]`).
fn faster_cache_aware_right(right_choices: &[i32]) -> Option<i32> {
    right_choices
        .iter()
        .copied()
        .filter(|right| {
            (FASTER_CACHE_AWARE_MIN_RIGHT..=FASTER_CACHE_AWARE_PREFERRED_MAX_RIGHT).contains(right)
        })
        .max()
        .or_else(|| {
            right_choices
                .iter()
                .copied()
                .filter(|right| {
                    (FASTER_CACHE_AWARE_MIN_RIGHT..=FASTER_CACHE_AWARE_FALLBACK_MAX_RIGHT)
                        .contains(right)
                })
                .max()
        })
}

/// Resolves explicit env overrides or `faster_live_text` against a cache-aware
/// model's `att_context_right` menu. Returns `None` for the model default (or
/// when an env override is invalid / outside the menu).
fn resolve_cache_aware_right(
    tuning: StreamTuning,
    frame_ms: i32,
    right_frames: &[i32],
) -> Option<i32> {
    if let Some(right) = tuning.right_context {
        if right >= 0 && right_frames.contains(&right) {
            return Some(right);
        }
        tracing::warn!(
            requested = right,
            ?right_frames,
            "HEX_STREAM_RIGHT_CONTEXT is outside this model's att_context_size_choices; using default"
        );
        return None;
    }
    if let Some(chunk_ms) = tuning.chunk_ms {
        let right = (chunk_ms > 0 && chunk_ms % frame_ms == 0)
            .then(|| chunk_ms / frame_ms - 1)
            .filter(|r| *r >= 0 && right_frames.contains(r));
        if right.is_none() {
            tracing::warn!(
                chunk_ms,
                frame_ms,
                ?right_frames,
                "HEX_STREAM_CHUNK_MS does not match any cache-aware chunk choice; using default"
            );
        }
        return right;
    }
    if let Some(right_ms) = tuning.right_ms {
        let right = (right_ms >= 0 && right_ms % frame_ms == 0)
            .then(|| right_ms / frame_ms)
            .filter(|r| right_frames.contains(r));
        if right.is_none() {
            tracing::warn!(
                right_ms,
                frame_ms,
                ?right_frames,
                "HEX_STREAM_RIGHT_MS does not match any cache-aware right choice; using default"
            );
        }
        return right;
    }
    if tuning.faster {
        return faster_cache_aware_right(right_frames);
    }
    None
}

/// What one process asks a Parakeet stream for. Two readings that differ
/// describe different geometry, so a cached probe is refreshed when they do
/// not match; see [`StreamCache`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct StreamTuning {
    /// `HEX_STREAM_CHUNK_MS`, when it parses.
    chunk_ms: Option<i32>,
    /// `HEX_STREAM_RIGHT_MS`, when it parses.
    right_ms: Option<i32>,
    /// `HEX_STREAM_RIGHT_CONTEXT`, when it parses (cache-aware encoder frames).
    right_context: Option<i32>,
    /// Labs › Faster live text, read now.
    faster: bool,
}

impl StreamTuning {
    /// The tuning this process holds now: the env overrides as written, and
    /// the Labs toggle, read each time so a change applies without a restart.
    pub(crate) fn current() -> Self {
        let read = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<i32>().ok())
        };
        Self {
            chunk_ms: read("HEX_STREAM_CHUNK_MS"),
            right_ms: read("HEX_STREAM_RIGHT_MS"),
            right_context: read("HEX_STREAM_RIGHT_CONTEXT"),
            faster: crate::labs::faster_live_text(),
        }
    }

    /// The tuning a model uses: only a Parakeet model has geometry to tune, so
    /// every other architecture keeps the default (no extension) and is never
    /// re-probed.
    pub(crate) fn for_model(parakeet: bool, current: Self) -> Self {
        if parakeet { current } else { Self::default() }
    }

    /// Whether this tuning must read the model's menus: any active override or
    /// Labs toggle needs the GGUF header to distinguish buffered vs cache-aware
    /// Parakeet models and convert between milliseconds and encoder frames.
    pub(crate) fn needs_menus(self) -> bool {
        self.faster
            || self.chunk_ms.is_some()
            || self.right_ms.is_some()
            || self.right_context.is_some()
    }

    /// The family stream extension this tuning asks for, or `None` for the
    /// model's own default geometry. Env overrides take precedence over the
    /// Labs toggle.
    fn extension(self, menus: Option<&StreamMenus>) -> Option<StreamExtension> {
        match menus {
            Some(StreamMenus::CacheAware {
                frame_ms,
                right_frames,
            }) => resolve_cache_aware_right(self, *frame_ms, right_frames).map(|right| {
                StreamExtension::ParakeetStream(ParakeetStreamOptions {
                    att_context_right: Some(right),
                })
            }),
            Some(buffered @ StreamMenus::Buffered { .. }) => {
                let (chunk_ms, right_ms) = if self.chunk_ms.is_some() || self.right_ms.is_some() {
                    (self.chunk_ms, self.right_ms.or(self.chunk_ms))
                } else if self.faster {
                    let (chunk_ms, right_ms) = buffered.faster()?;
                    (Some(chunk_ms), Some(right_ms))
                } else {
                    return None;
                };
                Some(StreamExtension::ParakeetBuffered(
                    ParakeetBufferedStreamOptions {
                        left_ms: None,
                        chunk_ms,
                        right_ms,
                    },
                ))
            }
            Some(StreamMenus::NotBuffered) => {
                if let Some(right) = self.right_context {
                    return (right >= 0).then_some(StreamExtension::ParakeetStream(
                        ParakeetStreamOptions {
                            att_context_right: Some(right),
                        },
                    ));
                }
                if self.chunk_ms.is_some() || self.right_ms.is_some() {
                    return Some(StreamExtension::ParakeetBuffered(
                        ParakeetBufferedStreamOptions {
                            left_ms: None,
                            chunk_ms: self.chunk_ms,
                            right_ms: self.right_ms.or(self.chunk_ms),
                        },
                    ));
                }
                None
            }
            None => {
                if let Some(right) = self.right_context {
                    return (right >= 0).then_some(StreamExtension::ParakeetStream(
                        ParakeetStreamOptions {
                            att_context_right: Some(right),
                        },
                    ));
                }
                if self.chunk_ms.is_some() || self.right_ms.is_some() {
                    return Some(StreamExtension::ParakeetBuffered(
                        ParakeetBufferedStreamOptions {
                            left_ms: None,
                            chunk_ms: self.chunk_ms,
                            right_ms: self.right_ms.or(self.chunk_ms),
                        },
                    ));
                }
                if self.faster {
                    let ms = FASTER_TARGET_FRAMES * SHIPPED_FRAME_MS;
                    return Some(StreamExtension::ParakeetBuffered(
                        ParakeetBufferedStreamOptions {
                            left_ms: None,
                            chunk_ms: Some(ms),
                            right_ms: Some(ms),
                        },
                    ));
                }
                None
            }
        }
    }

    /// The stream options this tuning asks for.
    pub(crate) fn options(self, menus: Option<&StreamMenus>) -> StreamOptions {
        StreamOptions {
            family: self.extension(menus),
            ..Default::default()
        }
    }
}

/// What a model streams with, and the tuning its geometry belongs to.
///
/// Only a probe that ran past the device and capability gates may start a
/// stream, so `tuning` stays `None` until one has. A failed re-probe keeps
/// the working geometry, and remembers the tuning that failed so the next
/// capture does not pay for the same probe again.
#[derive(Debug, Default)]
pub(crate) struct StreamCache {
    stream: Option<StreamOptions>,
    tuning: Option<StreamTuning>,
    rejected: Option<StreamTuning>,
}

impl StreamCache {
    /// The geometry this model streams with, `None` when it cannot stream.
    pub(crate) fn stream(&self) -> Option<&StreamOptions> {
        self.stream.as_ref()
    }

    /// Whether `tuning` asks for a probe: one already ran, neither it nor the
    /// tuning that failed is this one.
    pub(crate) fn wants(&self, tuning: StreamTuning) -> bool {
        self.tuning.is_some() && self.tuning != Some(tuning) && self.rejected != Some(tuning)
    }

    /// Records a probe. A geometry replaces the cached one; a failure keeps
    /// the working geometry and the tuning it belongs to, and only remembers
    /// that `tuning` failed. Returns whether the geometry changed.
    pub(crate) fn record(&mut self, tuning: StreamTuning, probed: Option<StreamOptions>) -> bool {
        match probed {
            Some(stream) => {
                self.stream = Some(stream);
                self.tuning = Some(tuning);
                self.rejected = None;
                true
            }
            None => {
                self.rejected = Some(tuning);
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcription::gguf_header::tests::{GgufParts, gguf_with, read_header};

    /// Unified English's published menus, as its GGUF carries them.
    fn unified() -> StreamMenus {
        StreamMenus::Buffered {
            frame_ms: 80,
            chunk_frames: vec![1, 2, 7, 13],
            right_frames: vec![0, 1, 2, 3, 4, 7, 13],
        }
    }

    fn lab() -> StreamTuning {
        StreamTuning {
            faster: true,
            ..StreamTuning::default()
        }
    }

    fn env() -> StreamTuning {
        StreamTuning {
            chunk_ms: Some(160),
            ..StreamTuning::default()
        }
    }

    fn geometry(tuning: StreamTuning, menus: Option<&StreamMenus>) -> StreamOptions {
        tuning.options(menus)
    }

    #[test]
    fn faster_live_text_picks_the_balanced_tuple_from_unified_englishs_menu() {
        assert_eq!(
            faster_frames(&[1, 2, 7, 13], &[0, 1, 2, 3, 4, 7, 13]),
            Some((7, 7))
        );
        let menus = unified();
        let StreamMenus::Buffered { .. } = &menus else {
            panic!("Unified English has buffered menus");
        };
        assert_eq!(menus.faster(), Some((560, 560)));
    }

    #[test]
    fn a_menu_without_seven_frames_picks_the_largest_chunk_below_it() {
        // A fine-tune whose chunk menu stops at 2 and right menu at 4.
        assert_eq!(faster_frames(&[1, 2, 13], &[0, 1, 2, 4, 13]), Some((2, 4)));
        let menus = StreamMenus::Buffered {
            frame_ms: 80,
            chunk_frames: vec![1, 2, 13],
            right_frames: vec![0, 1, 2, 4, 13],
        };
        assert_eq!(menus.faster(), Some((160, 320)));
    }

    #[test]
    fn a_menu_of_only_one_frame_chunks_keeps_the_default() {
        assert_eq!(faster_frames(&[1, 13], &[0, 13]), None);
        let menus = StreamMenus::Buffered {
            frame_ms: 80,
            chunk_frames: vec![1, 13],
            right_frames: vec![0, 13],
        };
        assert_eq!(menus.faster(), None);
    }

    #[test]
    fn the_frame_size_and_menus_come_from_the_gguf_header() {
        let header = read_header(gguf_with(&GgufParts {
            u32s: &[
                ("stt.parakeet.encoder.subsampling_factor", 8),
                ("stt.frontend.hop_length", 160),
                ("stt.frontend.sample_rate", 16_000),
            ],
            int32_arrays: &[
                (
                    "stt.parakeet.encoder.att_chunk_chunk_choices",
                    &[1, 2, 7, 13],
                ),
                (
                    "stt.parakeet.encoder.att_chunk_right_choices",
                    &[0, 1, 2, 3, 4, 7, 13],
                ),
            ],
            ..GgufParts::default()
        }));
        assert_eq!(StreamMenus::from_header(&header), unified());
    }

    #[test]
    fn a_read_header_without_chunk_menus_is_a_cache_aware_model() {
        let header = read_header(gguf_with(&GgufParts {
            u32s: &[("stt.parakeet.encoder.subsampling_factor", 8)],
            ..GgufParts::default()
        }));
        assert_eq!(StreamMenus::from_header(&header), StreamMenus::NotBuffered);
        // No buffered extension, and no blind request either: the header was
        // read and has no menus to fit one to.
        assert!(
            geometry(lab(), Some(&StreamMenus::NotBuffered))
                .family
                .is_none()
        );
    }

    #[test]
    fn an_unreadable_header_still_asks_for_the_labs_tuple_in_shipped_frames() {
        let requested = geometry(lab(), None);
        assert_eq!(
            requested.family.and_then(|family| match family {
                StreamExtension::ParakeetBuffered(options) => {
                    Some((options.chunk_ms, options.right_ms))
                }
                _ => None,
            }),
            Some((Some(560), Some(560)))
        );
    }

    #[test]
    fn the_env_overrides_win_over_the_lab_and_keep_right_following_chunk() {
        let menus = unified();
        let wire = |tuning: StreamTuning| match tuning.extension(Some(&menus)) {
            Some(StreamExtension::ParakeetBuffered(options)) => {
                Some((options.chunk_ms, options.right_ms))
            }
            _ => None,
        };
        // A chunk alone still sets the right context, as it always has.
        assert_eq!(wire(env()), Some((Some(160), Some(160))));
        assert_eq!(
            wire(StreamTuning {
                chunk_ms: Some(560),
                right_ms: Some(320),
                right_context: None,
                faster: false,
            }),
            Some((Some(560), Some(320)))
        );
        // A right alone keeps the model's default chunk.
        assert_eq!(
            wire(StreamTuning {
                right_ms: Some(320),
                ..StreamTuning::default()
            }),
            Some((None, Some(320)))
        );
        assert_eq!(wire(lab()), Some((Some(560), Some(560))));
        assert_eq!(wire(StreamTuning::default()), None);
    }

    #[test]
    fn active_tuning_reads_the_menus_and_default_does_not() {
        assert!(lab().needs_menus());
        assert!(env().needs_menus());
        assert!(!StreamTuning::default().needs_menus());
        assert!(
            StreamTuning {
                right_context: Some(6),
                ..StreamTuning::default()
            }
            .needs_menus()
        );
        assert!(
            StreamTuning {
                faster: true,
                right_ms: Some(320),
                ..StreamTuning::default()
            }
            .needs_menus()
        );
    }

    /// KoASR Stream 0.6B / Nemotron 3.5 cache-aware menu as its GGUF carries it.
    fn nemotron_koasr() -> StreamMenus {
        StreamMenus::CacheAware {
            frame_ms: 80,
            right_frames: vec![13, 6, 3, 0],
        }
    }

    #[test]
    fn nemotron_att_context_size_choices_parses_pairs_and_edge_cases() {
        let header = read_header(gguf_with(&GgufParts {
            strings: &[("stt.parakeet.encoder.att_context_style", "chunked_limited")],
            u32s: &[
                ("stt.parakeet.encoder.subsampling_factor", 8),
                ("stt.frontend.hop_length", 160),
                ("stt.frontend.sample_rate", 16_000),
            ],
            int32_arrays: &[(
                "stt.parakeet.encoder.att_context_size_choices",
                &[56, 13, 56, 6, 56, 3, 56, 0],
            )],
            ..GgufParts::default()
        }));
        assert_eq!(StreamMenus::from_header(&header), nemotron_koasr());

        // Duplicates keep first-seen order; negative pairs are ignored.
        assert_eq!(
            parse_cache_aware_choices(&[56, 13, 56, 6, 70, 6, -1, -1, 56, 3, 56, 0]),
            Some(vec![13, 6, 3, 0])
        );
        // Empty or odd-length arrays are rejected.
        assert_eq!(parse_cache_aware_choices(&[]), None);
        assert_eq!(parse_cache_aware_choices(&[56, 13, 56]), None);
        assert_eq!(parse_cache_aware_choices(&[-1, -1]), None);

        // Non-chunked_limited style is not treated as cache-aware.
        let full = read_header(gguf_with(&GgufParts {
            strings: &[("stt.parakeet.encoder.att_context_style", "full")],
            u32s: &[
                ("stt.parakeet.encoder.subsampling_factor", 8),
                ("stt.frontend.hop_length", 160),
                ("stt.frontend.sample_rate", 16_000),
            ],
            int32_arrays: &[(
                "stt.parakeet.encoder.att_context_size_choices",
                &[56, 13, 56, 6],
            )],
            ..GgufParts::default()
        }));
        assert_eq!(StreamMenus::from_header(&full), StreamMenus::NotBuffered);
    }

    #[test]
    fn nemotron_faster_live_text_off_vs_on_selects_expected_right_context() {
        let menus = nemotron_koasr();

        // faster_live_text=false keeps model default (family = None -> right=13 / 1120ms).
        let default_opts = geometry(StreamTuning::default(), Some(&menus));
        assert_eq!(default_opts.family, None);
        assert_eq!(menus.cache_aware_geometry(&default_opts), Some((13, 1120)));

        // faster_live_text=true selects right=3 (320ms) on KoASR's [13, 6, 3, 0] menu.
        let faster_opts = geometry(lab(), Some(&menus));
        assert_eq!(
            faster_opts.family,
            Some(StreamExtension::ParakeetStream(ParakeetStreamOptions {
                att_context_right: Some(3),
            }))
        );
        assert_eq!(menus.cache_aware_geometry(&faster_opts), Some((3, 320)));

        // English Nemotron's [13, 6, 1, 0] menu has no 2..=3 entry, so it picks right=6 (560ms).
        let en_nemotron = StreamMenus::CacheAware {
            frame_ms: 80,
            right_frames: vec![13, 6, 1, 0],
        };
        let en_faster = geometry(lab(), Some(&en_nemotron));
        assert_eq!(
            en_faster.family,
            Some(StreamExtension::ParakeetStream(ParakeetStreamOptions {
                att_context_right: Some(6),
            }))
        );
        assert_eq!(en_nemotron.cache_aware_geometry(&en_faster), Some((6, 560)));

        // Menu with only default and zero-lookahead keeps default under faster_live_text.
        let sparse = StreamMenus::CacheAware {
            frame_ms: 80,
            right_frames: vec![13, 0],
        };
        assert_eq!(geometry(lab(), Some(&sparse)).family, None);
    }

    #[test]
    fn nemotron_env_overrides_pin_chunk_ms_or_right_context_with_safe_fallback() {
        let menus = nemotron_koasr();
        let right_of = |tuning: StreamTuning| match geometry(tuning, Some(&menus)).family {
            Some(StreamExtension::ParakeetStream(ext)) => ext.att_context_right,
            other => {
                assert!(other.is_none(), "unexpected buffered extension: {other:?}");
                None
            }
        };

        // Explicit HEX_STREAM_CHUNK_MS (320 / 560 / 1120 / 80 ms) maps via (right + 1) * 80.
        for (chunk_ms, expected_right) in [(1120, 13), (560, 6), (320, 3), (80, 0)] {
            let tuning = StreamTuning {
                chunk_ms: Some(chunk_ms),
                faster: false,
                ..StreamTuning::default()
            };
            assert_eq!(
                right_of(tuning),
                Some(expected_right),
                "chunk_ms={chunk_ms}"
            );
        }

        // Explicit HEX_STREAM_RIGHT_CONTEXT overrides both HEX_STREAM_CHUNK_MS and faster_live_text.
        for right in [13, 6, 3, 0] {
            let tuning = StreamTuning {
                chunk_ms: Some(1120),
                right_context: Some(right),
                faster: true,
                ..StreamTuning::default()
            };
            assert_eq!(right_of(tuning), Some(right));
        }

        // Explicit HEX_STREAM_RIGHT_MS maps via right * 80.
        assert_eq!(
            right_of(StreamTuning {
                right_ms: Some(480),
                ..StreamTuning::default()
            }),
            Some(6)
        );
        assert_eq!(
            right_of(StreamTuning {
                right_ms: Some(240),
                ..StreamTuning::default()
            }),
            Some(3)
        );

        // Invalid / off-menu overrides fall back to None (model default).
        for bad in [
            StreamTuning {
                chunk_ms: Some(400),
                faster: true,
                ..StreamTuning::default()
            },
            StreamTuning {
                chunk_ms: Some(500),
                ..StreamTuning::default()
            },
            StreamTuning {
                chunk_ms: Some(0),
                ..StreamTuning::default()
            },
            StreamTuning {
                right_context: Some(99),
                faster: true,
                ..StreamTuning::default()
            },
            StreamTuning {
                right_context: Some(-2),
                ..StreamTuning::default()
            },
            StreamTuning {
                right_ms: Some(100),
                ..StreamTuning::default()
            },
        ] {
            assert_eq!(right_of(bad), None, "bad tuning should fall back: {bad:?}");
        }
    }

    #[test]
    fn a_non_parakeet_model_keeps_the_default_tuning() {
        assert_eq!(
            StreamTuning::for_model(false, lab()),
            StreamTuning::default()
        );
        assert_eq!(
            StreamTuning::for_model(false, env()),
            StreamTuning::default()
        );
        assert_eq!(StreamTuning::for_model(true, lab()), lab());
    }

    #[test]
    fn nothing_probes_before_the_gated_probe() {
        let cache = StreamCache::default();
        assert_eq!(cache.stream(), None);
        assert!(!cache.wants(lab()));
        assert!(!cache.wants(StreamTuning::default()));
    }

    #[test]
    fn the_same_tuning_does_not_probe_again() {
        let mut cache = StreamCache::default();
        assert!(cache.record(StreamTuning::default(), Some(StreamOptions::default())));
        assert!(!cache.wants(StreamTuning::default()));
        assert!(cache.wants(lab()));
    }

    #[test]
    fn a_failed_probe_keeps_the_working_geometry_and_is_not_retried() {
        let mut cache = StreamCache::default();
        let working = StreamOptions::default();
        assert!(cache.record(StreamTuning::default(), Some(working.clone())));
        // The lab's geometry cannot stream here: nothing changes.
        assert!(!cache.record(lab(), None));
        assert_eq!(cache.stream(), Some(&working));
        assert!(!cache.wants(lab()), "the same failed tuning is not retried");
        assert!(
            !cache.wants(StreamTuning::default()),
            "the working one is kept"
        );
        // A different choice does ask again.
        assert!(cache.wants(env()));
    }

    #[test]
    fn a_later_probe_replaces_the_geometry() {
        let mut cache = StreamCache::default();
        cache.record(StreamTuning::default(), Some(StreamOptions::default()));
        let faster = StreamOptions {
            family: Some(StreamExtension::ParakeetBuffered(
                ParakeetBufferedStreamOptions {
                    left_ms: None,
                    chunk_ms: Some(560),
                    right_ms: Some(560),
                },
            )),
            ..Default::default()
        };
        assert!(cache.record(lab(), Some(faster.clone())));
        assert_eq!(cache.stream(), Some(&faster));
        assert!(!cache.wants(lab()));
    }
}
