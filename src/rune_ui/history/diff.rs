//! Labs › Clean transcript for Cohere 2: inline strikethrough diff between
//! the model's verbatim transcript and its clean transcript in History.

use rune::{El, Span, Tx, col, row, text};

use crate::desktop::i18n::tr;
use crate::history::{HistoryEntry, diff};
use crate::rune_ui::Ui;
use crate::rune_ui::controls::Paint;
use crate::rune_ui::lists::{section_label, small_button};

/// Renders the inline verbatim-vs-clean strikethrough diff section when the
/// lab is on and `entry` carries a verbatim transcript that removed at least
/// one filler or false start.
pub(super) fn section(ui: &Ui, p: Paint, entry: &HistoryEntry) -> Option<El> {
    if !ui.settings.labs.cohere_clean_transcript {
        return None;
    }
    let verbatim = entry.verbatim_text.as_deref()?;
    let rendered = diff::build(verbatim, &entry.raw_text)?;
    let id = entry.id;
    let copied = ui.history.verbatim_copied == Some(id);

    let spans: Vec<Span> = rendered
        .removed
        .iter()
        .map(|range| Span::new(range.start, range.end).color(p.faint()))
        .collect();
    let strikes: Vec<(usize, usize, Option<rune::Color>)> = rendered
        .removed
        .iter()
        .map(|range| (range.start, range.end, Some(p.danger())))
        .collect();

    Some(
        col()
            .key("verbatim-diff")
            .gap(8.0)
            .child(
                row()
                    .key("verbatim-diff-head")
                    .gap(8.0)
                    .center_y()
                    .child(section_label(p, "label", tr("Verbatim diff")).grow(1.0))
                    .child(small_button(
                        p,
                        "history-copy-verbatim",
                        if copied {
                            tr("Copied")
                        } else {
                            tr("Copy verbatim")
                        },
                        move |ui: &mut Ui, tx: &mut Tx| {
                            if let Some(verbatim) = ui
                                .history
                                .entry(id)
                                .and_then(|entry| entry.verbatim_text.clone())
                            {
                                tx.copy(verbatim);
                                ui.history.verbatim_copied = Some(id);
                                ui.history.copied = None;
                                ui.history.audio = None;
                            }
                        },
                    )),
            )
            .child(
                text(rendered.text)
                    .key("value")
                    .font(p.k.ty.body)
                    .color(p.text())
                    .spans(spans)
                    .strikes(strikes)
                    .wrap(),
            ),
    )
}
