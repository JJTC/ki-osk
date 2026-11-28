//! Where the keys are: the rect of every key of a view at a size, which
//! key a point is on, and the slots of the strip and of a long-press popup.
//!
//! One geometry for everything that asks: the renderer draws the keys at
//! these rects, the engine hit-tests taps against them, the corrector
//! measures where a tap landed from them, and a platform that draws its own
//! keys can draw them here.

// Geometry throughout: `x`/`y`/`w`/`h` for rects, `n` for counts, and
// row/column arithmetic moving between usize and f32. The values are
// bounded by panel dimensions and key counts, and the conventional short
// names read better here than spelled-out ones.
#![allow(
    clippy::many_single_char_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use osk_core::layout::{LayoutDef, ViewId};

/// Suggestion bar height above the keyboard, in physical pixels: the strip
/// is the surface's top this much, and the keys are below it.
pub const SUGGEST_HEIGHT: u32 = 44;

/// Top-strip slot count for the emoji picker (recents, or the search box
/// plus its ranked results), and the most entries a strip popup shows.
/// The renderer draws at most this many; when the two disagreed, the
/// renderer capped at ten while the hit-test divided by the full list and
/// every tap past the tenth item selected the wrong entry.
pub const EMOJI_STRIP_SLOTS: usize = 10;

/// A rectangle, as tiny-skia's `Rect` holds one: its four edges, finite,
/// left of right and above bottom, its width and height their differences.
/// The same arithmetic as the renderer's, so a tap on an edge lands on the
/// key it is drawn on, to the last bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

impl Rect {
    /// A rect from its edges; `None` unless all are finite, left is not
    /// right of right nor top below bottom, and the width and height fit an
    /// `f32`.
    #[must_use]
    pub fn from_ltrb(left: f32, top: f32, right: f32, bottom: f32) -> Option<Self> {
        if !(left.is_finite() && top.is_finite() && right.is_finite() && bottom.is_finite()) {
            return None;
        }
        if left <= right && top <= bottom {
            fits(right, left)?;
            fits(bottom, top)?;
            Some(Self {
                left,
                top,
                right,
                bottom,
            })
        } else {
            None
        }
    }

    /// A rect from its corner and size ([`Rect::from_ltrb`]).
    #[must_use]
    pub fn from_xywh(x: f32, y: f32, w: f32, h: f32) -> Option<Self> {
        Self::from_ltrb(x, y, w + x, h + y)
    }

    /// The left edge.
    #[must_use]
    pub fn left(&self) -> f32 {
        self.left
    }

    /// The top edge.
    #[must_use]
    pub fn top(&self) -> f32 {
        self.top
    }

    /// The right edge.
    #[must_use]
    pub fn right(&self) -> f32 {
        self.right
    }

    /// The bottom edge.
    #[must_use]
    pub fn bottom(&self) -> f32 {
        self.bottom
    }

    /// The left edge.
    #[must_use]
    pub fn x(&self) -> f32 {
        self.left
    }

    /// The top edge.
    #[must_use]
    pub fn y(&self) -> f32 {
        self.top
    }

    /// The width: right less left.
    #[must_use]
    pub fn width(&self) -> f32 {
        self.right - self.left
    }

    /// The height: bottom less top.
    #[must_use]
    pub fn height(&self) -> f32 {
        self.bottom - self.top
    }
}

/// `a - b`, when it fits an `f32`.
fn fits(a: f32, b: f32) -> Option<f32> {
    let n = f64::from(a) - f64::from(b);
    (n > f64::from(f32::MIN) && n < f64::from(f32::MAX)).then_some(n as f32)
}

/// (row, col) into the current view.
#[derive(Debug, Copy, Clone)]
pub struct KeyHit {
    /// Row index (top-down).
    pub row: usize,
    /// Column index (left-right in reading order).
    pub col: usize,
}

/// Cached rectangles for each key in the current view. Rebuilt whenever the
/// layout, view, or surface dimensions change.
pub struct KeyboardLayoutCache {
    /// One entry per key: (row, col, rect).
    rects: Vec<(usize, usize, Rect)>,
    /// Current cached dimensions, for change detection.
    width: u32,
    height: u32,
}

impl KeyboardLayoutCache {
    /// Empty cache; needs `rebuild` before first use.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            rects: Vec::new(),
            width: 0,
            height: 0,
        }
    }

    /// Recompute rectangles for each key at the current dimensions.
    pub fn rebuild(&mut self, layout: &LayoutDef, view_id: ViewId, height: u32) {
        // Compositor tells us the width on configure; default to 1080 until
        // then. We still precompute at a standard width so the keyboard is
        // usable on the very first frame.
        self.rebuild_with_width(layout, view_id, 1080, height);
    }

    /// Variant with a known width (used by the real Wayland handler).
    #[allow(clippy::cast_precision_loss)] // surface dims are a few thousand px; exact in f32
    pub fn rebuild_with_width(
        &mut self,
        layout: &LayoutDef,
        view_id: ViewId,
        width: u32,
        height: u32,
    ) {
        self.width = width;
        self.height = height;
        // The geometry is osk-core's, so the corrector judges a tap
        // against exactly the rects painted and hit-tested here (RTL
        // mirroring and the `max_key_aspect` cap included).
        self.rects = osk_core::layout::geometry::key_rects(layout, view_id, width, height)
            .into_iter()
            .filter_map(|k| Rect::from_xywh(k.x, k.y, k.w, k.h).map(|r| (k.row, k.col, r)))
            .collect();
    }

    /// Hit-test a surface coordinate to a key index.
    #[must_use]
    pub fn hit_test(&self, x: f32, y: f32) -> Option<KeyHit> {
        for &(row, col, r) in &self.rects {
            if x >= r.x() && y >= r.y() && x < r.x() + r.width() && y < r.y() + r.height() {
                return Some(KeyHit { row, col });
            }
        }
        None
    }

    /// Iterate all cached rectangles.
    pub fn rects(&self) -> impl Iterator<Item = (usize, usize, Rect)> + '_ {
        self.rects.iter().copied()
    }

    /// The dimensions the rects were laid out for.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// Which slot of the top strip a tap at `x` landed in, or `None`.
///
/// The strip is the panel's one popup mechanism: the suggestion
/// bar, the emoji recents/search results, the long-press variant popup
/// and the layout picker all render into it. They differ only in how
/// many columns the width is divided into and how many of those columns
/// are actually occupied — so they share this function rather than each
/// re-deriving `x / (width / n)`.
///
/// That re-derivation is not hypothetical. The three call sites drifted
/// once already: the renderer capped the emoji strip at
/// `EMOJI_STRIP_SLOTS` while the hit-test divided by the full list
/// length, so every tap past the tenth item selected the wrong entry.
///
/// `columns` is the grid the strip is *drawn* on and `entries` is how
/// many of those slots hold something. They are deliberately separate:
/// the suggestion bar always draws three columns and shows fewer when
/// prediction returns fewer, so with one suggestion only the left third
/// is tappable — whereas a popup divides the full width among exactly
/// its entries. Passing `columns == entries` gives the popup behaviour.
///
/// Returns `None` for a tap past the last occupied slot, and for the
/// degenerate inputs (`width`/`columns`/`entries` of zero) rather than
/// dividing by zero or saturating. Negative `x` is rejected explicitly:
/// a float→int cast in Rust saturates, so `-5.0 as usize` is `0` and a
/// tap left of the panel would otherwise select the first slot.
#[must_use]
pub fn strip_slot_at(x: f32, width: u32, columns: usize, entries: usize) -> Option<usize> {
    if width == 0 || columns == 0 || entries == 0 || !x.is_finite() || x < 0.0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let col_w = width as f32 / columns as f32;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let slot = (x / col_w) as usize;
    (slot < entries).then_some(slot)
}

/// Where a long-press alternates popup goes, and how it is divided.
///
/// One geometry, two consumers: the painter fills these cells and the
/// hit-test resolves taps against them. `strip_slot_at`'s history is the
/// argument for that — when the renderer and the hit-test each derived
/// their own slot maths they drifted, and every tap past the tenth item
/// selected the wrong entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopupGeom {
    /// Panel-space left edge.
    pub x: f32,
    /// Panel-space top edge.
    pub y: f32,
    /// Cell width. Separate from the height on purpose: a cell has to hold
    /// a word like "Select all", not just one accented letter, and on a
    /// wide panel a SQUARE cell sized off the key width was 211 px tall
    /// against a 65 px key — a popup taller than three keyboard rows.
    pub cell_w: f32,
    /// Cell height.
    pub cell_h: f32,
    /// Cells across.
    pub cols: usize,
    /// Cells down.
    pub rows: usize,
}

impl PopupGeom {
    /// Overall width in pixels.
    #[must_use]
    pub fn width(&self) -> f32 {
        self.cell_w * self.cols as f32
    }
    /// Overall height in pixels.
    #[must_use]
    pub fn height(&self) -> f32 {
        self.cell_h * self.rows as f32
    }
    /// Rect of cell `i`, reading order, as `(x, y, w, h)`.
    #[must_use]
    pub fn cell_rect(&self, i: usize) -> (f32, f32, f32, f32) {
        let (c, r) = (i % self.cols, i / self.cols);
        (
            self.x + c as f32 * self.cell_w,
            self.y + r as f32 * self.cell_h,
            self.cell_w,
            self.cell_h,
        )
    }
}

/// Lay out `n` alternates above the anchor key: a grid of
/// key-sized cells, centred on the anchor and clamped inside the panel.
///
/// Placed *above* the key because that is where the finger is not — the
/// whole point of the popup is to show what the covered key could
/// produce. When there is no room above (the top row), it goes below.
#[must_use]
// Short names here are geometry conventions — x/y/w/h for a rect, n for a
// count — and spelling them out reads worse, not better.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
pub fn popup_geometry(
    anchor: (f32, f32, f32, f32),
    n: usize,
    panel_w: f32,
    panel_h: f32,
) -> Option<PopupGeom> {
    if n == 0 || panel_w <= 0.0 || panel_h <= 0.0 {
        return None;
    }
    let (ax, ay, aw, ah) = anchor;
    // Cells are a touch larger than the key they came from: the popup is
    // read and hit while a finger is already on screen. Height comes off
    // the key height with a 44 px touch floor; width off the key width, at
    // least as wide as it is tall so a single accented letter still reads
    // as a square-ish button.
    let cell_h = (ah * 1.1).max(44.0);
    let cell_w = aw.max(cell_h);
    // Never wider than the panel.
    let max_cols = ((panel_w / cell_w).floor() as usize).max(1);
    let cols = n.min(max_cols);
    let rows = n.div_ceil(cols);
    let w = cell_w * cols as f32;
    let h = cell_h * rows as f32;

    // Centre on the anchor, then clamp so the whole popup is on screen.
    let x = (ax + aw / 2.0 - w / 2.0).clamp(0.0, (panel_w - w).max(0.0));
    // Prefer above the key, with a hair of clearance; fall back below.
    let above = ay - h - 2.0;
    let y = if above >= 0.0 {
        above
    } else {
        (ay + ah + 2.0).min((panel_h - h).max(0.0))
    };
    Some(PopupGeom {
        x,
        y,
        cell_w,
        cell_h,
        cols,
        rows,
    })
}

/// Which alternate a tap at `(x, y)` selects, or `None` if the tap fell
/// outside the popup — which the caller treats as "dismiss".
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn popup_slot_at(g: &PopupGeom, x: f32, y: f32, n: usize) -> Option<usize> {
    if !x.is_finite() || !y.is_finite() || x < g.x || y < g.y {
        return None;
    }
    let (dx, dy) = (x - g.x, y - g.y);
    if dx >= g.width() || dy >= g.height() {
        return None;
    }
    let (c, r) = ((dx / g.cell_w) as usize, (dy / g.cell_h) as usize);
    let i = r * g.cols + c;
    (i < n).then_some(i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use osk_core::layout::LayoutCatalog;

    /// The layouts of the packs `make fetch-lang` installs.
    fn installed() -> LayoutCatalog {
        let dir = osk_core::data_paths::checkout_data_dir().join("layouts");
        LayoutCatalog::from_dirs(&[dir]).expect("layouts")
    }

    #[test]
    fn hit_test_picks_correct_cell() {
        let cat = installed();
        let us = cat.get("us").unwrap();
        let mut c = KeyboardLayoutCache::empty();
        c.rebuild_with_width(us, ViewId::Base, 1000, 400);
        // Top-left pixel must belong to the first key on row 0.
        let hit = c.hit_test(5.0, 5.0).expect("top-left must hit");
        assert_eq!((hit.row, hit.col), (0, 0));
    }

    #[test]
    fn rebuild_respects_column_count() {
        let cat = installed();
        let us = cat.get("us").unwrap();
        let mut c = KeyboardLayoutCache::empty();
        c.rebuild_with_width(us, ViewId::Base, 1000, 400);
        assert!(c.rects.len() > 30);
    }

    #[test]
    fn rtl_layout_mirrors_the_grid() {
        // Hebrew is direction=rtl: the first key of a row sits on the
        // RIGHT edge, and hit-testing stays consistent (same rects).
        let cat = installed();
        let he = cat.get("he").expect("he layout");
        let mut c = KeyboardLayoutCache::empty();
        c.rebuild_with_width(he, ViewId::Base, 1000, 400);
        let (_, _, r) = c
            .rects()
            .find(|&(ri, ci, _)| ri == 0 && ci == 0)
            .expect("row0 col0 rect");
        assert!(
            r.x() > 500.0,
            "RTL first key should be on the right half, got x={}",
            r.x()
        );
        let hit = c.hit_test(r.x() + 5.0, 5.0).expect("hit near right");
        assert_eq!((hit.row, hit.col), (0, 0));
    }

    // ---- strip_slot_at -------------------------------------------------

    #[test]
    fn strip_slot_divides_the_width_evenly() {
        // Popup shape: columns == entries, so the whole width is live.
        assert_eq!(strip_slot_at(0.0, 1200, 3, 3), Some(0));
        assert_eq!(strip_slot_at(399.0, 1200, 3, 3), Some(0));
        assert_eq!(strip_slot_at(400.0, 1200, 3, 3), Some(1));
        assert_eq!(strip_slot_at(799.0, 1200, 3, 3), Some(1));
        assert_eq!(strip_slot_at(800.0, 1200, 3, 3), Some(2));
        assert_eq!(strip_slot_at(1199.0, 1200, 3, 3), Some(2));
    }

    #[test]
    fn a_tap_past_the_right_edge_selects_nothing() {
        // `(x / col_w) as usize` yields `columns` here; without the bound
        // check that is an out-of-range index into the popup's entries.
        assert_eq!(strip_slot_at(1200.0, 1200, 3, 3), None);
        assert_eq!(strip_slot_at(99_999.0, 1200, 3, 3), None);
    }

    #[test]
    fn a_negative_tap_selects_nothing_rather_than_slot_zero() {
        // Rust saturates float→int casts, so `-5.0 as usize == 0`: without
        // the explicit guard a tap left of the panel commits slot 0.
        assert_eq!(strip_slot_at(-5.0, 1200, 3, 3), None);
        assert_eq!(strip_slot_at(f32::NEG_INFINITY, 1200, 3, 3), None);
        assert_eq!(strip_slot_at(f32::NAN, 1200, 3, 3), None);
    }

    #[test]
    fn columns_and_entries_are_independent() {
        // The suggestion bar's shape: always a 3-column grid, but only as
        // many live slots as prediction returned. The right two thirds of
        // the strip must stay dead rather than committing the one word.
        assert_eq!(strip_slot_at(100.0, 1200, 3, 1), Some(0));
        assert_eq!(strip_slot_at(500.0, 1200, 3, 1), None);
        assert_eq!(strip_slot_at(900.0, 1200, 3, 1), None);
        assert_eq!(strip_slot_at(500.0, 1200, 3, 2), Some(1));
        assert_eq!(strip_slot_at(900.0, 1200, 3, 2), None);
    }

    #[test]
    fn a_ten_entry_popup_addresses_all_ten() {
        // The shape the render/hit-test drift got wrong: the renderer
        // capped at EMOJI_STRIP_SLOTS while the hit-test divided by the
        // full list, so taps past the tenth picked the wrong entry.
        // Passing the same count to both is what keeps them agreeing.
        for slot in 0..10 {
            #[allow(clippy::cast_precision_loss)]
            let x = (slot as f32) * 120.0 + 60.0;
            assert_eq!(strip_slot_at(x, 1200, 10, 10), Some(slot));
        }
    }

    #[test]
    fn degenerate_inputs_do_not_divide_by_zero() {
        assert_eq!(strip_slot_at(10.0, 0, 3, 3), None);
        assert_eq!(strip_slot_at(10.0, 1200, 0, 3), None);
        assert_eq!(strip_slot_at(10.0, 1200, 3, 0), None);
    }
}

#[cfg(test)]
mod aspect_tests {
    use super::*;
    use osk_core::layout::LayoutCatalog;

    /// The layouts of the packs `make fetch-lang` installs.
    fn installed() -> LayoutCatalog {
        let dir = osk_core::data_paths::checkout_data_dir().join("layouts");
        LayoutCatalog::from_dirs(&[dir]).expect("layouts")
    }

    /// The keypad stops stretching and centres; letter layouts do not.
    ///
    /// A full-width 4-column grid on a 1920 px panel gives 480 px digits,
    /// which reads as a broken keyboard rather than a keypad. The cap is
    /// against the ROW HEIGHT so it holds at any panel size.
    #[test]
    fn a_capped_layout_is_centred_and_the_others_still_fill_the_width() {
        let cat = installed();
        let (w, h) = (1920u32, 260u32);

        let numeric = cat.get("numeric").expect("numeric layout");
        assert!(
            numeric.max_key_aspect.is_some(),
            "the keypad is the layout this exists for"
        );
        let mut cache = KeyboardLayoutCache::empty();
        cache.rebuild_with_width(numeric, ViewId::Base, w, h);
        let rects: Vec<_> = cache.rects().collect();
        let left = rects.iter().map(|(_, _, r)| r.x()).fold(f32::MAX, f32::min);
        let right = rects
            .iter()
            .map(|(_, _, r)| r.x() + r.width())
            .fold(0.0_f32, f32::max);
        assert!(left > 1.0, "keypad should not start at the panel edge");
        assert!(
            ((left) - (w as f32 - right)).abs() < 1.0,
            "keypad should be centred: {left} px left, {} px right",
            w as f32 - right
        );
        let row_h = h as f32 / 4.0;
        let key_w = rects[0].2.width();
        assert!(
            key_w <= row_h * 1.25 + 0.5,
            "a key is {key_w} px wide against a {row_h} px row — the cap did not apply"
        );

        // A letter layout has no cap and must still span the panel, or
        // every existing layout just got narrower.
        let us = cat.get("us").expect("us layout");
        assert!(us.max_key_aspect.is_none());
        let mut cache = KeyboardLayoutCache::empty();
        cache.rebuild_with_width(us, ViewId::Base, w, h);
        let rects: Vec<_> = cache.rects().collect();
        let left = rects.iter().map(|(_, _, r)| r.x()).fold(f32::MAX, f32::min);
        let right = rects
            .iter()
            .map(|(_, _, r)| r.x() + r.width())
            .fold(0.0_f32, f32::max);
        assert!(
            left < 1.0 && right > w as f32 - 1.0,
            "us must fill the width"
        );
    }

    /// Every drawn key must still be hittable at its own centre — the
    /// centring offset applies to painting and hit-testing alike.
    #[test]
    fn every_keypad_key_is_hittable_at_its_centre() {
        let cat = installed();
        let numeric = cat.get("numeric").expect("numeric layout");
        let mut cache = KeyboardLayoutCache::empty();
        cache.rebuild_with_width(numeric, ViewId::Base, 1920, 260);
        let rects: Vec<_> = cache.rects().collect();
        assert!(!rects.is_empty(), "the numeric layout has no keys");
        for (row, col, r) in rects {
            let hit = cache
                .hit_test(r.x() + r.width() / 2.0, r.y() + r.height() / 2.0)
                .unwrap_or_else(|| panic!("({row},{col}) not hittable at its centre"));
            assert_eq!((hit.row, hit.col), (row, col));
        }
    }
}

#[cfg(test)]
mod popup_tests {
    use super::*;

    // ---- floating long-press popup -------------------------------------
    #[test]
    fn popup_floats_above_the_anchor_and_centres_on_it() {
        // A key at x=100..160, y=200..260 on a 600x400 panel.
        let g = popup_geometry((100.0, 200.0, 60.0, 60.0), 3, 600.0, 400.0).unwrap();
        assert_eq!(g.cols, 3, "three alts fit on one row here");
        assert_eq!(g.rows, 1);
        assert!(g.y + g.height() <= 200.0, "must sit ABOVE the key: {g:?}");
        let popup_centre = g.x + g.width() / 2.0;
        assert!(
            (popup_centre - 130.0).abs() < 1.0,
            "should centre on the key's centre (130), got {popup_centre}"
        );
    }
    #[test]
    fn popup_is_clamped_inside_the_panel() {
        // Anchor hard against the left edge: the popup would extend past
        // 0 if it were simply centred.
        let g = popup_geometry((0.0, 200.0, 40.0, 40.0), 5, 600.0, 400.0).unwrap();
        assert!(g.x >= 0.0, "ran off the left: {g:?}");
        // …and against the right.
        let g = popup_geometry((560.0, 200.0, 40.0, 40.0), 5, 600.0, 400.0).unwrap();
        assert!(g.x + g.width() <= 600.0 + 0.01, "ran off the right: {g:?}");
    }
    #[test]
    fn popup_drops_below_when_there_is_no_room_above() {
        // Anchor on the top row — nothing above it to float into.
        let g = popup_geometry((100.0, 0.0, 40.0, 40.0), 3, 600.0, 400.0).unwrap();
        assert!(g.y >= 40.0, "must fall back to below the key: {g:?}");
    }
    #[test]
    fn popup_wraps_to_a_grid_when_a_row_will_not_fit() {
        // Ten alts on a narrow panel: cells are 44 px, so only 4 fit
        // across, giving 3 rows.
        let g = popup_geometry((80.0, 200.0, 40.0, 40.0), 10, 180.0, 400.0).unwrap();
        assert!(g.cols < 10 && g.cols >= 1, "should wrap: {g:?}");
        assert_eq!(g.rows, 10_usize.div_ceil(g.cols));
        assert!(g.width() <= 180.0 + 0.01, "wider than the panel: {g:?}");
    }
    #[test]
    fn every_drawn_cell_is_hittable_at_its_own_centre() {
        // THE agreement test. The painter fills `cell_rect(i)`; the
        // hit-test resolves `popup_slot_at`. If those two ever disagree
        // the popup responds to taps somewhere it was not drawn, which is
        // exactly how the emoji strip drifted.
        for n in 1..=10usize {
            let g = popup_geometry((200.0, 240.0, 48.0, 48.0), n, 800.0, 400.0).unwrap();
            for i in 0..n {
                let (cx, cy, cw, ch) = g.cell_rect(i);
                let hit = popup_slot_at(&g, cx + cw / 2.0, cy + ch / 2.0, n);
                assert_eq!(hit, Some(i), "n={n} cell {i} centre resolved to {hit:?}");
            }
        }
    }
    #[test]
    fn a_tap_outside_the_popup_selects_nothing() {
        let g = popup_geometry((200.0, 240.0, 48.0, 48.0), 3, 800.0, 400.0).unwrap();
        assert_eq!(popup_slot_at(&g, g.x - 5.0, g.y + 5.0, 3), None, "left");
        assert_eq!(
            popup_slot_at(&g, g.x + g.width() + 5.0, g.y + 5.0, 3),
            None,
            "right"
        );
        assert_eq!(popup_slot_at(&g, g.x + 5.0, g.y - 5.0, 3), None, "above");
        assert_eq!(
            popup_slot_at(&g, g.x + 5.0, g.y + g.height() + 5.0, 3),
            None,
            "below"
        );
        assert_eq!(popup_slot_at(&g, f32::NAN, g.y, 3), None, "NaN");
    }
    #[test]
    fn a_partly_filled_last_row_has_no_phantom_cells() {
        // 5 alts across 3 columns = 2 rows, the second holding 2. The
        // third cell of that row is empty and must not be selectable.
        let g = popup_geometry((200.0, 240.0, 48.0, 48.0), 5, 200.0, 400.0).unwrap();
        assert_eq!(g.cols, 3);
        assert_eq!(g.rows, 2);
        let (cx, cy, cw, ch) = g.cell_rect(5); // one past the last real alt
        assert_eq!(popup_slot_at(&g, cx + cw / 2.0, cy + ch / 2.0, 5), None);
    }
    #[test]
    fn no_popup_for_no_alternatives() {
        assert!(popup_geometry((100.0, 100.0, 40.0, 40.0), 0, 600.0, 400.0).is_none());
    }
}
