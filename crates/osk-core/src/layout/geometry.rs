//! Where each key sits on the panel.
//!
//! The one definition of the key grid's geometry. The daemon draws and
//! hit-tests these rectangles, and the corrector measures each tap against
//! their centres, so a tap is judged against the keys the user saw.

// Panel dimensions are a few thousand pixels and key counts a few dozen:
// exact in f32.
#![allow(clippy::cast_precision_loss)]

use super::{Direction, LayoutDef, ViewId};

/// One key's rectangle in panel pixels, origin top-left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyRect {
    /// Row in the view, top-down.
    pub row: usize,
    /// Key in the row, in reading order.
    pub col: usize,
    /// Left edge.
    pub x: f32,
    /// Top edge.
    pub y: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
}

impl KeyRect {
    /// The rectangle's centre.
    #[must_use]
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }

    /// Whether `(x, y)` falls inside: left and top edges in, right and
    /// bottom out, so neighbouring keys never both claim a point.
    #[must_use]
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.w && y < self.y + self.h
    }
}

/// Lay out `view_id` of `layout` on a `width` × `height` panel.
///
/// Rows share the height by their height units and keys share their row's
/// width by their width units. A layout with `max_key_aspect` stops a key
/// growing wider than that many row heights, and the row is centred
/// instead. Right-to-left layouts mirror each row. A key with no area is
/// left out.
#[must_use]
pub fn key_rects(layout: &LayoutDef, view_id: ViewId, width: u32, height: u32) -> Vec<KeyRect> {
    let mut out = Vec::new();
    let Some(view) = layout.view(view_id) else {
        return out;
    };
    let rtl = matches!(layout.direction, Direction::Rtl);
    let total_row_units: f32 = view.rows.iter().map(|r| r.height_units).sum();
    if total_row_units <= 0.0 {
        return out;
    }
    let px_per_row_unit = height as f32 / total_row_units;
    let mut y = 0.0_f32;
    for (ri, row) in view.rows.iter().enumerate() {
        let row_h = row.height_units * px_per_row_unit;
        let total_w_units: f32 = row.keys.iter().map(|k| k.width_units).sum();
        if total_w_units <= 0.0 {
            y += row_h;
            continue;
        }
        let mut px_per_w_unit = width as f32 / total_w_units;
        if let Some(cap) = layout.max_key_aspect
            && cap > 0.0
        {
            px_per_w_unit = (row_h * cap).max(1.0).min(px_per_w_unit);
        }
        // The width the row occupies, and the inset that centres it: the
        // full width and zero unless the cap applied.
        let used = px_per_w_unit * total_w_units;
        let inset = (width as f32 - used) / 2.0;
        // `x` runs within the row, so the mirror reflects around the row
        // rather than the panel.
        let mut x = 0.0_f32;
        for (ci, key) in row.keys.iter().enumerate() {
            let w = key.width_units * px_per_w_unit;
            let draw_x = inset + if rtl { used - x - w } else { x };
            let has_area = w > 0.0 && row_h > 0.0 && draw_x.is_finite() && y.is_finite();
            if has_area {
                out.push(KeyRect {
                    row: ri,
                    col: ci,
                    x: draw_x,
                    y,
                    w,
                    h: row_h,
                });
            }
            x += w;
        }
        y += row_h;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_stack_down_and_keys_fill_each_row() {
        let cat = crate::layout::loader::test_catalog();
        let us = cat.get("us").unwrap();
        let rects = key_rects(us, ViewId::Base, 1080, 260);
        let view = us.view(ViewId::Base).unwrap();
        let keys: usize = view.rows.iter().map(|r| r.keys.len()).sum();
        assert_eq!(rects.len(), keys, "every key with an area gets a rect");
        assert!(rects[0].y.abs() < f32::EPSILON && rects[0].x.abs() < f32::EPSILON);
        let bottom = rects.iter().map(|r| r.y + r.h).fold(0.0_f32, f32::max);
        assert!(
            (bottom - 260.0).abs() < 0.01,
            "rows fill the height: {bottom}"
        );
        for row in 0..view.rows.len() {
            let right = rects
                .iter()
                .filter(|r| r.row == row)
                .map(|r| r.x + r.w)
                .fold(0.0_f32, f32::max);
            assert!((right - 1080.0).abs() < 0.01, "row {row} ends at {right}");
        }
    }

    #[test]
    fn a_right_to_left_layout_mirrors_each_row() {
        let cat = crate::layout::loader::test_catalog();
        let rtl = cat
            .iter()
            .map(|(_, l)| l)
            .find(|l| matches!(l.direction, Direction::Rtl))
            .expect("an RTL layout is built in");
        let rects = key_rects(rtl, ViewId::Base, 1080, 260);
        let first_row: Vec<&KeyRect> = rects.iter().filter(|r| r.row == 0).collect();
        assert!(first_row.len() > 1);
        assert!(
            first_row[0].x > first_row[1].x,
            "the first key in reading order sits to the right"
        );
    }

    #[test]
    fn every_right_to_left_layout_is_drawn_the_right_way_round() {
        use crate::layout::def::KeyAction;
        // Where the key with `action`, or the one typing `label`, is drawn
        // on `view`: its left edge.
        let x_of =
            |l: &LayoutDef, view: ViewId, pick: &dyn Fn(&crate::layout::def::Key) -> bool| {
                let v = l.view(view)?;
                key_rects(l, view, 1080, 260)
                    .into_iter()
                    .find(|r| {
                        v.rows
                            .get(r.row)
                            .and_then(|row| row.keys.get(r.col))
                            .is_some_and(pick)
                    })
                    .map(|r| r.x)
            };
        let mut seen = 0;
        for (id, l) in crate::layout::loader::test_catalog().iter() {
            if !matches!(l.direction, Direction::Rtl) {
                continue;
            }
            seen += 1;
            let action = |a: KeyAction| move |k: &crate::layout::def::Key| k.action == Some(a);
            let label = |s: &'static str| move |k: &crate::layout::def::Key| k.label == s;
            // As on a phone: Shift at the left of its row and Backspace at
            // the right, the view key at the left of the bottom row and
            // Enter at the right; and the digits from 1, at the left.
            let shift = x_of(l, ViewId::Base, &action(KeyAction::Shift));
            let back = x_of(l, ViewId::Base, &action(KeyAction::Backspace));
            assert!(
                shift < back,
                "{id}: Shift at {shift:?}, Backspace at {back:?}"
            );
            let symbols = x_of(
                l,
                ViewId::Base,
                &action(KeyAction::SwitchView(ViewId::Symbol1)),
            );
            let enter = x_of(l, ViewId::Base, &action(KeyAction::Enter));
            assert!(
                symbols < enter,
                "{id}: ?123 at {symbols:?}, Enter at {enter:?}"
            );
            let one = x_of(l, ViewId::Symbol1, &label("1"));
            let zero = x_of(l, ViewId::Symbol1, &label("0"));
            assert!(one < zero, "{id}: 1 at {one:?}, 0 at {zero:?}");
        }
        assert!(seen > 0, "no right-to-left layout is built in");
    }

    #[test]
    fn a_point_is_in_exactly_one_key() {
        let cat = crate::layout::loader::test_catalog();
        let rects = key_rects(cat.get("us").unwrap(), ViewId::Base, 1080, 260);
        for r in &rects {
            let (cx, cy) = r.center();
            assert_eq!(rects.iter().filter(|k| k.contains(cx, cy)).count(), 1);
        }
    }
}
