//! Swipe-typing path accumulator. The scoring (path → word) lives in the
//! `swipe` module at crate root; this file is just the geometric path.

/// One sampled point along a swipe path.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SwipePoint {
    /// Surface x.
    pub x: f32,
    /// Surface y.
    pub y: f32,
    /// Time at sample.
    pub t_ms: u64,
}

/// Full swipe path — a polyline in surface coordinates with timestamps.
#[derive(Debug, Clone)]
pub struct SwipePath {
    /// Touch id this path belongs to.
    pub touch_id: i32,
    /// Samples in order.
    pub points: Vec<SwipePoint>,
}

impl SwipePath {
    /// Empty path.
    #[must_use]
    pub fn new(touch_id: i32) -> Self {
        Self {
            touch_id,
            points: Vec::new(),
        }
    }

    /// Append a point, dropping duplicates.
    pub fn push(&mut self, p: SwipePoint) {
        if let Some(last) = self.points.last() {
            // Discard if identical to the previous sample — compositors sometimes
            // deliver duplicates on the same frame.
            if (last.x - p.x).abs() < 0.5 && (last.y - p.y).abs() < 0.5 {
                return;
            }
        }
        self.points.push(p);
    }

    /// Total arc length in pixels.
    #[must_use]
    pub fn length(&self) -> f32 {
        self.points
            .windows(2)
            .map(|w| {
                let dx = w[1].x - w[0].x;
                let dy = w[1].y - w[0].y;
                dx.hypot(dy)
            })
            .sum()
    }

    /// Duration of the swipe.
    #[must_use]
    pub fn duration_ms(&self) -> u64 {
        match (self.points.first(), self.points.last()) {
            (Some(a), Some(b)) => b.t_ms.saturating_sub(a.t_ms),
            _ => 0,
        }
    }

    /// Return indices of "corner" points — local maxima of direction change.
    /// These correspond to letter-key centers the user paused near.
    #[must_use]
    pub fn corners(&self, min_angle_deg: f32) -> Vec<usize> {
        let mut out = Vec::new();
        if self.points.len() < 3 {
            return out;
        }
        let threshold = min_angle_deg.to_radians().cos();
        for i in 1..self.points.len() - 1 {
            let p0 = self.points[i - 1];
            let p1 = self.points[i];
            let p2 = self.points[i + 1];
            let (ax, ay) = (p1.x - p0.x, p1.y - p0.y);
            let (bx, by) = (p2.x - p1.x, p2.y - p1.y);
            let la = ax.hypot(ay);
            let lb = bx.hypot(by);
            if la < 1.0 || lb < 1.0 {
                continue;
            }
            let cos = (ax * bx + ay * by) / (la * lb);
            if cos < threshold {
                out.push(i);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_is_polyline_sum() {
        let mut p = SwipePath::new(0);
        p.push(SwipePoint {
            x: 0.0,
            y: 0.0,
            t_ms: 0,
        });
        p.push(SwipePoint {
            x: 3.0,
            y: 4.0,
            t_ms: 10,
        });
        p.push(SwipePoint {
            x: 3.0,
            y: 4.0 + 12.0,
            t_ms: 20,
        });
        assert!((p.length() - 17.0).abs() < 1e-3);
    }

    #[test]
    fn dedup_drops_exact_repeats() {
        let mut p = SwipePath::new(0);
        p.push(SwipePoint {
            x: 10.0,
            y: 10.0,
            t_ms: 0,
        });
        p.push(SwipePoint {
            x: 10.0,
            y: 10.0,
            t_ms: 1,
        });
        assert_eq!(p.points.len(), 1);
    }

    #[test]
    fn corners_detects_right_angle() {
        let mut p = SwipePath::new(0);
        // Horizontal then vertical — a sharp 90° corner at index 1.
        p.push(SwipePoint {
            x: 0.0,
            y: 0.0,
            t_ms: 0,
        });
        p.push(SwipePoint {
            x: 10.0,
            y: 0.0,
            t_ms: 10,
        });
        p.push(SwipePoint {
            x: 10.0,
            y: 10.0,
            t_ms: 20,
        });
        assert_eq!(p.corners(45.0), vec![1]);
    }
}
