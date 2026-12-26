//! Upright 3D boxes and how much two of them overlap.
//!
//! The box every driving dataset labels objects with: a center, a size, and a heading. It
//! may turn about Z and may not tilt, which is what makes the overlap of two of them a
//! polygon intersection in the ground plane times an interval in height.

use crate::vec3::Vec3;

/// A box standing on the ground plane, turned by `yaw` about Z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Box3d {
    pub center: Vec3,
    /// Extent along the heading.
    pub length: f64,
    /// Extent across the heading.
    pub width: f64,
    /// Extent along Z.
    pub height: f64,
    /// Heading in radians, from the X axis towards Y.
    pub yaw: f64,
}

/// A rectangle clipped by four half-planes gains at most one corner from each.
const MAX_CORNERS: usize = 8;

impl Box3d {
    fn is_valid(&self) -> bool {
        let c = self.center;
        [c.x, c.y, c.z, self.yaw].iter().all(|v| v.is_finite())
            && [self.length, self.width, self.height]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
    }

    fn footprint(&self) -> f64 {
        self.length * self.width
    }

    /// The area two footprints share, seen from above.
    fn shared_footprint(&self, other: &Self) -> f64 {
        // Work in this box's own frame, where it is an axis-aligned rectangle about the
        // origin. World coordinates run to millions of metres, and subtracting the center
        // first is what keeps a centimetre meaningful there.
        let (dx, dy) = (
            other.center.x - self.center.x,
            other.center.y - self.center.y,
        );
        let (sin, cos) = self.yaw.sin_cos();
        let mid = (dx * cos + dy * sin, dy * cos - dx * sin);
        let (s, c) = (other.yaw - self.yaw).sin_cos();
        let (l, w) = (other.length / 2.0, other.width / 2.0);
        let mut poly = [(0.0, 0.0); MAX_CORNERS];
        for (p, (x, y)) in poly.iter_mut().zip([(l, w), (-l, w), (-l, -w), (l, -w)]) {
            *p = (mid.0 + x * c - y * s, mid.1 + x * s + y * c);
        }
        let mut n = 4;
        // Each edge is an outward normal and its distance from the center, and keeps the points
        // whose signed distance inside it is not negative.
        let (hl, hw) = (self.length / 2.0, self.width / 2.0);
        for (nx, ny, reach) in [
            (1.0, 0.0, hl),
            (-1.0, 0.0, hl),
            (0.0, 1.0, hw),
            (0.0, -1.0, hw),
        ] {
            let inside = |p: (f64, f64)| reach - (p.0 * nx + p.1 * ny);
            let mut out = [(0.0, 0.0); MAX_CORNERS];
            let mut m = 0;
            for i in 0..n {
                let (a, b) = (poly[i], poly[(i + 1) % n]);
                let (da, db) = (inside(a), inside(b));
                if da >= 0.0 && m < MAX_CORNERS {
                    out[m] = a;
                    m += 1;
                }
                if (da >= 0.0) != (db >= 0.0) && m < MAX_CORNERS {
                    let t = da / (da - db);
                    out[m] = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                    m += 1;
                }
            }
            (poly, n) = (out, m);
        }
        let twice: f64 = (0..n)
            .map(|i| {
                let (a, b) = (poly[i], poly[(i + 1) % n]);
                a.0 * b.1 - b.0 * a.1
            })
            .sum();
        (twice / 2.0).abs()
    }

    /// Intersection over union of the two footprints, on `[0, 1]`.
    ///
    /// `None` for a box with a non-finite field or a size that is not positive: it covers
    /// nothing, so there is no overlap to report.
    #[must_use]
    pub fn iou_bev(&self, other: &Self) -> Option<f64> {
        (self.is_valid() && other.is_valid()).then(|| {
            let shared = self.shared_footprint(other);
            ratio(shared, self.footprint() + other.footprint() - shared)
        })
    }

    /// Intersection over union of the two volumes, on `[0, 1]`.
    #[must_use]
    pub fn iou(&self, other: &Self) -> Option<f64> {
        (self.is_valid() && other.is_valid()).then(|| {
            let gap = (other.center.z - self.center.z).abs();
            let reach = (self.height + other.height) / 2.0 - gap;
            let tall = reach.clamp(0.0, self.height.min(other.height));
            if tall == 0.0 {
                return 0.0;
            }
            let shared = self.shared_footprint(other) * tall;
            let total = self.footprint() * self.height + other.footprint() * other.height;
            ratio(shared, total - shared)
        })
    }
}

/// Rounding can put a box's overlap with itself a hair past one.
fn ratio(shared: f64, union: f64) -> f64 {
    (shared / union).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    fn cube(x: f64, y: f64, z: f64, yaw: f64) -> Box3d {
        Box3d {
            center: Vec3::new(x, y, z),
            length: 2.0,
            width: 2.0,
            height: 2.0,
            yaw,
        }
    }

    fn close(a: Option<f64>, b: f64) {
        let a = a.unwrap();
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }

    #[test]
    fn known_overlaps() {
        let a = cube(0.0, 0.0, 0.0, 0.0);
        close(a.iou(&a), 1.0);
        close(a.iou_bev(&cube(1.0, 0.0, 0.0, 0.0)), 1.0 / 3.0);
        close(a.iou(&cube(1.0, 0.0, 1.0, 0.0)), 1.0 / 7.0);
        close(a.iou(&cube(0.0, 0.0, 5.0, 0.0)), 0.0);
        close(a.iou_bev(&cube(9.0, 0.0, 0.0, 0.3)), 0.0);
        // A square over itself turned 45 degrees shares a regular octagon.
        let octagon = 8.0 * (2f64.sqrt() - 1.0);
        close(
            a.iou_bev(&cube(0.0, 0.0, 0.0, FRAC_PI_4)),
            octagon / (8.0 - octagon),
        );
    }

    #[test]
    fn a_half_turn_is_the_same_box_and_order_does_not_matter() {
        let car = Box3d {
            length: 4.5,
            width: 1.8,
            ..cube(1e6, -2e6, 0.5, 0.7)
        };
        let flipped = Box3d {
            yaw: 0.7 + PI,
            ..car
        };
        close(car.iou(&flipped), 1.0);
        let other = Box3d {
            yaw: 1.9,
            ..cube(1e6 + 0.4, -2e6 + 0.3, 0.0, 0.0)
        };
        let forward = car.iou(&other).unwrap();
        assert!(forward > 0.1);
        close(other.iou(&car), forward);
        let across = Box3d {
            yaw: 0.7 + FRAC_PI_2,
            ..car
        };
        close(
            car.iou_bev(&across),
            1.8 * 1.8 / (2.0 * 4.5 * 1.8 - 1.8 * 1.8),
        );
    }

    #[test]
    fn a_box_with_no_extent_has_no_overlap_to_report() {
        let a = cube(0.0, 0.0, 0.0, 0.0);
        for bad in [
            Box3d { width: 0.0, ..a },
            Box3d { height: -1.0, ..a },
            Box3d { yaw: f64::NAN, ..a },
        ] {
            assert_eq!(a.iou(&bad), None);
            assert_eq!(bad.iou_bev(&a), None);
        }
    }
}
