//! The closest point on a triangulated surface: a bounding-volume hierarchy over the triangles
//! and Ericson's point-triangle test (as `Tools/closest_point.py` does it). Of triangles
//! equally near the lowest index wins; a triangle whose test is not finite (no area) is not a
//! candidate.

pub type V3 = [f64; 3];

#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
pub fn finite(a: V3) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

const LEAF: usize = 4;

struct Node {
    lo: V3,
    hi: V3,
    /// Inner node: the two children's indices. Leaf: `left` is the first slot of `order`,
    /// `right` the count.
    left: u32,
    right: u32,
    leaf: bool,
}

pub struct Surface {
    a: Vec<V3>,
    b: Vec<V3>,
    c: Vec<V3>,
    pub normals: Vec<V3>,
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl Surface {
    pub fn new(vertices: &[V3], triangles: &[[usize; 3]]) -> Surface {
        let n = triangles.len();
        let a: Vec<V3> = triangles.iter().map(|t| vertices[t[0]]).collect();
        let b: Vec<V3> = triangles.iter().map(|t| vertices[t[1]]).collect();
        let c: Vec<V3> = triangles.iter().map(|t| vertices[t[2]]).collect();
        let normals: Vec<V3> = (0..n)
            .map(|i| {
                let x = cross(sub(b[i], a[i]), sub(c[i], a[i]));
                let l = norm(x);
                if l > 0.0 {
                    scale(x, 1.0 / l)
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let centre: Vec<V3> = (0..n)
            .map(|i| {
                [(a[i][0] + b[i][0] + c[i][0]) / 3.0, (a[i][1] + b[i][1] + c[i][1]) / 3.0,
                 (a[i][2] + b[i][2] + c[i][2]) / 3.0]
            })
            .collect();
        let mut s = Surface { a, b, c, normals, nodes: Vec::new(), order: (0..n as u32).collect() };
        if n > 0 {
            s.build(&centre, 0, n);
        }
        s
    }

    fn bounds(&self, lo: usize, hi: usize) -> (V3, V3) {
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for &t in &self.order[lo..hi] {
            for v in [self.a[t as usize], self.b[t as usize], self.c[t as usize]] {
                for k in 0..3 {
                    mn[k] = mn[k].min(v[k]);
                    mx[k] = mx[k].max(v[k]);
                }
            }
        }
        (mn, mx)
    }

    /// Build the node of `order[lo..hi]`, return its index.
    fn build(&mut self, centre: &[V3], lo: usize, hi: usize) -> u32 {
        let (mn, mx) = self.bounds(lo, hi);
        let me = self.nodes.len() as u32;
        self.nodes.push(Node { lo: mn, hi: mx, left: lo as u32, right: (hi - lo) as u32, leaf: true });
        if hi - lo <= LEAF {
            return me;
        }
        // split at the median of the centres along the widest axis of the centres' box
        let mut cmn = [f64::INFINITY; 3];
        let mut cmx = [f64::NEG_INFINITY; 3];
        for &t in &self.order[lo..hi] {
            for k in 0..3 {
                cmn[k] = cmn[k].min(centre[t as usize][k]);
                cmx[k] = cmx[k].max(centre[t as usize][k]);
            }
        }
        let mut axis = 0;
        for k in 1..3 {
            if cmx[k] - cmn[k] > cmx[axis] - cmn[axis] {
                axis = k;
            }
        }
        let mid = (lo + hi) / 2;
        self.order[lo..hi].select_nth_unstable_by(mid - lo, |&x, &y| {
            centre[x as usize][axis]
                .partial_cmp(&centre[y as usize][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.cmp(&y))
        });
        let l = self.build(centre, lo, mid);
        let r = self.build(centre, mid, hi);
        let node = &mut self.nodes[me as usize];
        node.left = l;
        node.right = r;
        node.leaf = false;
        me
    }

    #[inline]
    fn box_d2(node: &Node, p: V3) -> f64 {
        let mut d = 0.0;
        for k in 0..3 {
            let e = (node.lo[k] - p[k]).max(p[k] - node.hi[k]).max(0.0);
            d += e * e;
        }
        d
    }

    /// `(foot, triangle, distance)` of the point nearest to `p`.
    pub fn nearest(&self, p: V3) -> (V3, usize, f64) {
        if self.nodes.is_empty() {
            return (p, 0, f64::NAN);
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_t = usize::MAX;
        let mut best_f = p;
        let mut stack = [0u32; 128];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = &self.nodes[stack[top] as usize];
            if Self::box_d2(node, p) > best_d2 {
                continue;
            }
            if node.leaf {
                for &t in &self.order[node.left as usize..(node.left + node.right) as usize] {
                    let t = t as usize;
                    let f = closest_on_triangle(p, self.a[t], self.b[t], self.c[t]);
                    if !finite(f) {
                        continue;
                    }
                    let d = sub(f, p);
                    let d2 = dot(d, d);
                    if d2 < best_d2 || (d2 == best_d2 && t < best_t) {
                        best_d2 = d2;
                        best_t = t;
                        best_f = f;
                    }
                }
            } else {
                let (l, r) = (node.left, node.right);
                let dl = Self::box_d2(&self.nodes[l as usize], p);
                let dr = Self::box_d2(&self.nodes[r as usize], p);
                let (near, far) = if dl <= dr { (l, r) } else { (r, l) };
                stack[top] = far;
                stack[top + 1] = near;
                top += 2;
            }
        }
        if best_t == usize::MAX {
            // every triangle is without area: the nearest corner
            let mut bd = f64::INFINITY;
            for t in 0..self.a.len() {
                for v in [self.a[t], self.b[t], self.c[t]] {
                    let d = sub(v, p);
                    let d2 = dot(d, d);
                    if d2 < bd {
                        bd = d2;
                        best_f = v;
                        best_t = t;
                    }
                }
            }
            best_d2 = bd;
        }
        (best_f, best_t, best_d2.sqrt())
    }
}

/// Ericson, Real-Time Collision Detection 5.1.5; the regions in the order of the Python
/// version.
fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return add(a, scale(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return add(a, scale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    let e43 = d4 - d3;
    let e56 = d5 - d6;
    if va <= 0.0 && e43 >= 0.0 && e56 >= 0.0 {
        return add(b, scale(sub(c, b), e43 / (e43 + e56)));
    }
    let denom = va + vb + vc;
    add(add(a, scale(ab, vb / denom)), scale(ac, vc / denom))
}
