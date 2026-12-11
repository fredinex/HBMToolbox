//! The sizing field: the hull's mean edge length at each hull node, growing inward.

use super::predicates::P3;

struct Node {
    idx: usize,
    axis: usize,
    left: Option<usize>,
    right: Option<usize>,
}

/// A static k-d tree over the hull nodes.
pub struct Sizing {
    pts: Vec<P3>,
    h: Vec<f64>,
    nodes: Vec<Node>,
    root: Option<usize>,
    k: usize,
    g: f64,
    cap: f64,
}

fn build(pts: &[P3], ids: &mut [usize], nodes: &mut Vec<Node>) -> Option<usize> {
    if ids.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in ids.iter() {
        for m in 0..3 {
            lo[m] = lo[m].min(pts[i][m]);
            hi[m] = hi[m].max(pts[i][m]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).partial_cmp(&(hi[b] - lo[b])).unwrap())
        .unwrap();
    ids.sort_by(|&a, &b| pts[a][axis].partial_cmp(&pts[b][axis]).unwrap().then(a.cmp(&b)));
    let mid = ids.len() / 2;
    let idx = ids[mid];
    let (l, r) = ids.split_at_mut(mid);
    let left = build(pts, l, nodes);
    let right = build(pts, &mut r[1..], nodes);
    nodes.push(Node { idx, axis, left, right });
    Some(nodes.len() - 1)
}

impl Sizing {
    /// `points`: all hull points, `tri`: hull triangles.
    pub fn new(points: &[P3], tri: &[[usize; 3]], growth: f64, max_volume: Option<f64>) -> Sizing {
        let mut total = vec![0.0; points.len()];
        let mut count = vec![0.0; points.len()];
        for t in tri {
            for &(i, j) in &[(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (points[t[i]], points[t[j]]);
                let l = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                for &c in &[t[i], t[j]] {
                    total[c] += l;
                    count[c] += 1.0;
                }
            }
        }
        let mut ids: Vec<usize> = tri.iter().flat_map(|t| t.iter().cloned()).collect();
        ids.sort_unstable();
        ids.dedup();
        let pts: Vec<P3> = ids.iter().map(|&i| points[i]).collect();
        let h: Vec<f64> = ids.iter().map(|&i| total[i] / count[i]).collect();
        let mut order: Vec<usize> = (0..pts.len()).collect();
        let mut nodes = Vec::new();
        let root = build(&pts, &mut order, &mut nodes);
        Sizing {
            k: 12.min(pts.len()),
            g: (growth - 1.0).max(0.0),
            cap: match max_volume {
                None => f64::INFINITY,
                Some(v) => (6.0 * 2.0f64.sqrt() * v).powf(1.0 / 3.0),
            },
            pts,
            h,
            nodes,
            root,
        }
    }

    fn search(&self, node: Option<usize>, p: &P3, best: &mut Vec<(f64, usize)>) {
        let Some(n) = node else { return };
        let nd = &self.nodes[n];
        let q = &self.pts[nd.idx];
        let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
        if best.len() < self.k || d2 < best[best.len() - 1].0 {
            let pos = best.partition_point(|e| e.0 <= d2);
            best.insert(pos, (d2, nd.idx));
            if best.len() > self.k {
                best.pop();
            }
        }
        let diff = p[nd.axis] - q[nd.axis];
        let (near, far) = if diff <= 0.0 { (nd.left, nd.right) } else { (nd.right, nd.left) };
        self.search(near, p, best);
        if best.len() < self.k || diff * diff < best[best.len() - 1].0 {
            self.search(far, p, best);
        }
    }

    pub fn at(&self, p: &P3) -> f64 {
        let mut best = Vec::with_capacity(self.k + 1);
        self.search(self.root, p, &mut best);
        let m = best.iter().map(|&(d2, i)| self.h[i] + self.g * d2.sqrt()).fold(f64::INFINITY, f64::min);
        m.min(self.cap)
    }
}
