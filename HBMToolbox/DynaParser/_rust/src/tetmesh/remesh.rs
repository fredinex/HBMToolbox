//! The surface remeshing stage of the tet mesher: a closed triangle surface meshed anew with
//! edges of about a given size (split, collapse, flip and smooth, features kept).
//!
//! `Tools/tetmesh/remesh.py` is the reference; the methods here follow its `_Remesher` one by
//! one. The features of the given surface (patches, feature lines, corners) are found in
//! Python and handed in. Only the random shake of the nodes differs from Python (an own
//! generator instead of NumPy's), so the meshes are close but not bit-identical.

use super::mesh::{FxMap, FxSet};
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use std::time::Instant;

type V3 = [f64; 3];

const LONG: f64 = 4.0 / 3.0;
const SHORT: f64 = 4.0 / 5.0;
/// Cosine of 50 degrees: the largest turn between neighbouring triangles a step may make.
const TURN: f64 = 0.642_787_609_686_539_4;
const SHAKE: (f64, f64) = (0.15, 0.04);
const PERIOD: f64 = 0.1;

fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(u: &V3, v: &V3) -> V3 {
    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
}
fn mid(a: &V3, b: &V3) -> V3 {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}
fn dist(a: &V3, b: &V3) -> f64 {
    let d = sub(a, b);
    dot(&d, &d).sqrt()
}
fn key(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}
fn centroid(a: &V3, b: &V3, c: &V3) -> V3 {
    [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
}

/// Unit normal and shape (1 for an equilateral triangle, 0 for a flat one).
fn unit(a: &V3, b: &V3, c: &V3) -> (V3, f64) {
    let u = sub(b, a);
    let v = sub(c, a);
    let n = cross(&u, &v);
    let twice = dot(&n, &n).sqrt();
    let w = sub(&v, &u);
    let total = dot(&u, &u) + dot(&v, &v) + dot(&w, &w);
    if twice <= 1e-12 * total {
        return ([0.0; 3], 0.0);
    }
    ([n[0] / twice, n[1] / twice, n[2] / twice], 2.0 * 3f64.sqrt() * twice / total)
}

/// Smallest angle of triangle `a b c`, as minus its cosine, folded into `least`.
fn least_cos(least: f64, a: &V3, b: &V3, c: &V3) -> f64 {
    let mut l = least;
    for (o, p, q) in [(a, b, c), (b, c, a), (c, a, b)] {
        let u = sub(p, o);
        let v = sub(q, o);
        l = l.min(-dot(&u, &v) / (dot(&u, &u) * dot(&v, &v)).max(1e-300).sqrt());
    }
    l
}

fn on_segment(p: &V3, a: &V3, b: &V3) -> V3 {
    let ab = sub(b, a);
    let t = (dot(&sub(p, a), &ab) / dot(&ab, &ab).max(1e-300)).clamp(0.0, 1.0);
    [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]]
}

/// The point of triangle `a b c` closest to `p`.
fn feet(p: &V3, a: &V3, b: &V3, c: &V3) -> V3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let (d00, d01, d11) = (dot(&ab, &ab), dot(&ab, &ac), dot(&ac, &ac));
    let (d20, d21) = (dot(&ap, &ab), dot(&ap, &ac));
    let den = (d00 * d11 - d01 * d01).max(1e-300);
    let v = (d11 * d20 - d01 * d21) / den;
    let w = (d00 * d21 - d01 * d20) / den;
    let mut best = [a[0] + v * ab[0] + w * ac[0], a[1] + v * ab[1] + w * ac[1], a[2] + v * ab[2] + w * ac[2]];
    let outside = v < 0.0 || w < 0.0 || v + w > 1.0;
    let mut d = if outside {
        f64::INFINITY
    } else {
        let r = sub(p, &best);
        dot(&r, &r)
    };
    for (s, e) in [(a, b), (b, c), (c, a)] {
        let f = on_segment(p, s, e);
        let r = sub(p, &f);
        let far = dot(&r, &r);
        if far < d {
            best = f;
            d = far;
        }
    }
    best
}

// -- a k-d tree over the centroids of one patch -----------------------------------------------

struct Tree {
    pts: Vec<V3>,
    /// the points in the order of the median splits: `order[lo..hi]` has its median at the middle
    order: Vec<usize>,
}

impl Tree {
    fn new(pts: Vec<V3>) -> Tree {
        let mut order: Vec<usize> = (0..pts.len()).collect();
        fn build(pts: &[V3], o: &mut [usize], depth: usize) {
            if o.len() <= 1 {
                return;
            }
            let ax = depth % 3;
            let m = o.len() / 2;
            o.select_nth_unstable_by(m, |&a, &b| pts[a][ax].total_cmp(&pts[b][ax]).then(a.cmp(&b)));
            let (l, r) = o.split_at_mut(m);
            build(pts, l, depth + 1);
            build(pts, &mut r[1..], depth + 1);
        }
        build(&pts, &mut order, 0);
        Tree { pts, order }
    }

    /// The indices of the `k` points nearest to `q`, nearest first.
    fn nearest(&self, q: &V3, k: usize) -> Vec<usize> {
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        self.walk(0, self.order.len(), 0, q, k, &mut best);
        best.into_iter().map(|(_, i)| i).collect()
    }

    fn walk(&self, lo: usize, hi: usize, depth: usize, q: &V3, k: usize, best: &mut Vec<(f64, usize)>) {
        if lo >= hi {
            return;
        }
        let m = lo + (hi - lo) / 2;
        let i = self.order[m];
        let p = &self.pts[i];
        let d = sub(p, q);
        let d2 = dot(&d, &d);
        let entry = (d2, i);
        if best.len() < k || entry < *best.last().unwrap() {
            let at = best.partition_point(|x| *x < entry);
            best.insert(at, entry);
            best.truncate(k);
        }
        let delta = q[depth % 3] - p[depth % 3];
        let (near, far) = if delta < 0.0 { ((lo, m), (m + 1, hi)) } else { ((m + 1, hi), (lo, m)) };
        self.walk(near.0, near.1, depth + 1, q, k, best);
        if best.len() < k || delta * delta <= best.last().unwrap().0 {
            self.walk(far.0, far.1, depth + 1, q, k, best);
        }
    }
}

/// The given surface of one patch: what nodes are put back onto.
struct RefPatch {
    tree: Tree,
    corners: Vec<[V3; 3]>,
    normal: Vec<V3>,
}

/// A small deterministic generator (splitmix64) for the shake.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Normals of triangles about to change.
type Normals = Vec<(usize, V3)>;

fn normal_of(n: &Normals, t: usize) -> Option<V3> {
    n.iter().find(|(i, _)| *i == t).map(|(_, v)| *v)
}

fn inter(a: &[usize], b: &[usize]) -> Vec<usize> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn inter_any(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

fn sorted_dedup(mut v: Vec<usize>) -> Vec<usize> {
    v.sort_unstable();
    v.dedup();
    v
}

struct Remesher {
    size: f64,
    p: Vec<V3>,
    tri: Vec<[usize; 3]>,
    alive: Vec<bool>,
    count: usize,
    /// the triangles around each node, sorted
    star: Vec<Vec<usize>>,
    patch: Vec<usize>,
    line: FxMap<(usize, usize), usize>,
    along: Vec<Option<Vec<usize>>>,
    corner: Vec<bool>,
    refs: Vec<RefPatch>,
    ref_line: Vec<Vec<(V3, V3)>>,
    rng: Rng,
    tick: Py<PyAny>,
    last: Instant,
}

impl Remesher {
    /// Ask the caller whether the time is up (at most every `PERIOD` unless `force`); raise
    /// whatever it raises, or `TimeoutError` when it answers true.
    fn in_time(&mut self, force: bool) -> PyResult<()> {
        if !force && self.last.elapsed().as_secs_f64() < PERIOD {
            return Ok(());
        }
        self.last = Instant::now();
        let over = Python::attach(|py| self.tick.call0(py)?.is_truthy(py))?;
        if over {
            return Err(PyTimeoutError::new_err("the time allowed was over while the surface was meshed"));
        }
        Ok(())
    }

    fn corners(&self, t: usize) -> (V3, V3, V3) {
        let c = self.tri[t];
        (self.p[c[0]], self.p[c[1]], self.p[c[2]])
    }

    fn unit_of(&self, t: usize) -> (V3, f64) {
        let (a, b, c) = self.corners(t);
        unit(&a, &b, &c)
    }

    fn ids(&self) -> Vec<usize> {
        (0..self.tri.len()).filter(|&t| self.alive[t]).collect()
    }

    /// Every edge (`u < v`) with its length, in the order of the nodes.
    fn edges_by_length(&self) -> (Vec<(usize, usize)>, Vec<f64>) {
        let mut e: Vec<(usize, usize)> = Vec::with_capacity(self.count * 3);
        for t in self.ids() {
            let c = self.tri[t];
            for (a, b) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])] {
                e.push(key(a, b));
            }
        }
        e.sort_unstable();
        e.dedup();
        let l = e.iter().map(|&(a, b)| dist(&self.p[a], &self.p[b])).collect();
        (e, l)
    }

    fn length(&self, u: usize, v: usize) -> f64 {
        dist(&self.p[u], &self.p[v])
    }

    fn beside(&self, u: usize, v: usize) -> Vec<usize> {
        inter(&self.star[u], &self.star[v])
    }

    fn others(&self, v: usize) -> Vec<usize> {
        sorted_dedup(self.star[v].iter().flat_map(|&t| self.tri[t]).filter(|&w| w != v).collect())
    }

    fn others_beside(&self, u: usize, v: usize) -> Vec<usize> {
        sorted_dedup(self.beside(u, v).iter().flat_map(|&t| self.tri[t]).filter(|&w| w != u && w != v).collect())
    }

    /// Smallest cosine between a triangle of `tids` and its neighbours across an edge that is no
    /// feature; `normal` has the normals of those about to change.
    fn turns(&self, tids: &[usize], normal: &Normals) -> f64 {
        let mut worst: f64 = 1.0;
        for &t in tids {
            let [a, b, c] = self.tri[t];
            let mine = normal_of(normal, t).unwrap_or_else(|| self.unit_of(t).0);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if self.line.contains_key(&key(u, v)) {
                    continue;
                }
                for o in inter(&self.star[u], &self.star[v]) {
                    if o != t {
                        let theirs = normal_of(normal, o).unwrap_or_else(|| self.unit_of(o).0);
                        worst = worst.min(dot(&mine, &theirs));
                    }
                }
            }
        }
        worst
    }

    // -- changing --------------------------------------------------------------------------

    fn star_add(&mut self, v: usize, t: usize) {
        let s = &mut self.star[v];
        if let Err(at) = s.binary_search(&t) {
            s.insert(at, t);
        }
    }

    fn star_del(&mut self, v: usize, t: usize) {
        let s = &mut self.star[v];
        if let Ok(at) = s.binary_search(&t) {
            s.remove(at);
        }
    }

    fn replace(&mut self, t: usize, corners: [usize; 3]) {
        for v in self.tri[t] {
            self.star_del(v, t);
        }
        self.tri[t] = corners;
        for v in corners {
            self.star_add(v, t);
        }
    }

    fn new_node(&mut self, at: V3) -> usize {
        self.p.push(at);
        self.star.push(Vec::new());
        self.along.push(None);
        self.corner.push(false);
        self.p.len() - 1
    }

    fn split(&mut self) -> PyResult<()> {
        for _ in 0..60 {
            let (edges, length) = self.edges_by_length();
            let mut rows: Vec<usize> = (0..edges.len()).filter(|&i| length[i] > LONG * self.size).collect();
            if rows.is_empty() {
                return Ok(());
            }
            self.in_time(true)?;
            rows.sort_by(|&a, &b| length[b].total_cmp(&length[a]));
            for (n, &r) in rows.iter().enumerate() {
                if n % 256 == 0 {
                    self.in_time(false)?;
                }
                let (u, v) = edges[r];
                // an edge beside a longer one waits: splitting it first makes slivers
                let pair = self.beside(u, v);
                let mine = self.length(u, v);
                let waits = pair.iter().any(|&t| {
                    self.tri[t].iter().any(|&w| {
                        w != u && w != v && [u, v].iter().any(|&x| self.length(w, x) > mine * (1.0 + 1e-9))
                    })
                });
                if waits {
                    continue;
                }
                self.split_edge(u, v, &pair);
            }
        }
        Ok(())
    }

    fn split_edge(&mut self, u: usize, v: usize, pair: &[usize]) {
        let m = self.new_node(mid(&self.p[u], &self.p[v]));
        for &t in pair {
            let old = self.tri[t];
            self.replace(t, old.map(|w| if w == v { m } else { w }));
            let new = old.map(|w| if w == u { m } else { w });
            let id = self.tri.len();
            self.tri.push(new);
            self.alive.push(true);
            self.count += 1;
            let pt = self.patch[t];
            self.patch.push(pt);
            for w in new {
                self.star_add(w, id);
            }
        }
        if let Some(k) = self.line.remove(&key(u, v)) {
            self.line.insert(key(u, m), k);
            self.line.insert(key(m, v), k);
            self.along[m] = Some(vec![u, v]);
            for w in self.along[u].as_mut().unwrap().iter_mut() {
                if *w == v {
                    *w = m;
                }
            }
            for w in self.along[v].as_mut().unwrap().iter_mut() {
                if *w == u {
                    *w = m;
                }
            }
        }
    }

    fn collapse(&mut self) -> PyResult<()> {
        let (edges, length) = self.edges_by_length();
        let mut rows: Vec<usize> = (0..edges.len()).filter(|&i| length[i] < SHORT * self.size).collect();
        rows.sort_by(|&a, &b| length[a].total_cmp(&length[b]));
        for (n, &r) in rows.iter().enumerate() {
            if n % 256 == 0 {
                self.in_time(n == 0)?;
            }
            let (u, v) = edges[r];
            if self.star[u].is_empty()
                || self.star[v].is_empty()
                || inter(&self.star[u], &self.star[v]).len() != 2
                || self.length(u, v) >= SHORT * self.size
            {
                continue;
            }
            for (gone, kept) in [(u, v), (v, u)] {
                if self.collapse_into(gone, kept) {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Take node `gone` out by pulling it into `kept`, if the surface bears it.
    fn collapse_into(&mut self, gone: usize, kept: usize) -> bool {
        if self.corner[gone] {
            return false;
        }
        let on_line = self.along[gone].is_some();
        if on_line && !self.line.contains_key(&key(gone, kept)) {
            return false;
        }
        let pair = inter(&self.star[gone], &self.star[kept]);
        if inter(&self.others(gone), &self.others(kept)).len() != 2 || self.count <= 4 {
            return false;
        }
        let mut spot = self.p[kept];
        let mut at_kept = true;
        if !on_line && self.along[kept].is_none() {
            spot = mid(&self.p[gone], &spot);
            at_kept = false;
        }
        let changed: Vec<usize> = if at_kept {
            self.star[gone].iter().copied().filter(|t| !pair.contains(t)).collect()
        } else {
            let mut c: Vec<usize> =
                self.star[gone].iter().copied().filter(|t| !self.star[kept].contains(t)).collect();
            c.extend(self.star[kept].iter().copied().filter(|t| !self.star[gone].contains(t)));
            c
        };
        let mut normal: Normals = Vec::with_capacity(changed.len());
        let (mut before, mut after) = (1.0f64, 1.0f64);
        for &t in &changed {
            let old = self.tri[t];
            let (was, shape) = self.unit_of(t);
            let pt = |w: usize| if w == gone || w == kept { spot } else { self.p[w] };
            let (now, new) = unit(&pt(old[0]), &pt(old[1]), &pt(old[2]));
            for w in old {
                if w != gone && w != kept && dist(&spot, &self.p[w]) > LONG * self.size {
                    return false;
                }
            }
            if dot(&was, &now) < TURN {
                return false;
            }
            normal.push((t, now));
            before = before.min(shape);
            after = after.min(new);
        }
        if after < 0.3 && after < before {
            return false;
        }
        let mut third = usize::MAX;
        if on_line {
            // the line must not be cut short: a ring keeps its shape
            let Some(&th) = self.along[gone].as_ref().unwrap().iter().find(|&&w| w != kept) else {
                return false;
            };
            third = th;
            let ahead: Vec<usize> =
                self.along[kept].as_ref().unwrap().iter().copied().filter(|&w| w != gone).collect();
            if ahead.contains(&third) || self.line.contains_key(&key(third, kept)) {
                return false;
            }
            if !self.corner[kept] && !self.bends_little(third, kept, &ahead) {
                return false;
            }
            let beyond: Vec<usize> =
                self.along[third].as_ref().unwrap().iter().copied().filter(|&w| w != gone).collect();
            if !self.corner[third] && !self.bends_little(kept, third, &beyond) {
                return false;
            }
        }

        let mut both = changed.clone();
        both.extend(pair.iter().copied());
        let worst = self.turns(&both, &Vec::new());
        let saved: Vec<(usize, [usize; 3])> = self.star[gone].iter().map(|&t| (t, self.tri[t])).collect();
        let here = self.p[kept];
        for &t in &pair {
            for w in self.tri[t] {
                self.star_del(w, t);
            }
            self.alive[t] = false;
            self.count -= 1;
        }
        for t in self.star[gone].clone() {
            self.replace(t, self.tri[t].map(|w| if w == gone { kept } else { w }));
        }
        self.p[kept] = spot;
        let mut lines = None;
        if on_line {
            let k = self.line.remove(&key(gone, kept)).unwrap();
            self.line.remove(&key(gone, third));
            self.line.insert(key(kept, third), k);
            let ag = self.along[gone].take().unwrap();
            let ak = self.along[kept].clone().unwrap();
            let at = self.along[third].clone().unwrap();
            lines = Some((k, ag, ak, at));
            for w in self.along[kept].as_mut().unwrap().iter_mut() {
                if *w == gone {
                    *w = third;
                }
            }
            for w in self.along[third].as_mut().unwrap().iter_mut() {
                if *w == gone {
                    *w = kept;
                }
            }
        }
        if self.turns(&changed, &normal) >= TURN.min(worst - 1e-9) {
            return true;
        }
        // no: put everything back
        self.p[kept] = here;
        for (t, corners) in saved {
            if self.alive[t] {
                self.replace(t, corners);
            } else {
                self.tri[t] = corners;
                self.alive[t] = true;
                self.count += 1;
                for w in corners {
                    self.star_add(w, t);
                }
            }
        }
        if let Some((k, ag, ak, at)) = lines {
            self.along[gone] = Some(ag);
            self.along[kept] = Some(ak);
            self.along[third] = Some(at);
            self.line.remove(&key(kept, third));
            self.line.insert(key(gone, kept), k);
            self.line.insert(key(gone, third), k);
        }
        false
    }

    /// Whether a feature line coming from `a` runs on over `m` without a sharp turn.
    fn bends_little(&self, a: usize, m: usize, ahead: &[usize]) -> bool {
        for &b in ahead {
            let u = sub(&self.p[m], &self.p[a]);
            let v = sub(&self.p[b], &self.p[m]);
            if dot(&u, &v) < TURN * (dot(&u, &u) * dot(&v, &v)).sqrt() {
                return false;
            }
        }
        true
    }

    fn flip(&mut self) -> PyResult<()> {
        for _ in 0..3 {
            self.in_time(true)?;
            let mut count = 0;
            let mut near: FxSet<usize> = FxSet::default(); // nodes of triangles flipped just now
            let (edges, better) = self.flips()?;
            for (n, (&(u, v), &b)) in edges.iter().zip(better.iter()).enumerate() {
                if n % 1024 == 0 {
                    self.in_time(false)?;
                }
                if !b && !(near.contains(&u) && near.contains(&v)) {
                    continue;
                }
                if !self.line.contains_key(&key(u, v)) {
                    let around = self.others_beside(u, v);
                    if self.flip_edge(u, v) {
                        near.insert(u);
                        near.insert(v);
                        near.extend(around);
                        count += 1;
                    }
                }
            }
            if count == 0 {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Every edge, and whether a flip raises the smallest angle beside it.
    fn flips(&self) -> PyResult<(Vec<(usize, usize)>, Vec<bool>)> {
        let open = || PyValueError::new_err("the surface is not closed: every edge needs two triangles");
        let mut e: Vec<(usize, usize, usize)> = Vec::with_capacity(self.count * 3);
        for t in self.ids() {
            let c = self.tri[t];
            for (a, b) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])] {
                let (a, b) = key(a, b);
                e.push((a, b, t));
            }
        }
        e.sort_unstable();
        if e.len() % 2 != 0 {
            return Err(open());
        }
        let mut edges: Vec<(usize, usize)> = Vec::with_capacity(e.len() / 2);
        let mut better = Vec::with_capacity(e.len() / 2);
        for pair in e.chunks(2) {
            let (u, v, one) = pair[0];
            let (u2, v2, two) = pair[1];
            if (u, v) != (u2, v2) || edges.last() == Some(&(u, v)) {
                return Err(open());
            }
            let a = *self.tri[one].iter().find(|&&w| w != u && w != v).unwrap();
            let b = *self.tri[two].iter().find(|&&w| w != u && w != v).unwrap();
            let (pu, pv, pa, pb) = (&self.p[u], &self.p[v], &self.p[a], &self.p[b]);
            let now = least_cos(least_cos(1.0, pu, pv, pa), pu, pv, pb);
            let then = least_cos(least_cos(1.0, pu, pa, pb), pv, pa, pb);
            edges.push((u, v));
            better.push(then > now);
        }
        Ok((edges, better))
    }

    fn flip_edge(&mut self, u: usize, v: usize) -> bool {
        let pair = self.beside(u, v);
        if pair.len() != 2 {
            return false;
        }
        let (mut s, mut t) = (pair[0], pair[1]);
        let k = self.tri[s].iter().position(|&w| w == u).unwrap();
        if self.tri[s][(k + 1) % 3] != v {
            std::mem::swap(&mut s, &mut t); // s runs u -> v, t the other way
        }
        let a = *self.tri[s].iter().find(|&&w| w != u && w != v).unwrap();
        let b = *self.tri[t].iter().find(|&&w| w != u && w != v).unwrap();
        if a == b || inter_any(&self.star[a], &self.star[b]) {
            return false;
        }
        let (pu, pv, pa, pb) = (self.p[u], self.p[v], self.p[a], self.p[b]);
        let flipped = least_cos(least_cos(1.0, &pu, &pb, &pa), &pb, &pv, &pa);
        let now = least_cos(least_cos(1.0, &pu, &pv, &pa), &pv, &pu, &pb);
        if flipped <= now + 1e-6 {
            return false;
        }
        let (n1, _) = unit(&pu, &pv, &pa);
        let (n2, _) = unit(&pv, &pu, &pb);
        let (m1, q1) = unit(&pu, &pb, &pa);
        let (m2, q2) = unit(&pb, &pv, &pa);
        let limit = TURN.min(dot(&n1, &n2));
        if q1.min(q2) <= 0.0 || dot(&m1, &m2) < limit {
            return false;
        }
        let low = [(&m1, &n1), (&m1, &n2), (&m2, &n1), (&m2, &n2)]
            .iter()
            .map(|(m, n)| dot(m, n))
            .fold(f64::INFINITY, f64::min);
        if low < limit {
            return false;
        }
        let normal: Normals = vec![(s, m1), (t, m2)];
        let pair = [s, t];
        let before = self.turns(&pair, &Vec::new());
        let old = (self.tri[s], self.tri[t]);
        self.replace(s, [u, b, a]);
        self.replace(t, [b, v, a]);
        if self.turns(&pair, &normal) < TURN.min(before - 1e-9) {
            self.replace(s, old.0);
            self.replace(t, old.1);
            return false;
        }
        true
    }

    fn smooth(&mut self, shake: f64) -> PyResult<()> {
        self.in_time(true)?;
        let n = self.p.len();
        let mut midp = vec![[0.0; 3]; n];
        let mut weight = vec![0.0; n];
        let mut up = vec![[0.0; 3]; n];
        let mut patch_of = vec![usize::MAX; n];
        for t in self.ids() {
            let (a, b, c) = self.corners(t);
            let nm = cross(&sub(&b, &a), &sub(&c, &a));
            let area = dot(&nm, &nm).sqrt();
            let cen = centroid(&a, &b, &c);
            for v in self.tri[t] {
                for k in 0..3 {
                    midp[v][k] += area * cen[k];
                    up[v][k] += nm[k];
                }
                weight[v] += area;
                patch_of[v] = self.patch[t];
            }
        }
        for v in 0..n {
            let l = dot(&up[v], &up[v]).sqrt().max(1e-300);
            for k in 0..3 {
                up[v][k] /= l;
            }
            if self.along[v].is_some() {
                patch_of[v] = usize::MAX; // on a line: moved along it, not over its patch
            }
        }
        let mut goal = self.p.clone();
        let mut noise: Vec<V3> = vec![[0.0; 3]; n];
        for x in noise.iter_mut() {
            for c in x.iter_mut() {
                *c = (-shake + 2.0 * shake * self.rng.next()) * self.size;
            }
        }
        let mut by_patch: Vec<Vec<usize>> = vec![Vec::new(); self.refs.len()];
        for v in 0..n {
            if patch_of[v] < by_patch.len() && weight[v] > 0.0 {
                by_patch[patch_of[v]].push(v);
            }
        }
        for (k, rows) in by_patch.iter().enumerate() {
            for (i, &v) in rows.iter().enumerate() {
                if i % 1024 == 0 {
                    self.in_time(false)?;
                }
                let p = self.p[v];
                let mut mv = [0.0; 3];
                for c in 0..3 {
                    mv[c] = midp[v][c] / weight[v] + noise[v][c] - p[c];
                }
                let d = dot(&mv, &up[v]);
                for c in 0..3 {
                    mv[c] -= d * up[v][c];
                }
                let target = [p[0] + mv[0], p[1] + mv[1], p[2] + mv[2]];
                goal[v] = self.back(k, &target, &up[v]);
            }
        }
        // nodes on feature lines move along them
        let mut lines: FxMap<usize, Vec<usize>> = FxMap::default();
        for v in 0..n {
            if let Some(beside) = &self.along[v] {
                if !self.corner[v] && !self.star[v].is_empty() {
                    lines.entry(self.line[&key(v, beside[0])]).or_default().push(v);
                }
            }
        }
        let mut keys: Vec<usize> = lines.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            let seg = &self.ref_line[k];
            for &v in &lines[&k] {
                let al = self.along[v].as_ref().unwrap();
                let m = mid(&self.p[al[0]], &self.p[al[1]]);
                let want = [m[0] + noise[v][0], m[1] + noise[v][1], m[2] + noise[v][2]];
                let mut best = (f64::INFINITY, want);
                for (s, e) in seg {
                    let f = on_segment(&want, s, e);
                    let d = sub(&f, &want);
                    let far = dot(&d, &d);
                    if far < best.0 {
                        best = (far, f);
                    }
                }
                goal[v] = best.1;
            }
        }
        for v in 0..n {
            if goal[v] != self.p[v] {
                if v % 1024 == 0 {
                    self.in_time(false)?;
                }
                self.move_node(v, goal[v]);
            }
        }
        Ok(())
    }

    /// `p` onto the triangles of patch `k`: the closest foot on one that faces the way `up`
    /// does, so that a node does not jump through a thin wall.
    fn back(&self, k: usize, p: &V3, up: &V3) -> V3 {
        let r = &self.refs[k];
        let near = r.tree.nearest(p, 16.min(r.corners.len()));
        let mut best: Option<(bool, f64, V3)> = None;
        for i in near {
            let [a, b, c] = &r.corners[i];
            let f = feet(p, a, b, c);
            let d = sub(&f, p);
            let far = dot(&d, &d);
            let away = dot(&r.normal[i], up) < 0.3;
            if best.as_ref().is_none_or(|b| (away, far) < (b.0, b.1)) {
                best = Some((away, far, f));
            }
        }
        best.map_or(*p, |b| b.2)
    }

    /// Move a node to `goal`, or half way, unless a triangle folds or gets worse.
    fn move_node(&mut self, v: usize, goal: V3) {
        let star = self.star[v].clone();
        let here = self.p[v];
        let old: Vec<(V3, f64)> = star.iter().map(|&t| self.unit_of(t)).collect();
        let least = if old.is_empty() { 0.0 } else { old.iter().map(|x| x.1).fold(f64::INFINITY, f64::min) };
        let mut worst: Option<f64> = None;
        let mut spot = goal;
        for part in 0..2 {
            if part == 1 {
                if self.along[v].is_some() {
                    return; // half way is off a bent line
                }
                spot = mid(&here, &spot);
            }
            let mut normal: Normals = Vec::with_capacity(star.len());
            let mut good = true;
            for (i, &t) in star.iter().enumerate() {
                let c = self.tri[t];
                let pt = |w: usize| if w == v { spot } else { self.p[w] };
                let (n, q) = unit(&pt(c[0]), &pt(c[1]), &pt(c[2]));
                if dot(&n, &old[i].0) < TURN || q < least.min(0.5) {
                    good = false;
                    break;
                }
                normal.push((t, n));
            }
            if !good {
                continue;
            }
            let w = *worst.get_or_insert_with(|| self.turns(&star, &Vec::new()));
            self.p[v] = spot;
            if self.turns(&star, &normal) >= TURN.min(w - 1e-9) {
                return;
            }
            self.p[v] = here;
        }
    }

    /// Keep the surface as it is now: what the nodes are put back onto.
    fn take_reference(&mut self) {
        let ids = self.ids();
        let npatch = ids.iter().map(|&t| self.patch[t]).max().map_or(0, |m| m + 1);
        let mut cen: Vec<Vec<V3>> = vec![Vec::new(); npatch];
        let mut cor: Vec<Vec<[V3; 3]>> = vec![Vec::new(); npatch];
        let mut nor: Vec<Vec<V3>> = vec![Vec::new(); npatch];
        for &t in &ids {
            let (a, b, c) = self.corners(t);
            let k = self.patch[t];
            let nm = cross(&sub(&b, &a), &sub(&c, &a));
            let l = dot(&nm, &nm).sqrt().max(1e-300);
            cen[k].push(centroid(&a, &b, &c));
            cor[k].push([a, b, c]);
            nor[k].push([nm[0] / l, nm[1] / l, nm[2] / l]);
        }
        self.refs = cen
            .into_iter()
            .zip(cor)
            .zip(nor)
            .map(|((c, x), n)| RefPatch { tree: Tree::new(c), corners: x, normal: n })
            .collect();
        let nl = self.line.values().copied().max().map_or(0, |m| m + 1);
        self.ref_line = vec![Vec::new(); nl];
        let mut es: Vec<((usize, usize), usize)> = self.line.iter().map(|(&e, &k)| (e, k)).collect();
        es.sort_unstable();
        for ((u, v), k) in es {
            self.ref_line[k].push((self.p[u], self.p[v]));
        }
    }
}

/// Remesh a closed triangle surface. `points` `(n, 3)`, `tri` `(m, 3)` outward; the features come
/// from Python: `patch` `(m,)` the smooth patch of each triangle, `line` `(k, 3)` the feature
/// edges `(u, v, line number)`, `corner` `(n,)` flags, `along_nodes` / `along_off` / `along_adj`
/// (CSR) the neighbours of each node on a feature line, in order. `tick()` is called about every
/// 0.1 s and returns true when the time is up (it may raise to cancel; the run then raises
/// `TimeoutError`). Returns `(points, tri)` of the new surface.
#[pyfunction]
#[pyo3(signature = (points, tri, patch, line, corner, along_nodes, along_off, along_adj, tick, *, size, rounds))]
#[allow(clippy::too_many_arguments)]
pub fn remesh_surface<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    tri: PyReadonlyArray2<'py, i64>,
    patch: PyReadonlyArray1<'py, i64>,
    line: PyReadonlyArray2<'py, i64>,
    corner: PyReadonlyArray1<'py, bool>,
    along_nodes: PyReadonlyArray1<'py, i64>,
    along_off: PyReadonlyArray1<'py, i64>,
    along_adj: PyReadonlyArray1<'py, i64>,
    tick: Py<PyAny>,
    size: f64,
    rounds: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>)> {
    let bad = |what: &str| PyValueError::new_err(format!("remesh_surface: bad {what}"));
    let pv = points.as_array();
    if pv.ncols() != 3 || pv.iter().any(|x| !x.is_finite()) {
        return Err(bad("points"));
    }
    let n = pv.nrows();
    let p: Vec<V3> = (0..n).map(|i| [pv[[i, 0]], pv[[i, 1]], pv[[i, 2]]]).collect();
    let tv = tri.as_array();
    if tv.ncols() != 3 || tv.iter().any(|&x| x < 0 || x as u64 >= n as u64) {
        return Err(bad("triangles"));
    }
    let tr: Vec<[usize; 3]> =
        (0..tv.nrows()).map(|i| [tv[[i, 0]] as usize, tv[[i, 1]] as usize, tv[[i, 2]] as usize]).collect();
    let m = tr.len();
    let patch: Vec<usize> = patch.as_array().iter().map(|&x| x.max(0) as usize).collect();
    let corner: Vec<bool> = corner.as_array().to_vec();
    if patch.len() != m || corner.len() != n {
        return Err(bad("patch or corner length"));
    }
    let lv = line.as_array();
    if lv.ncols() != 3 || lv.iter().any(|&x| x < 0) || lv.column(0).iter().chain(lv.column(1).iter()).any(|&x| x as usize >= n) {
        return Err(bad("line"));
    }
    let mut lines: FxMap<(usize, usize), usize> = FxMap::default();
    for i in 0..lv.nrows() {
        lines.insert(key(lv[[i, 0]] as usize, lv[[i, 1]] as usize), lv[[i, 2]] as usize);
    }
    let mut along: Vec<Option<Vec<usize>>> = vec![None; n];
    let (an, ao, aa) = (along_nodes.as_array(), along_off.as_array(), along_adj.as_array());
    if ao.len() != an.len() + 1 || ao.iter().any(|&x| x < 0 || x as usize > aa.len()) || aa.iter().any(|&x| x < 0 || x as usize >= n) {
        return Err(bad("along"));
    }
    for (i, &v) in an.iter().enumerate() {
        if v < 0 || v as usize >= n || ao[i] > ao[i + 1] {
            return Err(bad("along"));
        }
        along[v as usize] = Some(aa.iter().skip(ao[i] as usize).take((ao[i + 1] - ao[i]) as usize).map(|&x| x as usize).collect());
    }
    let mut star: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (t, c) in tr.iter().enumerate() {
        for &v in c {
            star[v].push(t);
        }
    }
    let (pts, tris) = py.detach(move || -> PyResult<(Vec<V3>, Vec<[usize; 3]>)> {
        let mut r = Remesher {
            size,
            p,
            tri: tr,
            alive: vec![true; m],
            count: m,
            star,
            patch,
            line: lines,
            along,
            corner,
            refs: Vec::new(),
            ref_line: Vec::new(),
            rng: Rng(20261211),
            tick,
            last: Instant::now(),
        };
        r.split()?; // flat pieces of the given surface: still exactly it
        r.take_reference();
        for k in 0..rounds {
            r.split()?;
            r.collapse()?;
            r.flip()?;
            r.smooth(if k < rounds / 2 { SHAKE.0 } else { SHAKE.1 })?;
        }
        r.flip()?;
        // the nodes still in use, numbered anew in their order
        let ids = r.ids();
        let mut used: Vec<usize> = ids.iter().flat_map(|&t| r.tri[t]).collect();
        used.sort_unstable();
        used.dedup();
        let mut map = vec![usize::MAX; r.p.len()];
        for (i, &v) in used.iter().enumerate() {
            map[v] = i;
        }
        let pts = used.iter().map(|&v| r.p[v]).collect();
        let tris = ids.iter().map(|&t| r.tri[t].map(|v| map[v])).collect();
        Ok((pts, tris))
    })?;
    let (np, nt) = (pts.len(), tris.len());
    let flat: Vec<f64> = pts.iter().flat_map(|p| p.iter().copied()).collect();
    let tflat: Vec<i64> = tris.iter().flat_map(|t| t.iter().map(|&v| v as i64)).collect();
    Ok((flat.into_pyarray(py).reshape([np, 3])?, tflat.into_pyarray(py).reshape([nt, 3])?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(remesh_surface, m)?)
}
