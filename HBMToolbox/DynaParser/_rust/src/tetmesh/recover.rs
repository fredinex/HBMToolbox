//! Boundary recovery of the tet mesher (stage 2 of the Rust port): everything of
//! `Tools/tetmesh/recover.py` after the Delaunay start -- loading and repairing the start mesh,
//! recovering the missing hull triangles by cavity re-tetrahedralization, classifying the tets.
//! The Python module is the reference; this follows it function by function. Entry point:
//! [`recover_tets`].

use super::mesh::{key, FxMap, FxSet, Key, EDGES, INWARD};
use super::predicates::{orient, P3};
use super::recover_geom::{improper, Tri};
use super::{points_of, rows_of};
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

type Tet = [usize; 4];

/// How many layers of neighbouring tets a hole may be enlarged by before a point is inserted.
const LAYERS: usize = 2;

fn canon(a: usize, b: usize, c: usize) -> Key {
    if a <= b && a <= c {
        [a, b, c]
    } else if b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    }
}

fn canon_t(f: &Tri) -> Key {
    canon(f[0], f[1], f[2])
}

fn rev(f: &Tri) -> Tri {
    [f[2], f[1], f[0]]
}

fn inward(t: &Tet) -> [Tri; 4] {
    [0, 1, 2, 3].map(|i| {
        let [a, b, c] = INWARD[i];
        [t[a], t[b], t[c]]
    })
}

/// The order in which CPython iterates a `set` of small non-negative ints built by adding
/// `ids` one after the other (open addressing with linear probes, grown fourfold when
/// three fifths full): the table slot order. `ids` must be distinct.
fn py_set_order(ids: &[usize]) -> Vec<usize> {
    fn put(table: &mut [Option<usize>], mask: usize, h: usize) {
        let mut i = h & mask;
        let mut perturb = h;
        loop {
            let probes = if i + 9 <= mask { 9 } else { 0 };
            for j in 0..=probes {
                if table[i + j].is_none() {
                    table[i + j] = Some(h);
                    return;
                }
            }
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & mask;
        }
    }
    let mut mask = 7usize;
    let mut table: Vec<Option<usize>> = vec![None; 8];
    let mut used = 0usize;
    for &k in ids {
        put(&mut table, mask, k);
        used += 1;
        if used * 5 >= mask * 3 {
            let want = if used > 50_000 { used * 2 } else { used * 4 };
            let mut size = 8usize;
            while size <= want {
                size <<= 1;
            }
            let old = std::mem::replace(&mut table, vec![None; size]);
            mask = size - 1;
            for h in old.into_iter().flatten() {
                put(&mut table, mask, h);
            }
        }
    }
    table.into_iter().flatten().collect()
}

fn skey(f: &Tri) -> Key {
    key(f[0], f[1], f[2])
}

// ---------------------------------------------------------------------------------------
// failures and the clock
// ---------------------------------------------------------------------------------------

pub enum Fail {
    /// A filler cannot advance its front (caught by the caller of the filler).
    Stuck(String),
    /// The time allowed is over.
    Time,
    /// A [`RecoveryError`](Tools/tetmesh/recover.py): the reason and the hull triangles left open.
    Error(String, Vec<usize>),
    /// An exception of the caller's `tick` (a cancel): passed on.
    Py(PyErr),
}

impl From<PyErr> for Fail {
    fn from(e: PyErr) -> Fail {
        Fail::Py(e)
    }
}

type R<T> = Result<T, Fail>;

fn err<T>(reason: &str) -> R<T> {
    Err(Fail::Error(reason.to_string(), Vec::new()))
}

/// Calls the caller's `tick` at most every `PERIOD` seconds; true means "time is up".
struct Clock {
    tick: Py<PyAny>,
    last: Option<Instant>,
    over: bool,
}

const PERIOD: f64 = 0.1;

impl Clock {
    fn over(&mut self) -> PyResult<bool> {
        if self.over {
            return Ok(true);
        }
        if let Some(t) = self.last {
            if t.elapsed().as_secs_f64() < PERIOD {
                return Ok(false);
            }
        }
        self.last = Some(Instant::now());
        let r = Python::attach(|py| {
            let o = self.tick.call0(py)?;
            o.is_truthy(py)
        })?;
        self.over = r;
        Ok(r)
    }
}

// ---------------------------------------------------------------------------------------
// the mesh under construction
// ---------------------------------------------------------------------------------------

/// A uniform grid over the tets' bounding boxes, to find the tets near a triangle without
/// scanning all of them. Tets spanning many cells (the ones to the far box) sit in `big`.
struct Grid {
    lo: P3,
    inv: [f64; 3],
    dims: [usize; 3],
    cells: Vec<Vec<u32>>,
    big: Vec<u32>,
}

const BIG_CELLS: usize = 64;

impl Grid {
    fn new(pts: &[P3], n: usize, expect: usize) -> Grid {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &pts[..n.min(pts.len())] {
            for m in 0..3 {
                lo[m] = lo[m].min(p[m]);
                hi[m] = hi[m].max(p[m]);
            }
        }
        if n == 0 {
            lo = [0.0; 3];
            hi = [1.0; 3];
        }
        let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let longest = ext.iter().cloned().fold(0.0, f64::max).max(1e-300);
        let want = (expect / 2).max(1) as f64;
        // cell edge such that about `want` cells cover the box (flat boxes: thin in that axis)
        let vol: f64 = ext.iter().map(|e| e.max(longest * 1e-3)).product();
        let mut cell = (vol / want).cbrt().max(longest * 1e-6);
        let mut dims = [1usize; 3];
        for _ in 0..40 {
            for m in 0..3 {
                dims[m] = ((ext[m] / cell).ceil() as usize).max(1);
            }
            if dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) <= 4_000_000 {
                break;
            }
            cell *= 1.5;
        }
        let total = dims[0] * dims[1] * dims[2];
        Grid {
            lo,
            inv: [1.0 / cell, 1.0 / cell, 1.0 / cell],
            dims,
            cells: vec![Vec::new(); total],
            big: Vec::new(),
        }
    }

    fn range(&self, lo: &P3, hi: &P3) -> ([usize; 3], [usize; 3]) {
        let mut a = [0usize; 3];
        let mut b = [0usize; 3];
        for m in 0..3 {
            let f = |x: f64| -> usize {
                let c = ((x - self.lo[m]) * self.inv[m]).floor();
                if !(c > 0.0) {
                    0
                } else {
                    (c as usize).min(self.dims[m] - 1)
                }
            };
            a[m] = f(lo[m]);
            b[m] = f(hi[m]);
        }
        (a, b)
    }

    fn insert(&mut self, id: usize, lo: &P3, hi: &P3) {
        let (a, b) = self.range(lo, hi);
        let n = (b[0] - a[0] + 1) * (b[1] - a[1] + 1) * (b[2] - a[2] + 1);
        if n > BIG_CELLS {
            self.big.push(id as u32);
            return;
        }
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    self.cells[(z * self.dims[1] + y) * self.dims[0] + x].push(id as u32);
                }
            }
        }
    }
}

pub struct Mesh {
    pub pts: Vec<P3>,
    tets: Vec<Tet>,
    alive: Vec<bool>,
    count: usize,
    faces: FxMap<Key, Vec<usize>>,
    vtets: Vec<Vec<usize>>,
    grid: Grid,
    stamp: Vec<u32>,
    stamp_n: u32,
}

impl Mesh {
    fn new(pts: Vec<P3>, n_grid: usize, expect: usize) -> Mesh {
        let grid = Grid::new(&pts, n_grid, expect);
        let vt = vec![Vec::new(); pts.len()];
        Mesh {
            pts,
            tets: Vec::new(),
            alive: Vec::new(),
            count: 0,
            faces: FxMap::default(),
            vtets: vt,
            grid,
            stamp: Vec::new(),
            stamp_n: 0,
        }
    }

    fn tet_box(&self, t: &Tet) -> (P3, P3) {
        let mut lo = self.pts[t[0]];
        let mut hi = lo;
        for &v in &t[1..] {
            for m in 0..3 {
                lo[m] = lo[m].min(self.pts[v][m]);
                hi[m] = hi[m].max(self.pts[v][m]);
            }
        }
        (lo, hi)
    }

    fn add(&mut self, t: Tet) -> usize {
        let tid = self.tets.len();
        self.tets.push(t);
        self.alive.push(true);
        self.count += 1;
        self.stamp.push(0);
        for f in inward(&t) {
            self.faces.entry(skey(&f)).or_default().push(tid);
        }
        for &v in &t {
            if v >= self.vtets.len() {
                self.vtets.resize(v + 1, Vec::new());
            }
            self.vtets[v].push(tid);
        }
        let (lo, hi) = self.tet_box(&t);
        self.grid.insert(tid, &lo, &hi);
        tid
    }

    fn remove(&mut self, tid: usize) {
        let t = self.tets[tid];
        self.alive[tid] = false;
        self.count -= 1;
        for f in inward(&t) {
            let k = skey(&f);
            let l = self.faces.get_mut(&k).unwrap();
            if let Some(p) = l.iter().position(|&x| x == tid) {
                l.swap_remove(p);
            }
            if l.is_empty() {
                self.faces.remove(&k);
            }
        }
        for &v in &t {
            let l = &mut self.vtets[v];
            if let Some(p) = l.iter().position(|&x| x == tid) {
                l.swap_remove(p);
            }
        }
    }

    fn alive_ids(&self) -> Vec<usize> {
        (0..self.tets.len()).filter(|&t| self.alive[t]).collect()
    }

    fn add_point(&mut self, p: P3) -> usize {
        self.pts.push(p);
        self.pts.len() - 1
    }

    /// Ids of the tets whose bounding box meets the box `lo .. hi`.
    fn bbox_tets(&mut self, lo: &P3, hi: &P3) -> Vec<usize> {
        self.stamp_n += 1;
        let sn = self.stamp_n;
        let (a, b) = self.grid.range(lo, hi);
        let mut cand: Vec<u32> = Vec::new();
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    cand.extend_from_slice(&self.grid.cells[(z * self.grid.dims[1] + y) * self.grid.dims[0] + x]);
                }
            }
        }
        cand.extend_from_slice(&self.grid.big);
        let mut out = Vec::new();
        for id in cand {
            let id = id as usize;
            if !self.alive[id] || self.stamp[id] == sn {
                continue;
            }
            self.stamp[id] = sn;
            let (tl, th) = self.tet_box(&self.tets[id]);
            if (0..3).all(|m| tl[m] <= hi[m] && th[m] >= lo[m]) {
                out.push(id);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------
// the cavity fill
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Small,
    Last,
    Rand(u64),
}

struct Arrays {
    keys: Vec<Key>,
    lo: Vec<P3>,
    hi: Vec<P3>,
    verts: Vec<usize>,
}

fn sub(a: &P3, b: &P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: &P3, b: &P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: &P3, b: &P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

struct Filler {
    mode: Mode,
    rng: u64,
    seq: FxMap<Key, u64>,
    counter: u64,
    front: FxMap<Key, i32>,
    /// When a key entered the front (the order a dictionary would list them in).
    entered: FxMap<Key, u64>,
    steiner: bool,
    stuck: FxSet<Key>,
    tets: Vec<Tet>,
}

type Checked = (Vec<Key>, Vec<Tri>);

impl Filler {
    fn new(faces: &[Tri], steiner: bool, mode: Mode) -> Filler {
        let mut f = Filler {
            mode,
            rng: match mode {
                Mode::Rand(s) => s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                _ => 1,
            },
            seq: FxMap::default(),
            counter: 0,
            front: FxMap::default(),
            entered: FxMap::default(),
            steiner,
            stuck: FxSet::default(),
            tets: Vec::new(),
        };
        for fc in faces {
            let k = canon_t(fc);
            f.enter(k);
            f.stamp(k);
        }
        f
    }

    fn enter(&mut self, k: Key) {
        let c = self.front.entry(k).or_insert(0);
        if *c == 0 {
            self.counter += 1;
            self.entered.insert(k, self.counter);
        }
        *c += 1;
    }

    fn stamp(&mut self, k: Key) {
        self.counter += 1;
        self.seq.insert(k, self.counter);
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn arrays(&self, pts: &[P3]) -> Arrays {
        let mut keys: Vec<Key> = self.front.iter().filter(|(_, &c)| c > 0).map(|(k, _)| *k).collect();
        keys.sort_by_key(|k| self.entered[k]);
        let mut lo = Vec::with_capacity(keys.len());
        let mut hi = Vec::with_capacity(keys.len());
        let mut verts: Vec<usize> = Vec::with_capacity(keys.len() * 3);
        for k in &keys {
            let mut l = pts[k[0]];
            let mut h = l;
            for &v in &k[1..] {
                for m in 0..3 {
                    l[m] = l[m].min(pts[v][m]);
                    h[m] = h[m].max(pts[v][m]);
                }
            }
            lo.push(l);
            hi.push(h);
            verts.extend_from_slice(k);
        }
        verts.sort_unstable();
        verts.dedup();
        Arrays { keys, lo, hi, verts }
    }

    fn dec(&mut self, k: &Key) {
        let c = self.front.get_mut(k).unwrap();
        *c -= 1;
        if *c == 0 {
            self.front.remove(k);
            self.entered.remove(k);
        }
    }

    /// Vertices on the positive side of `face`, the Delaunay-like first.
    fn candidates(&self, pts: &[P3], face: &Key, verts: &[usize]) -> Vec<usize> {
        let [x, y, z] = *face;
        let mut cand: Vec<usize> = verts
            .iter()
            .cloned()
            .filter(|&v| orient(&pts[x], &pts[y], &pts[z], &pts[v]) > 0)
            .collect();
        if cand.is_empty() {
            return cand;
        }
        let x0 = pts[x];
        let a = sub(&pts[y], &x0);
        let b = sub(&pts[z], &x0);
        let axb = cross(&a, &b);
        let (aa, bb, nn) = (dot(&a, &a), dot(&b, &b), dot(&axb, &axb));
        let nrm = nn.sqrt();
        let mut h: Vec<f64> = cand
            .iter()
            .map(|&v| {
                let c = sub(&pts[v], &x0);
                let det = dot(&c, &axb);
                let num = aa * dot(&cross(&b, &c), &axb) + bb * dot(&cross(&c, &a), &axb) + dot(&c, &c) * nn;
                let r = num / (2.0 * det * nrm);
                if r.is_finite() {
                    r
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let mut idx: Vec<usize> = (0..cand.len()).collect();
        idx.sort_by(|&p, &q| h[p].partial_cmp(&h[q]).unwrap());
        h.clear();
        cand = idx.iter().map(|&i| cand[i]).collect();
        cand
    }

    /// The new front bookkeeping for the tet `face + w`, or `None`.
    fn check(&self, pts: &[P3], face: &Key, w: usize, arr: &Arrays) -> Option<Checked> {
        let [x, y, z] = *face;
        if w == x || w == y || w == z || orient(&pts[x], &pts[y], &pts[z], &pts[w]) <= 0 {
            return None;
        }
        let tet = [x, y, z, w];
        let inw = inward(&tet);
        for &v in &arr.verts {
            if tet.contains(&v) {
                continue;
            }
            if inw.iter().all(|f| orient(&pts[f[0]], &pts[f[1]], &pts[f[2]], &pts[v]) >= 0) {
                return None;
            }
        }
        let mut consumed = Vec::new();
        let mut added: Vec<Tri> = Vec::new();
        for f in &inw[1..] {
            let k = canon_t(f);
            if self.front.get(&k).copied().unwrap_or(0) > 0 {
                consumed.push(k);
                continue;
            }
            if self.front.get(&canon_t(&rev(f))).copied().unwrap_or(0) > 0 {
                return None;
            }
            added.push(rev(f));
        }
        for tri in &added {
            let mut l = pts[tri[0]];
            let mut h = l;
            for &v in &tri[1..] {
                for m in 0..3 {
                    l[m] = l[m].min(pts[v][m]);
                    h[m] = h[m].max(pts[v][m]);
                }
            }
            for i in 0..arr.keys.len() {
                if (0..3).all(|m| arr.lo[i][m] <= h[m] && arr.hi[i][m] >= l[m]) && improper(pts, tri, &arr.keys[i]) {
                    return None;
                }
            }
        }
        Some((consumed, added))
    }

    fn commit(&mut self, face: &Key, w: usize, ck: Checked) {
        self.dec(face);
        for k in &ck.0 {
            self.dec(k);
        }
        for t in &ck.1 {
            let k = canon_t(t);
            self.enter(k);
            self.stamp(k);
        }
        self.tets.push([face[0], face[1], face[2], w]);
    }

    fn run(&mut self, rec: &mut Recovery) -> R<Vec<Tet>> {
        let limit = 50 * self.front.len() + 2000;
        let mut steps = 0usize;
        while !self.front.is_empty() {
            steps += 1;
            if steps > limit {
                return Err(Fail::Stuck("no convergence while filling a cavity".into()));
            }
            let arr = self.arrays(&rec.mesh.pts);
            let pts = &rec.mesh.pts;
            let area: Vec<f64> = arr
                .keys
                .iter()
                .map(|k| {
                    let c = cross(&sub(&pts[k[1]], &pts[k[0]]), &sub(&pts[k[2]], &pts[k[0]]));
                    dot(&c, &c).sqrt()
                })
                .collect();
            let mut order: Vec<usize> = (0..arr.keys.len()).collect();
            match self.mode {
                Mode::Small => order.sort_by(|&p, &q| area[p].partial_cmp(&area[q]).unwrap()),
                Mode::Last => {
                    let s = |i: usize| self.seq.get(&arr.keys[i]).copied().unwrap_or(0);
                    order.sort_by(|&p, &q| s(q).cmp(&s(p)));
                }
                Mode::Rand(_) => {
                    for i in (1..order.len()).rev() {
                        let j = (self.next_rand() % (i as u64 + 1)) as usize;
                        order.swap(i, j);
                    }
                }
            }
            // faces that found no tet are tried again only when the others are done
            let fresh: Vec<usize> = order.iter().cloned().filter(|&i| !self.stuck.contains(&arr.keys[i])).collect();
            let retry: Vec<usize> = order.iter().cloned().filter(|&i| self.stuck.contains(&arr.keys[i])).collect();
            let mut done = false;
            'groups: for group in [&fresh, &retry] {
                for &i in group.iter() {
                    rec.in_time()?;
                    let face = arr.keys[i];
                    for w in self.candidates(&rec.mesh.pts, &face, &arr.verts) {
                        if let Some(ck) = self.check(&rec.mesh.pts, &face, w, &arr) {
                            self.commit(&face, w, ck);
                            self.stuck.remove(&face);
                            done = true;
                            break 'groups;
                        }
                    }
                    self.stuck.insert(face);
                }
            }
            if !done {
                self.insert_steiner(rec, &arr, &order)?;
                self.stuck.clear();
            }
        }
        Ok(std::mem::take(&mut self.tets))
    }

    /// No front vertex serves any face: add an interior point that does.
    fn insert_steiner(&mut self, rec: &mut Recovery, arr: &Arrays, order: &[usize]) -> R<()> {
        if !self.steiner {
            return Err(Fail::Stuck("no valid tet for the front and no Steiner point allowed".into()));
        }
        let mut centre = [0.0; 3];
        for &v in &arr.verts {
            for m in 0..3 {
                centre[m] += rec.mesh.pts[v][m];
            }
        }
        for m in 0..3 {
            centre[m] /= arr.verts.len() as f64;
        }
        let mut budget_hit = false;
        for &i in order {
            let face = arr.keys[i];
            let f = [rec.mesh.pts[face[0]], rec.mesh.pts[face[1]], rec.mesh.pts[face[2]]];
            let fc = [
                (f[0][0] + f[1][0] + f[2][0]) / 3.0,
                (f[0][1] + f[1][1] + f[2][1]) / 3.0,
                (f[0][2] + f[1][2] + f[2][2]) / 3.0,
            ];
            let mut n = cross(&sub(&f[1], &f[0]), &sub(&f[2], &f[0]));
            let nl = dot(&n, &n).sqrt();
            for m in 0..3 {
                n[m] /= nl;
            }
            let len = |a: &P3, b: &P3| {
                let d = sub(a, b);
                dot(&d, &d).sqrt()
            };
            let h = (len(&f[0], &f[1]) + len(&f[1], &f[2]) + len(&f[2], &f[0])) / 3.0;
            let off = |s: f64| [fc[0] + s * h * n[0], fc[1] + s * h * n[1], fc[2] + s * h * n[2]];
            let spots = [
                centre,
                [0.5 * (centre[0] + fc[0]), 0.5 * (centre[1] + fc[1]), 0.5 * (centre[2] + fc[2])],
                off(0.8),
                off(0.4),
                off(1.6),
            ];
            for p in spots {
                let w = rec.mesh.add_point(p);
                let pts = &rec.mesh.pts;
                let side = orient(&pts[face[0]], &pts[face[1]], &pts[face[2]], &pts[w]) > 0;
                let res = if side { self.check(pts, &face, w, arr) } else { None };
                let Some(ck) = res else {
                    rec.mesh.pts.pop();
                    continue;
                };
                let inside = rec.is_inside(&p);
                if !rec.steiner_allowed(inside) {
                    budget_hit = true;
                    rec.mesh.pts.pop();
                    continue;
                }
                rec.steiner_added(inside);
                self.commit(&face, w, ck);
                return Ok(());
            }
        }
        if budget_hit {
            return Err(Fail::Stuck("the Steiner point budget is exhausted".into()));
        }
        Err(Fail::Stuck("no interior point found that serves a front face".into()))
    }
}

// ---------------------------------------------------------------------------------------
// the recovery driver
// ---------------------------------------------------------------------------------------

pub struct Recovery {
    pub mesh: Mesh,
    tri: Vec<Tri>,
    hull_keys: FxSet<Key>,
    n: usize,
    first_box: usize,
    max_steiner: Option<i64>,
    steiner_inside: i64,
    steiner_outside: i64,
    stats: BTreeMap<&'static str, i64>,
    last_reason: String,
    clock: Clock,
}

impl Recovery {
    fn is_box(&self, v: usize) -> bool {
        v >= self.first_box && v < self.first_box + 8
    }

    fn in_time(&mut self) -> R<()> {
        if self.clock.over()? {
            return Err(Fail::Time);
        }
        Ok(())
    }

    fn stat(&mut self, name: &'static str, by: i64) {
        *self.stats.entry(name).or_insert(0) += by;
    }

    /// Is the point inside the hull? Crossing parity of a fixed skew ray.
    fn is_inside(&self, p: &P3) -> bool {
        let l = (0.3713f64 * 0.3713 + 0.5241 * 0.5241 + 0.7655 * 0.7655).sqrt();
        let d = [0.3713 / l, 0.5241 / l, 0.7655 / l];
        let pts = &self.mesh.pts;
        let mut hits = 0usize;
        for t in &self.tri {
            let (a, b, c) = (&pts[t[0]], &pts[t[1]], &pts[t[2]]);
            let (e1, e2) = (sub(b, a), sub(c, a));
            let pv = cross(&d, &e2);
            let det = dot(&e1, &pv);
            let inv = 1.0 / det;
            let tv = sub(p, a);
            let u = dot(&tv, &pv) * inv;
            let qv = cross(&tv, &e1);
            let v = dot(&qv, &d) * inv;
            let tt = dot(&e2, &qv) * inv;
            if det.abs() > 1e-14 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && tt > 0.0 {
                hits += 1;
            }
        }
        hits % 2 == 1
    }

    fn steiner_allowed(&self, inside: bool) -> bool {
        if inside {
            self.max_steiner.map_or(true, |m| self.steiner_inside < m)
        } else {
            self.steiner_outside < 10 * self.n as i64 + 100
        }
    }

    fn steiner_added(&mut self, inside: bool) {
        if inside {
            self.steiner_inside += 1;
        } else {
            self.steiner_outside += 1;
        }
        self.stat("steiner_inserted", 1);
    }

    // -- start ---------------------------------------------------------------------------

    /// Orient the Qhull tets; tets of volume zero get their sense from neighbours.
    fn load(&mut self, simp: &[[usize; 4]]) -> R<()> {
        let mut tets: Vec<Tet> = simp.to_vec();
        let mut flat: Vec<usize> = Vec::new();
        for (i, t) in tets.iter_mut().enumerate() {
            if i % 4096 == 0 {
                self.in_time()?;
            }
            let p = &self.mesh.pts;
            let s = orient(&p[t[0]], &p[t[1]], &p[t[2]], &p[t[3]]);
            if s < 0 {
                t.swap(2, 3);
            } else if s == 0 {
                flat.push(i);
            }
        }
        self.stats.insert("flat_start", flat.len() as i64);
        if !flat.is_empty() {
            Self::orient_flat(&mut tets, &flat)?;
        }
        for (i, t) in tets.iter().enumerate() {
            if i % 4096 == 0 {
                self.in_time()?;
            }
            self.mesh.add(*t);
        }
        self.check_closed()?;
        self.repair_flat()
    }

    /// Give every zero-volume tet the sense that glues to its neighbours.
    fn orient_flat(tets: &mut [Tet], flat: &[usize]) -> R<()> {
        let mut owner: FxMap<Key, Vec<usize>> = FxMap::default();
        for (i, t) in tets.iter().enumerate() {
            for f in inward(t) {
                owner.entry(skey(&f)).or_default().push(i);
            }
        }
        let mut todo: FxSet<usize> = flat.iter().cloned().collect();
        let mut queue: Vec<usize> = (0..tets.len()).filter(|i| !todo.contains(i)).collect();
        while !queue.is_empty() && !todo.is_empty() {
            let i = queue.pop().unwrap();
            for f in inward(&tets[i]) {
                for &j in owner.get(&skey(&f)).unwrap() {
                    if !todo.contains(&j) {
                        continue;
                    }
                    // the neighbour must walk this face the other way round
                    let want = canon(f[2], f[1], f[0]);
                    let has = |t: &Tet| inward(t).iter().any(|g| canon_t(g) == want);
                    if !has(&tets[j]) {
                        tets[j].swap(2, 3);
                        if !has(&tets[j]) {
                            return err("Delaunay start is not a consistent complex");
                        }
                    }
                    todo.remove(&j);
                    queue.push(j);
                }
            }
        }
        if !todo.is_empty() {
            return err("Delaunay start has zero-volume tets without neighbours");
        }
        Ok(())
    }

    fn check_closed(&self) -> R<()> {
        let mut oriented: FxMap<Key, i32> = FxMap::default();
        for tid in self.mesh.alive_ids() {
            for f in inward(&self.mesh.tets[tid]) {
                *oriented.entry(canon_t(&f)).or_insert(0) += 1;
            }
        }
        for (k, &c) in &oriented {
            let r = canon(k[2], k[1], k[0]);
            if oriented.get(&r).copied().unwrap_or(0) != c && !k.iter().all(|&v| self.is_box(v)) {
                return err("Delaunay start has a face without a partner");
            }
        }
        Ok(())
    }

    fn is_flat(&self, tid: usize) -> bool {
        let t = &self.mesh.tets[tid];
        let p = &self.mesh.pts;
        orient(&p[t[0]], &p[t[1]], &p[t[2]], &p[t[3]]) == 0
    }

    /// Replace every zero-volume tet by re-filling the tets around an edge of it.
    fn repair_flat(&mut self) -> R<()> {
        let mut flat: BTreeSet<usize> = self.mesh.alive_ids().into_iter().filter(|&t| self.is_flat(t)).collect();
        let limit = 10 * self.mesh.count + 10;
        for _ in 0..limit {
            self.in_time()?;
            let Some(&tid) = flat.iter().next() else {
                return Ok(());
            };
            let t = self.mesh.tets[tid];
            let mut edges: Vec<(usize, usize, usize)> = EDGES
                .iter()
                .map(|&(i, j)| {
                    let (u, v) = (t[i].min(t[j]), t[i].max(t[j]));
                    (u, v, self.ring(u, v).len())
                })
                .collect();
            edges.sort_by_key(|e| e.2);
            let mut fixed = false;
            for (u, v, _) in edges {
                let ring = self.ring(u, v);
                if let Some(new) = self.refill(ring, Vec::new(), false)? {
                    self.stat("flat_repaired", 1);
                    flat.retain(|&x| self.mesh.alive[x]);
                    for id in new {
                        if self.is_flat(id) {
                            flat.insert(id);
                        }
                    }
                    fixed = true;
                    break;
                }
            }
            if !fixed {
                return err("could not remove a zero-volume tet of the start mesh");
            }
        }
        err("zero-volume tets of the start mesh keep coming back")
    }

    fn ring(&self, u: usize, v: usize) -> Vec<usize> {
        let a: FxSet<usize> = self.mesh.vtets[u].iter().cloned().collect();
        let mut r: Vec<usize> = self.mesh.vtets[v].iter().cloned().filter(|t| a.contains(t)).collect();
        r.sort_unstable();
        r
    }

    // -- cavities ------------------------------------------------------------------------

    /// Delete the tets `removed` and fill the hole with `extra_front` inside. `None` (and the
    /// mesh untouched) if the hole cannot be filled; else the ids of the new tets.
    fn refill(&mut self, mut removed: Vec<usize>, extra: Vec<Tri>, steiner: bool) -> R<Option<Vec<usize>>> {
        removed.sort_unstable();
        removed.dedup();
        // the order Python iterates `set(sorted(removed))` in: it decides the order of the
        // front, hence which of several equally good fills is found
        removed = py_set_order(&removed);
        let mut count: FxMap<Key, i32> = FxMap::default();
        for &tid in &removed {
            for f in inward(&self.mesh.tets[tid]) {
                *count.entry(skey(&f)).or_insert(0) += 1;
            }
        }
        let mut front: Vec<Tri> = Vec::new();
        for &tid in &removed {
            for f in inward(&self.mesh.tets[tid]) {
                let k = skey(&f);
                let c = count[&k];
                // c == 2 on a recovered hull triangle: it stays a face of the filling, once
                // from each side
                if c == 1 || (c == 2 && self.hull_keys.contains(&k)) {
                    front.push(f);
                }
            }
        }
        front.extend(extra);
        let npts = self.mesh.pts.len();
        let counters = (self.steiner_inside, self.steiner_outside);
        let plans: Vec<(Mode, bool)> = if steiner {
            vec![(Mode::Small, true)]
        } else {
            vec![(Mode::Small, false), (Mode::Last, false), (Mode::Rand(1), false)]
        };
        let mut new: Option<Vec<Tet>> = None;
        for (mode, allow) in plans {
            let mut filler = Filler::new(&front, allow, mode);
            match filler.run(self) {
                Ok(t) => {
                    new = Some(t);
                    break;
                }
                Err(Fail::Stuck(reason)) => {
                    self.mesh.pts.truncate(npts);
                    self.last_reason = reason;
                    self.steiner_inside = counters.0;
                    self.steiner_outside = counters.1;
                }
                Err(e) => return Err(e),
            }
        }
        let Some(new) = new else {
            return Ok(None);
        };
        for &tid in &removed {
            self.mesh.remove(tid);
        }
        Ok(Some(new.into_iter().map(|t| self.mesh.add(t)).collect()))
    }

    fn missing(&self) -> Vec<usize> {
        (0..self.tri.len()).filter(|&i| !self.mesh.faces.contains_key(&skey(&self.tri[i]))).collect()
    }

    /// Ids of the tets that must go for the triangle `t` to become a face.
    fn hit(&mut self, t: &Tri) -> R<FxSet<usize>> {
        self.in_time()?;
        let p = [self.mesh.pts[t[0]], self.mesh.pts[t[1]], self.mesh.pts[t[2]]];
        let mut lo = p[0];
        let mut hi = p[0];
        for q in &p[1..] {
            for m in 0..3 {
                lo[m] = lo[m].min(q[m]);
                hi[m] = hi[m].max(q[m]);
            }
        }
        let cand = self.mesh.bbox_tets(&lo, &hi);
        Ok(cand
            .into_iter()
            .filter(|&tid| inward(&self.mesh.tets[tid]).iter().any(|f| improper(&self.mesh.pts, f, t)))
            .collect())
    }

    /// `tets` plus the tets around them, `layers` times over.
    fn grow(&self, tets: &FxSet<usize>, layers: usize) -> Vec<usize> {
        let mut out: FxSet<usize> = tets.clone();
        for _ in 0..layers {
            let mut cur: Vec<usize> = out.iter().cloned().collect();
            cur.sort_unstable();
            for tid in cur {
                for f in inward(&self.mesh.tets[tid]) {
                    out.extend(self.mesh.faces[&skey(&f)].iter().cloned());
                }
            }
        }
        let mut v: Vec<usize> = out.into_iter().collect();
        v.sort_unstable();
        v
    }

    /// Recover every missing hull triangle, interfering ones together.
    fn recover(&mut self) -> R<()> {
        let todo = self.missing();
        self.stats.insert("missing_start", todo.len() as i64);
        for i in todo {
            let t = self.tri[i];
            if self.mesh.faces.contains_key(&skey(&t)) {
                continue;
            }
            let mut hit = self.hit(&t)?;
            if hit.is_empty() {
                return Err(Fail::Error("missing triangle crosses no tet".into(), vec![i]));
            }
            let mut group = vec![i];
            loop {
                let mut grown = false;
                for j in self.missing() {
                    if group.contains(&j) {
                        continue;
                    }
                    let tj = self.tri[j];
                    let hj = self.hit(&tj)?;
                    if hj.iter().any(|x| hit.contains(x)) {
                        hit.extend(hj);
                        group.push(j);
                        grown = true;
                    }
                }
                if !grown {
                    break;
                }
            }
            self.stat("cavities", 1);
            self.stat("cavity_tets", hit.len() as i64);
            let gm = self.stats.entry("group_max").or_insert(0);
            *gm = (*gm).max(group.len() as i64);

            let both = |rows: &[usize], tri: &[Tri]| -> Vec<Tri> {
                rows.iter().flat_map(|&r| [tri[r], rev(&tri[r])]).collect()
            };
            let single = if group.len() > 1 { self.hit(&t)? } else { hit.clone() };
            let mut attempts: Vec<(Vec<usize>, &FxSet<usize>, usize, bool)> = vec![(group.clone(), &hit, 0, false)];
            if group.len() > 1 {
                attempts.push((vec![i], &single, 0, false));
            }
            for k in 1..=LAYERS {
                attempts.push((group.clone(), &hit, k, false));
            }
            attempts.push((group.clone(), &hit, 0, true));
            let mut ok = false;
            for (rows, tets, layers, steiner) in attempts {
                let region = self.grow(tets, layers);
                let extra = both(&rows, &self.tri);
                if self.refill(region, extra, steiner)?.is_some() {
                    if layers > 0 {
                        self.stat("grown", 1);
                    }
                    ok = true;
                    break;
                }
            }
            if !ok {
                let open = self.missing();
                return Err(Fail::Error(
                    format!("hull triangle {i} could not be recovered: {}", self.last_reason),
                    open,
                ));
            }
        }
        Ok(())
    }

    // -- classification ------------------------------------------------------------------

    /// The tets inside the hull: those reached from no box point without crossing a hull face.
    fn classify(&self) -> Vec<Tet> {
        let mesh = &self.mesh;
        let mut outside = vec![false; mesh.tets.len()];
        let mut queue: Vec<usize> = Vec::new();
        for tid in mesh.alive_ids() {
            if mesh.tets[tid].iter().any(|&v| self.is_box(v)) {
                outside[tid] = true;
                queue.push(tid);
            }
        }
        while let Some(tid) = queue.pop() {
            for f in inward(&mesh.tets[tid]) {
                let k = skey(&f);
                if self.hull_keys.contains(&k) {
                    continue;
                }
                for &other in &mesh.faces[&k] {
                    if !outside[other] {
                        outside[other] = true;
                        queue.push(other);
                    }
                }
            }
        }
        mesh.alive_ids().into_iter().filter(|&t| !outside[t]).map(|t| mesh.tets[t]).collect()
    }
}

// ---------------------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------------------

/// Recover the hull triangles in a Delaunay start mesh. `points` are the hull points, the
/// seeds and the eight box points (`first_box` is the index of the first of those), `simplices`
/// the start tets, `tri` the hull triangles (indices into the first `n_hull` points).
///
/// Returns `(status, points, tets, stats, steiner_outside, reason, rows)`: `status` is `"ok"`
/// (then `points` holds all points including the added ones and `tets` the tets inside the
/// hull), `"error"` (`reason` and the open hull triangle `rows`, as a `RecoveryError`) or
/// `"time"`. `tick()` is called about every 0.1 s and returns true when the time is up (it may
/// raise to cancel).
#[pyfunction]
#[pyo3(signature = (points, n_hull, first_box, simplices, tri, tick, *, max_steiner))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn recover_tets<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    n_hull: usize,
    first_box: usize,
    simplices: PyReadonlyArray2<'py, i64>,
    tri: PyReadonlyArray2<'py, i64>,
    tick: Py<PyAny>,
    max_steiner: Option<i64>,
) -> PyResult<(String, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyDict>, i64, String, Vec<i64>)> {
    let pts = points_of(&points, "points")?;
    if n_hull > pts.len() || first_box + 8 > pts.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("hull or box points outside the points"));
    }
    let simp: Vec<[usize; 4]> = rows_of(&simplices, pts.len(), "simplices")?;
    let tr: Vec<[usize; 3]> = rows_of(&tri, n_hull, "hull triangles")?;
    let total = pts.len();
    let out = py.detach(move || -> (Recovery, R<()>) {
        let mesh = Mesh::new(pts, first_box.min(total), simp.len());
        let hull_keys: FxSet<Key> = tr.iter().map(skey).collect();
        let mut rec = Recovery {
            mesh,
            tri: tr,
            hull_keys,
            n: n_hull,
            first_box,
            max_steiner,
            steiner_inside: 0,
            steiner_outside: 0,
            stats: BTreeMap::new(),
            last_reason: String::new(),
            clock: Clock { tick, last: None, over: false },
        };
        rec.stats.insert("tets_start", simp.len() as i64);
        let r = rec.load(&simp).and_then(|_| rec.recover());
        (rec, r)
    });
    let (rec, res) = out;
    let stats = PyDict::new(py);
    for (k, v) in &rec.stats {
        stats.set_item(*k, *v)?;
    }
    let empty = |py: Python<'py>| -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>)> {
        Ok((Vec::<f64>::new().into_pyarray(py).reshape([0, 3])?, Vec::<i64>::new().into_pyarray(py).reshape([0, 4])?))
    };
    match res {
        Ok(()) => {
            let inside = rec.classify();
            let n = rec.mesh.pts.len();
            let flat: Vec<f64> = rec.mesh.pts.iter().flat_map(|p| p.iter().cloned()).collect();
            let tflat: Vec<i64> = inside.iter().flat_map(|t| t.iter().map(|&v| v as i64)).collect();
            let m = inside.len();
            Ok((
                "ok".into(),
                flat.into_pyarray(py).reshape([n, 3])?,
                tflat.into_pyarray(py).reshape([m, 4])?,
                stats,
                rec.steiner_outside,
                String::new(),
                Vec::new(),
            ))
        }
        Err(Fail::Py(e)) => Err(e),
        Err(Fail::Time) => {
            let (a, b) = empty(py)?;
            Ok(("time".into(), a, b, stats, rec.steiner_outside, String::new(), Vec::new()))
        }
        Err(Fail::Error(reason, rows)) => {
            let (a, b) = empty(py)?;
            Ok(("error".into(), a, b, stats, rec.steiner_outside, reason, rows.into_iter().map(|r| r as i64).collect()))
        }
        Err(Fail::Stuck(reason)) => {
            let (a, b) = empty(py)?;
            Ok(("error".into(), a, b, stats, rec.steiner_outside, reason, Vec::new()))
        }
    }
}

