//! The hexahedral mesher's smoothing (`_Smoother` of `Tools/gridmesh.py`): sweeps over the nodes
//! in groups that share no cell, and the shaping of the outer quads.
//!
//! The nodes of a group are independent of each other (each one reads the positions of its
//! neighbours and its own, and no two share a cell or a quad), so they are worked on in
//! parallel in fixed contiguous parts and written back in order: the result does not depend on
//! the number of threads.

use super::quality::quality;
use super::surface::{add, cross, dot, finite, norm, scale, sub, Surface, V3};
use pyo3::prelude::*;
use std::sync::Arc;
use std::time::Instant;

pub const TARGET_JACOBIAN: f64 = 0.3;
pub const FLOOR: f64 = 0.25;
const OFF: f64 = 0.05;
/// Nodes worked on between two looks at the clock.
const CHUNK: usize = 4096;
/// Fewest nodes in a part worth a thread of its own.
const PART: usize = 256;
const PERIOD: f64 = 0.1;

/// Calls the caller's `tick()` at most every `PERIOD` seconds; what it raises ends the run.
pub struct Clock {
    tick: Py<PyAny>,
    last: Option<Instant>,
}

impl Clock {
    pub fn new(tick: Py<PyAny>) -> Clock {
        Clock { tick, last: None }
    }

    pub fn check(&mut self) -> PyResult<()> {
        if let Some(t) = self.last {
            if t.elapsed().as_secs_f64() < PERIOD {
                return Ok(());
            }
        }
        self.last = Some(Instant::now());
        Python::attach(|py| self.tick.call0(py).map(|_| ()))
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8)
}

/// `f` of every item, in the order of the items.
fn par_map<T: Send, F: Fn(usize) -> T + Sync>(items: &[usize], f: F) -> Vec<T> {
    let parts = (items.len() / PART).min(threads());
    if parts <= 1 {
        return items.iter().map(|&i| f(i)).collect();
    }
    let size = items.len().div_ceil(parts);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(size)
            .map(|part| s.spawn(move || part.iter().map(|&i| f(i)).collect::<Vec<T>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("smoothing thread")).collect()
    })
}

struct Csr {
    off: Vec<usize>,
    idx: Vec<u32>,
}

impl Csr {
    /// Both directions of every pair, each row ascending.
    fn symmetric(n: usize, pairs: &[[usize; 2]]) -> Csr {
        let mut count = vec![0usize; n + 1];
        for p in pairs {
            count[p[0] + 1] += 1;
            count[p[1] + 1] += 1;
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut idx = vec![0u32; count[n]];
        for p in pairs {
            idx[fill[p[0]]] = p[1] as u32;
            fill[p[0]] += 1;
            idx[fill[p[1]]] = p[0] as u32;
            fill[p[1]] += 1;
        }
        for i in 0..n {
            idx[count[i]..count[i + 1]].sort_unstable();
        }
        Csr { off: count, idx }
    }

    fn row(&self, i: usize) -> &[u32] {
        &self.idx[self.off[i]..self.off[i + 1]]
    }
}

pub struct Smoother {
    n: usize,
    cells: Vec<[usize; 8]>,
    kind: Vec<u8>,
    floor: Vec<f64>,
    h: Vec<f64>,
    is_surface: Vec<bool>,
    anchor: Vec<V3>,
    reach: f64,
    inc: Csr,
    adj: Csr,
    sadj: Csr,
    edges: Vec<[usize; 2]>,
    groups: Vec<Vec<usize>>,
    /// Per group: its inner nodes with neighbours, its surface nodes with surface neighbours.
    lap: Vec<(Vec<usize>, Vec<usize>)>,
    surf: Arc<Surface>,
}

struct Quads {
    q: Vec<[usize; 4]>,
    /// Per node the (quad, corner) it is in.
    inc: Vec<Vec<(u32, u8)>>,
}

impl Smoother {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        surf: Arc<Surface>, cells: Vec<[usize; 8]>, kind: Vec<u8>, cell_h: Vec<f64>, h: Vec<f64>,
        is_surface: Vec<bool>, anchor: Vec<V3>, reach: f64, edges: Vec<[usize; 2]>,
        sedge: Vec<[usize; 2]>, groups: Vec<Vec<usize>>,
    ) -> Smoother {
        let n = h.len();
        // incident cells of every node, a cell once per node, ascending
        let mut count = vec![0usize; n + 1];
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(cells.len() * 8);
        for (c, cell) in cells.iter().enumerate() {
            for &v in cell {
                pairs.push((v as u32, c as u32));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        for &(v, _) in &pairs {
            count[v as usize + 1] += 1;
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let inc = Csr { off: count, idx: pairs.iter().map(|p| p.1).collect() };
        let adj = Csr::symmetric(n, &edges);
        let sadj = Csr::symmetric(n, &sedge);
        let lap = groups
            .iter()
            .map(|g| {
                let inner = g.iter().copied().filter(|&v| !is_surface[v] && !adj.row(v).is_empty());
                let surf = g.iter().copied().filter(|&v| is_surface[v] && !sadj.row(v).is_empty());
                (inner.collect(), surf.collect())
            })
            .collect();
        let floor = cell_h.iter().map(|c| FLOOR * c).collect();
        Smoother { n, cells, kind, floor, h, is_surface, anchor, reach, inc, adj, sadj, edges,
                   groups, lap, surf }
    }

    pub fn nodes(&self) -> usize {
        self.n
    }

    // --- quality of the cells round a node --------------------------------------------------
    /// (smallest scaled Jacobian, mean) over the cells of `v`, with `trial` for its place.
    fn scores(&self, pts: &[V3], v: usize, trial: Option<V3>) -> (f64, f64) {
        let mut low = f64::INFINITY;
        let mut sum = 0.0;
        let mut count = 0usize;
        for &c in self.inc.row(v) {
            let c = c as usize;
            let mut co = [[0.0; 3]; 8];
            for (k, &w) in self.cells[c].iter().enumerate() {
                co[k] = match trial {
                    Some(t) if w == v => t,
                    _ => pts[w],
                };
            }
            let sj = quality(&co, self.kind[c], self.floor[c]);
            low = low.min(sj);
            sum += sj;
            count += 1;
        }
        (low, if count > 0 { sum / count as f64 } else { 0.0 })
    }

    /// (smallest, mean) scaled Jacobian of all cells.
    fn cell_jacobians(&self, pts: &[V3]) -> (f64, f64) {
        let mut low = f64::INFINITY;
        let mut sum = 0.0;
        for (c, cell) in self.cells.iter().enumerate() {
            let mut co = [[0.0; 3]; 8];
            for k in 0..8 {
                co[k] = pts[cell[k]];
            }
            let sj = quality(&co, self.kind[c], 0.0);
            low = low.min(sj);
            sum += sj;
        }
        (low, sum / self.cells.len().max(1) as f64)
    }

    /// Mean length of the edges at every node.
    fn lengths(&self, pts: &[V3]) -> Vec<f64> {
        let mut total = vec![0.0; self.n];
        let mut count = vec![0u32; self.n];
        for e in &self.edges {
            let l = norm(sub(pts[e[0]], pts[e[1]]));
            total[e[0]] += l;
            total[e[1]] += l;
            count[e[0]] += 1;
            count[e[1]] += 1;
        }
        (0..self.n).map(|i| total[i] / count[i].max(1) as f64).collect()
    }

    fn mean_of(pts: &[V3], row: &[u32]) -> V3 {
        let mut s = [0.0; 3];
        for &w in row {
            s = add(s, pts[w as usize]);
        }
        scale(s, 1.0 / row.len() as f64)
    }

    // --- moves ------------------------------------------------------------------------------
    /// Trial positions of node `v` (at `x`), in the order of the Python version.
    fn candidates(&self, x: V3, surface: bool, lap: V3, length: f64) -> Vec<V3> {
        let mut out: Vec<V3> = [1.0, 0.5, 0.2].iter().map(|&w| add(x, scale(sub(lap, x), w))).collect();
        let dirs: [V3; 6] = if surface {
            let (_, tri, _) = self.surf.nearest(x);
            let n = self.surf.normals[tri];
            let mut ax = 0;
            for k in 1..3 {
                if n[k].abs() < n[ax].abs() {
                    ax = k;
                }
            }
            let mut e = [0.0; 3];
            e[ax] = 1.0;
            let t1 = cross(n, e);
            let t1 = scale(t1, 1.0 / norm(t1));
            let t2 = cross(n, t1);
            [t1, scale(t1, -1.0), t2, scale(t2, -1.0), [f64::NAN; 3], [f64::NAN; 3]]
        } else {
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
             [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        };
        let used = if surface { 4 } else { 6 };
        for frac in [0.25, 0.08] {
            for d in &dirs[..used] {
                out.push(add(x, scale(*d, frac * length)));
            }
        }
        if surface {
            for c in out.iter_mut() {
                if finite(*c) {
                    *c = self.surf.nearest(*c).0;
                }
            }
        }
        out
    }

    /// The place node `v` goes to in a sweep (its own when it stays).
    fn improve(&self, pts: &[V3], v: usize, surface: bool, optimise: bool, target: f64,
               length: f64) -> V3 {
        let x = pts[v];
        let (base_low, base_mean) = self.scores(pts, v, None);
        if optimise && !(base_low < target) {
            return x;
        }
        let row = if surface { self.sadj.row(v) } else { self.adj.row(v) };
        let mut lap = Self::mean_of(pts, row);
        if surface {
            lap = self.surf.nearest(lap).0;
        }
        let cands = if optimise {
            self.candidates(x, surface, lap, length)
        } else {
            let c = add(x, scale(sub(lap, x), 0.8));
            vec![if surface { self.surf.nearest(c).0 } else { c }]
        };
        let mut best = x;
        let mut best_f = base_low + 0.05 * base_mean;
        for cand in cands {
            if !finite(cand) {
                continue;
            }
            let (low, mean) = self.scores(pts, v, Some(cand));
            let f = low + 0.05 * mean;
            let mut better = low >= base_low - 1e-12 && f > best_f + 1e-12;
            if surface {
                better &= norm(sub(cand, self.anchor[v])) <= self.reach;
            }
            if better {
                best = cand;
                best_f = f;
            }
        }
        best
    }

    fn sweep(&self, pts: &mut [V3], optimise: bool, target: f64, clock: &mut Clock) -> PyResult<()> {
        let length = self.lengths(pts);
        for (inner, surf) in &self.lap {
            for (nodes, surface) in [(inner, false), (surf, true)] {
                for chunk in nodes.chunks(CHUNK) {
                    clock.check()?;
                    let new = {
                        let p: &[V3] = pts;
                        par_map(chunk, |v| self.improve(p, v, surface, optimise, target, length[v]))
                    };
                    for (&v, x) in chunk.iter().zip(new) {
                        pts[v] = x;
                    }
                }
            }
        }
        Ok(())
    }

    /// Sweeps of smoothing at most; the smallest scaled Jacobian at the end.
    pub fn run(&self, pts: &mut [V3], sweeps: i64, laplace: Option<i64>, seconds: Option<f64>,
               clock: &mut Clock) -> PyResult<f64> {
        let start = Instant::now();
        let mut prev = f64::NEG_INFINITY;
        let mut still = 0;
        for it in 0..sweeps.max(0) {
            clock.check()?;
            if laplace.map_or(true, |l| it < l) {
                self.sweep(pts, false, TARGET_JACOBIAN, clock)?;
            }
            self.sweep(pts, true, 0.6, clock)?;
            let (low, mean) = self.cell_jacobians(pts);
            let score = low + 0.1 * mean;
            still = if score < prev + 1e-5 { still + 1 } else { 0 };
            prev = prev.max(score);
            if still >= 4 && low > TARGET_JACOBIAN {
                break;
            }
            if let Some(s) = seconds {
                if start.elapsed().as_secs_f64() > s {
                    break;
                }
            }
        }
        Ok(self.cell_jacobians(pts).0)
    }

    // --- the outer quads' own shape ---------------------------------------------------------
    fn quads_of(&self, quads: &[[usize; 4]]) -> Quads {
        let q: Vec<[usize; 4]> = quads
            .iter()
            .copied()
            .filter(|r| (0..4).all(|k| r[k] != r[(k + 1) % 4]))
            .collect();
        let mut inc = vec![Vec::new(); self.n];
        for (i, r) in q.iter().enumerate() {
            for (k, &v) in r.iter().enumerate() {
                inc[v].push((i as u32, k as u8));
            }
        }
        Quads { q, inc }
    }

    /// Worst corner mean ratio plus half the average, of the quads round `v` (with `trial`).
    fn quad_score(&self, pts: &[V3], qs: &Quads, v: usize, trial: Option<V3>) -> f64 {
        let mut worst = f64::INFINITY;
        let mut mean = 0.0;
        let list = &qs.inc[v];
        for &(q, _) in list {
            let mut p = [[0.0; 3]; 4];
            for (k, &w) in qs.q[q as usize].iter().enumerate() {
                p[k] = match trial {
                    Some(t) if w == v => t,
                    _ => pts[w],
                };
            }
            let nrm = cross(sub(p[2], p[0]), sub(p[3], p[1]));
            let nl = norm(nrm) + 1e-300;
            let nrm = scale(nrm, 1.0 / nl);
            let mut sq = [0.0; 4];
            let mut e1 = [[0.0; 3]; 4];
            let mut e2 = [[0.0; 3]; 4];
            for k in 0..4 {
                e1[k] = sub(p[(k + 1) % 4], p[k]);
                e2[k] = sub(p[(k + 3) % 4], p[k]);
                sq[k] = dot(e1[k], e1[k]);
            }
            let mut qmin = f64::INFINITY;
            let mut qsum = 0.0;
            for k in 0..4 {
                let cr = dot(cross(e1[k], e2[k]), nrm);
                let denom = sq[k] + sq[(k + 3) % 4];
                let ratio = 2.0 * cr / if denom > 0.0 { denom } else { 1.0 };
                qmin = qmin.min(ratio);
                qsum += ratio;
            }
            worst = worst.min(qmin);
            mean += qsum / 4.0;
        }
        worst + 0.5 * (mean / list.len() as f64)
    }

    /// How far the farthest centre of the quads round `v` is off the surface.
    fn quad_off(&self, pts: &[V3], qs: &Quads, v: usize, trial: Option<V3>) -> f64 {
        let mut far = 0.0f64;
        for &(q, _) in &qs.inc[v] {
            let mut c = [0.0; 3];
            for &w in &qs.q[q as usize] {
                let p = match trial {
                    Some(t) if w == v => t,
                    _ => pts[w],
                };
                c = add(c, p);
            }
            far = far.max(self.surf.nearest(scale(c, 0.25)).2);
        }
        far
    }

    fn shaped(&self, pts: &[V3], qs: &Quads, v: usize, keep: f64) -> V3 {
        let x = pts[v];
        let list = &qs.inc[v];
        let mut target = [0.0; 3];
        for &(q, k) in list {
            let r = qs.q[q as usize];
            let k = k as usize;
            let a = pts[r[(k + 1) % 4]];
            let b = pts[r[(k + 2) % 4]];
            let c = pts[r[(k + 3) % 4]];
            let diagonal = sub(c, a);
            let mut normal = cross(sub(b, x), diagonal);
            let nl = norm(normal);
            if nl > 0.0 {
                normal = scale(normal, 1.0 / nl);
            }
            let square = scale(add(add(a, c), cross(normal, diagonal)), 0.5);
            target = add(target, square);
        }
        let target = scale(target, 1.0 / list.len() as f64);
        let base_q = self.quad_score(pts, qs, v, None);
        let base_low = self.scores(pts, v, None).0;
        let base_off = self.quad_off(pts, qs, v, None).max(OFF * self.h[v]);
        let mut best = x;
        let mut best_q = base_q;
        for w in [1.0, 0.5, 0.25] {
            let cand = self.surf.nearest(add(x, scale(sub(target, x), w))).0;
            if !finite(cand) {
                continue;
            }
            let cq = self.quad_score(pts, qs, v, Some(cand));
            let off = self.quad_off(pts, qs, v, Some(cand));
            let low = self.scores(pts, v, Some(cand)).0;
            if cq > best_q + 1e-4 && low >= base_low.min(keep) && off <= base_off
                && norm(sub(cand, self.anchor[v])) <= self.reach
            {
                best = cand;
                best_q = cq;
            }
        }
        if best_q > base_q { best } else { x }
    }

    /// Even out the outer quads on the surface, `sweeps` at most.
    pub fn shape(&self, pts: &mut [V3], quads: &[[usize; 4]], sweeps: i64, keep: f64,
                 clock: &mut Clock) -> PyResult<()> {
        let qs = self.quads_of(quads);
        if qs.q.is_empty() || sweeps <= 0 {
            return Ok(());
        }
        let groups: Vec<Vec<usize>> = self
            .groups
            .iter()
            .map(|g| g.iter().copied().filter(|&v| self.is_surface[v] && !qs.inc[v].is_empty()).collect())
            .collect();
        for _ in 0..sweeps {
            let mut moved = 0;
            for g in &groups {
                for chunk in g.chunks(CHUNK) {
                    clock.check()?;
                    let new = {
                        let p: &[V3] = pts;
                        par_map(chunk, |v| self.shaped(p, &qs, v, keep))
                    };
                    for (&v, x) in chunk.iter().zip(new) {
                        if x != pts[v] {
                            moved += 1;
                        }
                        pts[v] = x;
                    }
                }
            }
            if moved == 0 {
                break;
            }
        }
        Ok(())
    }
}
