//! The refinement driver: size insertion, improvement sweeps, the compound moves
//! (port of the `_Refiner` class and `refine()` of `refine.py`).

use super::cavity::*;
use super::improve::*;
use super::mesh::{tet_info, FxMap, FxSet, Info, Mesh, Tet};
use super::predicates::{orient, P3};
use super::quality::{angles, min_angle, PAIR_EDGE};
use super::sizing::Sizing;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use std::time::Instant;

pub struct Params {
    pub max_volume: Option<f64>,
    pub limit: f64,
    pub rho_max: f64,
    pub max_points: Option<i64>,
    pub volume_factor: f64,
    pub split_floor: f64,
    pub goal: f64,
    pub cavity_levels: Vec<usize>,
    pub rounds: usize,
    pub deep_early: bool,
    /// 0: the plain order; otherwise ties and near-ties of the sweeps' order are broken by a
    /// hash of the tet id and this number (a restart after a run that got stuck).
    pub variant: u64,
}

/// Answers "is the time up?" for the caller, at most every `PERIOD` seconds.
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
        let r = Python::attach(|py| { let o = self.tick.call0(py)?; o.is_truthy(py) })?;
        self.over = r;
        Ok(r)
    }
}

pub struct Classified {
    tids: Vec<usize>,
    low: Vec<f64>,
    forced: Vec<bool>,
}

pub struct Refiner {
    pub mesh: Mesh,
    fixed: Vec<bool>,
    hull_edges: FxSet<(usize, usize)>,
    p: Params,
    size: Sizing,
    pub stats: FxMap<&'static str, i64>,
    smooth_memo: FxMap<usize, u64>,
    remesh_memo: FxSet<(usize, [u64; 4])>,
    deep: bool,
    failed: FxSet<usize>,
    pub stop: Option<&'static str>,
    clock: Clock,
    constrain: Py<PyAny>,
}

fn inward_normal(pl: &[P3], u: usize, v: usize, c: usize, d: usize) -> P3 {
    let (a, b, x, y) = (pl[u], pl[v], pl[c], pl[d]);
    let n = cross(&sub(&b, &a), &sub(&x, &a));
    let l = norm(&n);
    if l == 0.0 {
        return [0.0; 3];
    }
    let n = scl(&n, 1.0 / l);
    if dot(&n, &sub(&y, &a)) >= 0.0 {
        n
    } else {
        scl(&n, -1.0)
    }
}

struct Candidate {
    angle: f64,
    cav: Vec<usize>,
    new: Vec<Tet>,
    infos: Vec<Info>,
    p: P3,
}

fn argsort_asc(v: &[f64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..v.len()).collect();
    o.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
    o
}

impl Refiner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        points: Vec<P3>,
        tets: &[Tet],
        tri: &[[usize; 3]],
        hull_points: &[P3],
        p: Params,
        growth: f64,
        tick: Py<PyAny>,
        constrain: Py<PyAny>,
    ) -> Refiner {
        let n_input = points.len();
        let mut fixed = vec![false; n_input];
        for f in fixed.iter_mut().take(hull_points.len()) {
            *f = true;
        }
        for t in tri {
            for &v in t {
                fixed[v] = true;
            }
        }
        let mut hull_edges = FxSet::default();
        for t in tri {
            for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                hull_edges.insert((a.min(b), a.max(b)));
            }
        }
        let size = Sizing::new(hull_points, tri, growth, p.max_volume);
        let mut mesh = Mesh::new(points, tets);
        mesh.max_volume = p.max_volume.unwrap_or(f64::INFINITY);
        let mut stats = FxMap::default();
        for k in [
            "inserted", "unrefined", "edge_removals", "face_flips", "smoothed", "sweeps",
            "collapses", "cavity_tries", "cavity_inserts", "size_inserts",
        ] {
            stats.insert(k, 0);
        }
        Refiner {
            mesh,
            fixed,
            hull_edges,
            p,
            size,
            stats,
            smooth_memo: FxMap::default(),
            remesh_memo: FxSet::default(),
            deep: true,
            failed: FxSet::default(),
            stop: None,
            clock: Clock { tick, last: None, over: false },
            constrain,
        }
    }

    fn bump(&mut self, k: &'static str) {
        *self.stats.entry(k).or_insert(0) += 1;
    }

    fn inserted(&self) -> i64 {
        self.stats["inserted"]
    }

    fn budget_used(&self) -> bool {
        self.p.max_points.map_or(false, |m| self.inserted() >= m)
    }

    fn hull_edge(&self, u: usize, v: usize) -> bool {
        self.hull_edges.contains(&(u.min(v), u.max(v)))
    }

    fn interior_edges(&self, t: &Tet) -> Vec<(f64, usize, usize)> {
        let pl = &self.mesh.pl;
        let mut out = Vec::new();
        for i in 0..4 {
            for j in i + 1..4 {
                if !self.hull_edge(t[i], t[j]) {
                    out.push((norm(&sub(&pl[t[i]], &pl[t[j]])), t[i], t[j]));
                }
            }
        }
        out.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    fn badness(&self, tid: usize) -> f64 {
        let vol = self.mesh.info[tid][5];
        let b = self.p.max_volume.map_or(0.0, |m| vol / m);
        let c = mean(&self.mesh.corners(&self.mesh.tets[tid]));
        let s = self.size.at(&c);
        b.max(vol * 6.0 * 2.0f64.sqrt() / (self.p.volume_factor * s.powi(3)))
    }

    // -- insertion for size -----------------------------------------------------

    fn candidate(&mut self, how: (u8, P3, usize, usize), tid: usize, floor: f64) -> Result<Candidate, &'static str> {
        let mesh = &mut self.mesh;
        let idx = mesh.pl.len();
        let (cav, new, p);
        if how.0 == 0 {
            p = how.1;
            let Some((c, boundary)) = mesh.cavity(p, tid, 400) else {
                return Err("cavity");
            };
            new = boundary.iter().map(|f| [f[0], f[1], f[2], idx]).collect::<Vec<Tet>>();
            cav = c;
        } else {
            let Some((c, _)) = edge_ring(mesh, how.2, how.3, 40) else {
                return Err("cavity");
            };
            p = scl(&add(&mesh.pl[how.2], &mesh.pl[how.3]), 0.5);
            let mut nw = Vec::new();
            for &t in &c {
                let old = mesh.tets[t];
                nw.push(old.map(|w| if w == how.2 { idx } else { w }));
                nw.push(old.map(|w| if w == how.3 { idx } else { w }));
            }
            new = nw;
            cav = c;
        }
        mesh.add_point(p);
        let out = (|| {
            let infos: Vec<Info> = new.iter().map(|n| tet_info(&mesh.pl, n)).collect();
            let old_vol: f64 = cav.iter().map(|&c| mesh.info[c][5]).sum();
            let sum: f64 = infos.iter().map(|i| i[5]).sum();
            if infos.iter().map(|i| i[5]).fold(f64::INFINITY, f64::min) <= 0.0
                || (sum - old_vol).abs() > 1e-9 * old_vol.abs()
            {
                return Err("volume");
            }
            if how.0 == 1
                && new.iter().any(|n| {
                    let c = mesh.corners(n);
                    orient(&c[0], &c[1], &c[2], &c[3]) <= 0
                })
            {
                return Err("volume");
            }
            let angle = new.iter().map(|n| min_angle(&mesh.corners(n))).fold(f64::INFINITY, f64::min);
            let old = cav.iter().map(|&c| tet_angle(mesh, c)).fold(f64::INFINITY, f64::min);
            if angle < (0.7 * old).min(floor) {
                return Err("angle");
            }
            Ok(Candidate { angle, cav: cav.clone(), new: new.clone(), infos, p })
        })();
        mesh.drop_last_point();
        out
    }

    fn reject(&mut self, why: &str) {
        let k: &'static str = match why {
            "cavity" => "rejected_cavity",
            "volume" => "rejected_volume",
            _ => "rejected_angle",
        };
        self.bump(k);
    }

    fn insert_for(&mut self, tid: usize) -> bool {
        let t = self.mesh.tets[tid];
        let info = self.mesh.info[tid];
        let mut tries: Vec<(u8, P3, usize, usize)> = Vec::new();
        if 0.0 < info[3] && info[3] < 1e30 && info[4] <= 2.0 * self.p.rho_max {
            tries.push((0, [info[0], info[1], info[2]], 0, 0));
        }
        for (_, u, v) in self.interior_edges(&t).into_iter().take(3) {
            tries.push((1, [0.0; 3], u, v));
        }
        let floor = self.p.split_floor * self.p.limit;
        let mut best: Option<Candidate> = None;
        for how in tries {
            match self.candidate(how, tid, floor) {
                Err(why) => self.reject(why),
                Ok(c) => {
                    if best.as_ref().map_or(true, |b| c.angle > b.angle) {
                        best = Some(c);
                    }
                }
            }
        }
        let Some(b) = best else { return false };
        self.mesh.add_point(b.p);
        self.bump("inserted");
        self.bump("size_inserts");
        self.mesh.replace(&b.cav, &b.new, Some(&b.infos));
        true
    }

    fn grow(&mut self) -> PyResult<bool> {
        let mut heap: Vec<(f64, usize)> = Vec::new();
        for tid in self.mesh.alive_ids() {
            let b = self.badness(tid);
            if b > 1.0 {
                heap.push((b, tid));
            }
        }
        heap.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        let start = self.inserted();
        let mut count = 0;
        for (_, tid) in heap {
            if !self.mesh.alive[tid] || self.failed.contains(&tid) {
                continue;
            }
            if self.budget_used() {
                self.stop = Some("point_budget");
                break;
            }
            count += 1;
            if count % 64 == 0 && self.clock.over()? {
                self.stop = Some("time_limit");
                break;
            }
            if !self.insert_for(tid) {
                self.failed.insert(tid);
            }
        }
        let n = self.failed.iter().filter(|&&t| self.mesh.alive[t]).count();
        self.stats.insert("unrefined", n as i64);
        Ok(self.inserted() > start)
    }

    // -- improvement ---------------------------------------------------------------

    pub fn classify(&self) -> PyResult<Classified> {
        let tids = self.mesh.alive_ids();
        let mut low = Vec::with_capacity(tids.len());
        let mut bad_conn: Vec<i64> = Vec::new();
        let mut bad_table: Vec<f64> = Vec::new();
        let mut bad_at: Vec<usize> = Vec::new();
        for (n, &t) in tids.iter().enumerate() {
            let a = angles(&self.mesh.corners(&self.mesh.tets[t]));
            let m = a.iter().cloned().fold(f64::INFINITY, f64::min);
            low.push(m);
            if m < self.p.limit {
                bad_at.push(n);
                bad_conn.extend(self.mesh.tets[t].iter().map(|&v| v as i64));
                bad_table.extend_from_slice(&a);
            }
        }
        let mut forced = vec![false; tids.len()];
        if !bad_at.is_empty() {
            let flat: Vec<f64> = self.mesh.pl.iter().flat_map(|p| p.iter().cloned()).collect();
            let n = self.mesh.pl.len();
            let nb = bad_at.len();
            let mask: Vec<bool> = Python::attach(|py| -> PyResult<Vec<bool>> {
                let pts = PyArray1::from_vec(py, flat).reshape([n, 3])?;
                let conn = PyArray1::from_vec(py, bad_conn).reshape([nb, 4])?;
                let table = PyArray1::from_vec(py, bad_table).reshape([nb, 6])?;
                let r = self.constrain.call1(py, (pts, conn, table))?;
                let arr: PyReadonlyArray1<bool> = r.extract(py)?;
                Ok(arr.as_array().iter().cloned().collect())
            })?;
            for (k, &i) in bad_at.iter().enumerate() {
                forced[i] = mask[k];
            }
        }
        Ok(Classified { tids, low, forced })
    }

    fn improve_tet(&mut self, tid: usize) -> bool {
        let t = self.mesh.tets[tid];
        let ang = angles(&self.mesh.corners(&t));
        for col in argsort_asc(&ang) {
            if 1.5 * self.p.limit < ang[col] && ang[col] < 150.0 {
                continue;
            }
            let (u, v) = (t[PAIR_EDGE[col].0], t[PAIR_EDGE[col].1]);
            if edge_removal(&mut self.mesh, u, v).is_some() {
                self.bump("edge_removals");
                return true;
            }
        }
        for kk in tet_faces(&t) {
            if face_flip(&mut self.mesh, tid, &kk).is_some() {
                self.bump("face_flips");
                return true;
            }
        }
        let free: Vec<usize> =
            t.iter().cloned().filter(|&v| !(v < self.fixed.len() && self.fixed[v])).collect();
        for &v in &free {
            if smooth_vertex(&mut self.mesh, v, 3, &mut self.smooth_memo) {
                self.bump("smoothed");
                return true;
            }
        }
        for &v in &free {
            if best_collapse(&mut self.mesh, v, self.p.max_volume).is_some() {
                self.bump("collapses");
                return true;
            }
        }
        let amin = ang.iter().cloned().fold(f64::INFINITY, f64::min);
        if self.deep && amin < self.p.limit && (self.wedge_move(tid) || self.cavity_insert(tid)) {
            return true;
        }
        false
    }

    fn cheap_moves(&mut self, tid: usize, limit: f64) -> bool {
        let t = self.mesh.tets[tid];
        let ang = angles(&self.mesh.corners(&t));
        for col in argsort_asc(&ang) {
            if limit < ang[col] && ang[col] < 150.0 {
                continue;
            }
            let (u, v) = (t[PAIR_EDGE[col].0], t[PAIR_EDGE[col].1]);
            if edge_removal(&mut self.mesh, u, v).is_some() {
                return true;
            }
        }
        for kk in tet_faces(&t) {
            if face_flip(&mut self.mesh, tid, &kk).is_some() {
                return true;
            }
        }
        false
    }

    fn local_improve(&mut self, verts: &[usize]) {
        for _ in 0..12 {
            let mut tids: Vec<usize> = verts.iter().flat_map(|&v| self.mesh.vtets[v].iter().cloned()).collect();
            tids.sort_unstable();
            tids.dedup();
            let mut worst: Vec<(f64, usize)> = tids.iter().map(|&t| (tet_angle(&self.mesh, t), t)).collect();
            worst.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut broke = false;
            for &(ang, tid) in worst.iter().take(6) {
                if ang >= 1.5 * self.p.limit {
                    return;
                }
                if self.mesh.alive[tid] && self.cheap_moves(tid, self.p.limit * 1.5) {
                    broke = true;
                    break;
                }
            }
            if !broke {
                return;
            }
        }
    }

    fn wedge_move(&mut self, tid: usize) -> bool {
        if self.budget_used() {
            return false;
        }
        let t = self.mesh.tets[tid];
        let ang = angles(&self.mesh.corners(&t));
        let neg: Vec<f64> = ang.iter().map(|a| -a).collect();
        for col in argsort_asc(&neg) {
            if ang[col] < 140.0 {
                break;
            }
            let (u, v) = (t[PAIR_EDGE[col].0], t[PAIR_EDGE[col].1]);
            let rest: Vec<usize> = t.iter().cloned().filter(|&w| w != u && w != v).collect();
            let (c, d) = (rest[0], rest[1]);
            let (pu, pv) = (self.mesh.pl[u], self.mesh.pl[v]);
            let n1 = inward_normal(&self.mesh.pl, u, v, c, d);
            let n2 = inward_normal(&self.mesh.pl, u, v, d, c);
            let bis = add(&n1, &n2);
            let bl = norm(&bis);
            if !(bl > 1e-12) {
                continue;
            }
            let bis = scl(&bis, 1.0 / bl);
            let length = norm(&sub(&pu, &pv));
            for side in [1.0, -1.0] {
                for h in [0.5, 0.35, 0.8] {
                    let p = add(&scl(&add(&pu, &pv), 0.5), &scl(&bis, side * (h * length)));
                    if self.try_wedge(tid, p, [u, v, c, d]) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn try_wedge(&mut self, tid: usize, p: P3, verts: [usize; 4]) -> bool {
        self.mesh.begin();
        let Some((cav, boundary)) = self.mesh.cavity(p, tid, 400) else {
            self.mesh.commit();
            return false;
        };
        let idx = self.mesh.add_point(p);
        let new: Vec<Tet> = boundary.iter().map(|f| [f[0], f[1], f[2], idx]).collect();
        self.mesh.replace(&cav, &new, None);
        let mut vs = verts.to_vec();
        vs.push(idx);
        self.local_improve(&vs);
        let before = self
            .mesh
            .removed_originals()
            .iter()
            .map(|o| min_angle(&self.mesh.corners(o)))
            .fold(f64::INFINITY, f64::min);
        let alive = self.mesh.added_alive();
        let after = alive.iter().map(|&a| tet_angle(&self.mesh, a)).fold(f64::INFINITY, f64::min);
        if !alive.is_empty() && after > before + MIN_GAIN && idx < self.mesh.pl.len() && !self.mesh.vtets[idx].is_empty() {
            self.mesh.commit();
            self.bump("inserted");
            self.bump("wedge_inserts");
            return true;
        }
        self.mesh.rollback();
        false
    }

    fn cavity_insert(&mut self, tid: usize) -> bool {
        if self.budget_used() {
            return false;
        }
        let t = self.mesh.tets[tid];
        self.bump("cavity_tries");
        let sig = (tid, [self.mesh.touch[t[0]], self.mesh.touch[t[1]], self.mesh.touch[t[2]], self.mesh.touch[t[3]]]);
        if self.remesh_memo.contains(&sig) {
            return self.cavity_places(tid);
        }
        self.remesh_memo.insert(sig);
        let last = *self.p.cavity_levels.last().unwrap_or(&1);
        let mut levels = self.p.cavity_levels.clone();
        levels.push(last + 1);
        for level in levels {
            let cav = grow_cavity(&self.mesh, tid, level, 24);
            if cav.len() > 24 {
                break;
            }
            let old = star_min(&self.mesh, &cav);
            let Some(got) = remesh_cavity(&self.mesh, &cav, &[]) else {
                continue;
            };
            if remeshed_min(&self.mesh, &got) > old + MIN_GAIN
                && apply_remeshed(&mut self.mesh, &cav, &got, old).is_some()
            {
                self.bump("remeshed");
                return true;
            }
        }
        let levels2: Vec<usize> = self.p.cavity_levels.iter().cloned().take(2).collect();
        for level in levels2 {
            let cav = grow_cavity(&self.mesh, tid, level, 24);
            if cav.len() > 10 {
                break;
            }
            let old = star_min(&self.mesh, &cav);
            let mut seeds: Vec<P3> =
                cav.iter().map(|&x| mean(&self.mesh.corners(&self.mesh.tets[x]))).collect();
            if let Some((_, p)) = star_cavity(&self.mesh, &cav) {
                seeds.push(p);
            }
            for (a, b) in tet_edges(&t) {
                seeds.push(scl(&add(&self.mesh.pl[a], &self.mesh.pl[b]), 0.5));
            }
            let mut best: Option<(f64, P3)> = None;
            for sd in seeds {
                let Some(got) = remesh_cavity(&self.mesh, &cav, &[sd]) else {
                    continue;
                };
                let val = remeshed_min(&self.mesh, &got);
                if best.map_or(true, |b| val > b.0) {
                    best = Some((val, sd));
                }
            }
            if let Some((val, sd)) = best {
                if val > old + MIN_GAIN {
                    if let Some(got) = remesh_cavity(&self.mesh, &cav, &[sd]) {
                        if apply_remeshed(&mut self.mesh, &cav, &got, old).is_some() {
                            self.bump("inserted");
                            self.bump("remeshed");
                            return true;
                        }
                    }
                }
            }
        }
        self.cavity_places(tid)
    }

    fn cavity_places(&mut self, tid: usize) -> bool {
        if insert_apex(&mut self.mesh, tid).is_some() {
            self.bump("inserted");
            self.bump("apex_inserts");
            return true;
        }
        for level in self.p.cavity_levels.clone() {
            let cav = grow_cavity(&self.mesh, tid, level, 24);
            if insert_in_cavity(&mut self.mesh, &cav).is_some() {
                self.bump("inserted");
                self.bump("cavity_inserts");
                return true;
            }
        }
        false
    }

    fn sweeps(&mut self, max_sweeps: usize) -> PyResult<()> {
        let mut best: Option<usize> = None;
        let mut stall = 0;
        for _ in 0..max_sweeps {
            if self.clock.over()? {
                self.stop = Some("time_limit");
                return Ok(());
            }
            let c = self.classify()?;
            let mut work: Vec<usize> = (0..c.tids.len())
                .filter(|&i| c.low[i] < self.p.limit * self.p.goal && !c.forced[i])
                .collect();
            if work.is_empty() {
                return Ok(());
            }
            let count = (0..c.tids.len()).filter(|&i| c.low[i] < self.p.limit && !c.forced[i]).count();
            if best.map_or(true, |b| count < b) {
                best = Some(count);
                stall = 0;
            } else {
                stall += 1;
                if stall >= 4 {
                    return Ok(());
                }
            }
            self.bump("sweeps");
            let mut progress = false;
            let variant = self.p.variant;
            let sort_key = |i: usize| -> (i64, u64) {
                if variant == 0 {
                    (0, 0)
                } else {
                    let h = (c.tids[i] as u64 ^ variant.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    ((c.low[i] / 0.25).floor() as i64, h ^ (h >> 31))
                }
            };
            work.sort_by(|&a, &b| {
                c.low[a].partial_cmp(&c.low[b]).unwrap_or(std::cmp::Ordering::Equal)
            });
            if variant != 0 {
                work.sort_by_key(|&i| sort_key(i));
            }
            for (n, &k) in work.iter().enumerate() {
                let tid = c.tids[k];
                if n % 8 == 0 && self.clock.over()? {
                    self.stop = Some("time_limit");
                    return Ok(());
                }
                if self.mesh.alive[tid] && self.improve_tet(tid) {
                    progress = true;
                }
            }
            if !progress {
                return Ok(());
            }
        }
        Ok(())
    }

    /// The whole of `refine()` after the start mesh is built.
    pub fn run(&mut self) -> PyResult<()> {
        self.deep = self.p.deep_early;
        if self.stop.is_none() {
            self.sweeps(30)?;
        }
        for _ in 0..self.p.rounds {
            if self.stop.is_some() {
                break;
            }
            if !self.grow()? {
                break;
            }
            if self.stop.is_none() {
                self.sweeps(4)?;
            }
        }
        self.deep = true;
        let mut settled = false;
        for _ in 0..3 {
            if self.stop.is_some() {
                break;
            }
            self.sweeps(30)?;
            if self.stop.is_none() && !self.grow()? {
                settled = true;
                break;
            }
        }
        if self.stop.is_none() && !settled {
            self.sweeps(30)?;
        }
        Ok(())
    }
}
