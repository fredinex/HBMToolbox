//! The mesh the refinement works on: tets, faces, vertex stars, circumspheres,
//! and a journal to undo compound moves (port of `_refine_mesh.py`).

use super::predicates::{orient, P3};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A small, fast, deterministic hasher for integer keys.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Hasher for Fx {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub type FxSet<K> = std::collections::HashSet<K, BuildHasherDefault<Fx>>;

pub type Tet = [usize; 4];
pub type Key = [usize; 3];
/// `(cx, cy, cz, r2, rho, vol)`
pub type Info = [f64; 6];

/// The faces of a positive tet, each wound so that the fourth node is on the side of the normal.
pub const INWARD: [[usize; 3]; 4] = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]];
/// Local index pairs of the six edges.
pub const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

pub fn key(a: usize, b: usize, c: usize) -> Key {
    let (mut a, mut b, mut c) = (a, b, c);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
    }
    [a, b, c]
}

pub fn tet_key(t: &Tet, f: usize) -> Key {
    let [i, j, k] = INWARD[f];
    key(t[i], t[j], t[k])
}

pub fn tet_info(pl: &[P3], t: &Tet) -> Info {
    let (a, b, c, d) = (pl[t[0]], pl[t[1]], pl[t[2]], pl[t[3]]);
    tet_info_pts(&a, &b, &c, &d)
}

pub fn tet_info_pts(a: &P3, b: &P3, c: &P3, d: &P3) -> Info {
    let (ux, uy, uz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    let (vx, vy, vz) = (c[0] - a[0], c[1] - a[1], c[2] - a[2]);
    let (wx, wy, wz) = (d[0] - a[0], d[1] - a[1], d[2] - a[2]);
    let (cxx, cxy, cxz) = (vy * wz - vz * wy, vz * wx - vx * wz, vx * wy - vy * wx);
    let det = ux * cxx + uy * cxy + uz * cxz;
    if det <= 0.0 {
        return [a[0], a[1], a[2], 0.0, f64::INFINITY, det / 6.0];
    }
    let uu = ux * ux + uy * uy + uz * uz;
    let vv = vx * vx + vy * vy + vz * vz;
    let ww = wx * wx + wy * wy + wz * wz;
    let (uvx, uvy, uvz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    let (wux, wuy, wuz) = (wy * uz - wz * uy, wz * ux - wx * uz, wx * uy - wy * ux);
    let k = 0.5 / det;
    let ox = (uu * cxx + vv * wux + ww * uvx) * k;
    let oy = (uu * cxy + vv * wuy + ww * uvy) * k;
    let oz = (uu * cxz + vv * wuz + ww * uvz) * k;
    let r2 = ox * ox + oy * oy + oz * oz;
    let e2 = uu
        .min(vv)
        .min(ww)
        .min((vx - ux).powi(2) + (vy - uy).powi(2) + (vz - uz).powi(2))
        .min((wx - ux).powi(2) + (wy - uy).powi(2) + (wz - uz).powi(2))
        .min((wx - vx).powi(2) + (wy - vy).powi(2) + (wz - vz).powi(2));
    let rho = if e2 > 0.0 { (r2 / e2).sqrt() } else { f64::INFINITY };
    [a[0] + ox, a[1] + oy, a[2] + oz, r2, rho, det / 6.0]
}

/// The tets that share a face (at most a few; two for an interior face).
#[derive(Clone, Copy, Default)]
pub struct Share {
    n: u8,
    t: [usize; 3],
}

impl Share {
    fn push(&mut self, tid: usize) {
        if (self.n as usize) < self.t.len() {
            self.t[self.n as usize] = tid;
            self.n += 1;
        }
    }
    fn remove(&mut self, tid: usize) {
        let n = self.n as usize;
        if let Some(pos) = self.t[..n].iter().position(|&x| x == tid) {
            for i in pos..n - 1 {
                self.t[i] = self.t[i + 1];
            }
            self.n -= 1;
        }
    }
    pub fn len(&self) -> usize {
        self.n as usize
    }
    pub fn as_slice(&self) -> &[usize] {
        &self.t[..self.n as usize]
    }
}

enum Rec {
    Add(usize),
    Remove(usize, Tet, Info),
    Pt,
    DropPt(P3),
    Move(usize, P3),
}

pub struct Mesh {
    pub pl: Vec<P3>,
    pub tets: Vec<Tet>,
    pub alive: Vec<bool>,
    pub info: Vec<Info>,
    pub faces: FxMap<Key, Share>,
    /// Sorted ids of the tets at each node.
    pub vtets: Vec<Vec<usize>>,
    pub touch: Vec<u64>,
    clock: u64,
    journal: Option<Vec<Rec>>,
    mark: usize,
    pub n_alive: usize,
    /// The volume cap; a move that merges tets may not create a tet above it that the tets it
    /// replaces did not already have (else the size phase and the repairs undo each other).
    pub max_volume: f64,
}

impl Mesh {
    pub fn new(points: Vec<P3>, tets: &[Tet]) -> Mesh {
        let n = points.len();
        let mut m = Mesh {
            pl: points,
            tets: Vec::new(),
            alive: Vec::new(),
            info: Vec::new(),
            faces: FxMap::default(),
            vtets: vec![Vec::new(); n],
            touch: vec![0; n],
            clock: 0,
            journal: None,
            mark: 0,
            n_alive: 0,
            max_volume: f64::INFINITY,
        };
        for t in tets {
            m.add(*t, None);
        }
        m
    }

    // -- points --------------------------------------------------------------

    pub fn add_point(&mut self, p: P3) -> usize {
        if let Some(j) = self.journal.as_mut() {
            j.push(Rec::Pt);
        }
        self.pl.push(p);
        self.vtets.push(Vec::new());
        self.touch.push(0);
        self.pl.len() - 1
    }

    pub fn drop_last_point(&mut self) {
        let p = *self.pl.last().unwrap();
        if let Some(j) = self.journal.as_mut() {
            j.push(Rec::DropPt(p));
        }
        self.pl.pop();
        self.vtets.pop();
        self.touch.pop();
    }

    pub fn move_point(&mut self, v: usize, p: P3) {
        if let Some(j) = self.journal.as_mut() {
            j.push(Rec::Move(v, self.pl[v]));
        }
        self.pl[v] = p;
        self.clock += 1;
        let star = self.vtets[v].clone();
        for tid in star {
            let t = self.tets[tid];
            self.info[tid] = tet_info(&self.pl, &t);
            for w in t {
                self.touch[w] = self.clock;
            }
        }
    }

    // -- tets ----------------------------------------------------------------

    pub fn add(&mut self, t: Tet, info: Option<Info>) -> usize {
        let tid = self.tets.len();
        self.tets.push(t);
        self.alive.push(false);
        self.info.push([0.0; 6]);
        if let Some(j) = self.journal.as_mut() {
            j.push(Rec::Add(tid));
        }
        self.insert(tid, t, info);
        tid
    }

    fn insert(&mut self, tid: usize, t: Tet, info: Option<Info>) {
        self.tets[tid] = t;
        self.alive[tid] = true;
        self.n_alive += 1;
        self.info[tid] = match info {
            Some(i) => i,
            None => tet_info(&self.pl, &t),
        };
        for f in 0..4 {
            self.faces.entry(tet_key(&t, f)).or_default().push(tid);
        }
        self.clock += 1;
        for v in t {
            let star = &mut self.vtets[v];
            let pos = star.partition_point(|&x| x < tid);
            star.insert(pos, tid);
            self.touch[v] = self.clock;
        }
    }

    pub fn remove(&mut self, tid: usize) {
        let t = self.tets[tid];
        self.alive[tid] = false;
        self.n_alive -= 1;
        if let Some(j) = self.journal.as_mut() {
            j.push(Rec::Remove(tid, t, self.info[tid]));
        }
        for f in 0..4 {
            let kk = tet_key(&t, f);
            let empty = {
                let s = self.faces.get_mut(&kk).unwrap();
                s.remove(tid);
                s.len() == 0
            };
            if empty {
                self.faces.remove(&kk);
            }
        }
        self.clock += 1;
        for v in t {
            let star = &mut self.vtets[v];
            if let Ok(pos) = star.binary_search(&tid) {
                star.remove(pos);
            }
            self.touch[v] = self.clock;
        }
    }

    // -- transactions --------------------------------------------------------

    pub fn begin(&mut self) {
        self.journal = Some(Vec::new());
        self.mark = self.tets.len();
    }

    pub fn removed_originals(&self) -> Vec<Tet> {
        self.journal
            .as_ref()
            .map(|j| {
                j.iter()
                    .filter_map(|r| match r {
                        Rec::Remove(tid, t, _) if *tid < self.mark => Some(*t),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn added_alive(&self) -> Vec<usize> {
        (self.mark..self.tets.len()).filter(|&t| self.alive[t]).collect()
    }

    pub fn commit(&mut self) {
        self.journal = None;
    }

    pub fn rollback(&mut self) {
        let log = self.journal.take().unwrap_or_default();
        for rec in log.into_iter().rev() {
            match rec {
                Rec::Add(tid) => {
                    if self.alive[tid] {
                        self.remove(tid);
                    }
                }
                Rec::Remove(tid, t, info) => self.insert(tid, t, Some(info)),
                Rec::Pt => self.drop_last_point(),
                Rec::DropPt(p) => {
                    self.add_point(p);
                }
                Rec::Move(v, p) => self.move_point(v, p),
            }
        }
    }

    pub fn share(&self, kk: &Key) -> &[usize] {
        self.faces.get(kk).map(|s| s.as_slice()).unwrap_or(&[])
    }

    /// The tet across face `kk` of `tid`; `None` at the hull.
    pub fn across(&self, tid: usize, kk: &Key) -> Option<usize> {
        let s = self.share(kk);
        if s.len() < 2 {
            return None;
        }
        Some(if s[0] == tid { s[1] } else { s[0] })
    }

    pub fn is_hull_face(&self, kk: &Key) -> bool {
        self.share(kk).len() == 1
    }

    /// Would replacing the tets `old` by `new` (corner lists) create a tet above the volume cap?
    pub fn oversizes(&self, old: &[usize], new: &[[P3; 4]]) -> bool {
        if !self.max_volume.is_finite() {
            return false;
        }
        let allowed = old.iter().map(|&t| self.info[t][5]).fold(self.max_volume, f64::max);
        new.iter().any(|c| super::quality::volume(c) > allowed)
    }

    pub fn alive_ids(&self) -> Vec<usize> {
        (0..self.tets.len()).filter(|&t| self.alive[t]).collect()
    }

    pub fn corners(&self, t: &Tet) -> [P3; 4] {
        [self.pl[t[0]], self.pl[t[1]], self.pl[t[2]], self.pl[t[3]]]
    }

    // -- cavities ------------------------------------------------------------

    fn sides(&self, tid: usize, p: &P3) -> [(Key, i32); 4] {
        let t = &self.tets[tid];
        let mut out = [([0; 3], 0); 4];
        for (f, &[i, j, k]) in INWARD.iter().enumerate() {
            out[f] = (
                key(t[i], t[j], t[k]),
                orient(&self.pl[t[i]], &self.pl[t[j]], &self.pl[t[k]], p),
            );
        }
        out
    }

    /// The tets to delete for a new point `p` and the faces of the hole (wound inward), see
    /// `Mesh.cavity` in the Python original.
    pub fn cavity(&self, p: P3, seed: usize, cap: usize) -> Option<(Vec<usize>, Vec<Key>)> {
        let mut cur = seed;
        let mut seen: FxMap<usize, usize> = FxMap::default();
        let mut found = false;
        for _ in 0..4000 {
            let sd = self.sides(cur, &p);
            let neg: Vec<Key> = sd.iter().filter(|x| x.1 < 0).map(|x| x.0).collect();
            if neg.is_empty() {
                found = true;
                break;
            }
            let c = seen.entry(cur).or_insert(0);
            *c += 1;
            let pick = neg[*c % neg.len()];
            cur = self.across(cur, &pick)?;
        }
        if !found {
            return None;
        }
        let mut cav = vec![cur];
        let mut inc: FxSet<usize> = FxSet::default();
        inc.insert(cur);
        let mut stack = vec![cur];
        while let Some(tid) = stack.pop() {
            for (kk, s) in self.sides(tid, &p) {
                if s != 0 {
                    continue;
                }
                let other = match self.across(tid, &kk) {
                    Some(o) if !inc.contains(&o) => o,
                    _ => continue,
                };
                if self.sides(other, &p).iter().all(|x| x.1 >= 0) {
                    inc.insert(other);
                    cav.push(other);
                    stack.push(other);
                }
            }
        }
        let mut stack = cav.clone();
        while let Some(tid) = stack.pop() {
            let t = self.tets[tid];
            for f in 0..4 {
                let kk = tet_key(&t, f);
                let other = match self.across(tid, &kk) {
                    Some(o) if !inc.contains(&o) => o,
                    _ => continue,
                };
                let c = &self.info[other];
                let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                if d2 >= c[3] * (1.0 - 1e-10) {
                    continue;
                }
                if self.sides(other, &p).iter().all(|(k2, s2)| *k2 == kk || *s2 > 0) {
                    inc.insert(other);
                    cav.push(other);
                    stack.push(other);
                    if cav.len() > cap {
                        return None;
                    }
                }
            }
        }
        // ascending ids, as a Python set of small ints iterates: the new tets get ids in that order
        cav.sort_unstable();
        let mut boundary = Vec::new();
        for &tid in &cav {
            let t = self.tets[tid];
            for (f, &[i, j, k]) in INWARD.iter().enumerate() {
                let kk = tet_key(&t, f);
                if let Some(o) = self.across(tid, &kk) {
                    if inc.contains(&o) {
                        continue;
                    }
                }
                if orient(&self.pl[t[i]], &self.pl[t[j]], &self.pl[t[k]], &p) <= 0 {
                    return None;
                }
                boundary.push([t[i], t[j], t[k]]);
            }
        }
        Some((cav, boundary))
    }

    /// Delete tets `remove` and add `new`; the ids of the new ones.
    pub fn replace(&mut self, remove: &[usize], new: &[Tet], infos: Option<&[Info]>) -> Vec<usize> {
        for &tid in remove {
            self.remove(tid);
        }
        match infos {
            None => new.iter().map(|t| self.add(*t, None)).collect(),
            Some(inf) => new.iter().zip(inf).map(|(t, i)| self.add(*t, Some(*i))).collect(),
        }
    }
}
