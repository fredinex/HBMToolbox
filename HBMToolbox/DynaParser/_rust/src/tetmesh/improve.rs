//! Local improvement: edge removal, 2 -> 3 flips, vertex smoothing (port of `_refine_improve.py`).

use super::lp;
use super::mesh::{key, tet_key, FxMap, Key, Mesh, Tet, EDGES};
use super::predicates::{orient, P3};
use super::quality::{min_angle, positive_angles, det6};

pub const MAX_RING: usize = 8;
pub const MIN_GAIN: f64 = 0.02;

pub fn sub(a: &P3, b: &P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: &P3, b: &P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn scl(a: &P3, f: f64) -> P3 {
    [a[0] * f, a[1] * f, a[2] * f]
}
pub fn dot(a: &P3, b: &P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: &P3, b: &P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: &P3) -> f64 {
    dot(a, a).sqrt()
}
pub fn mean(pts: &[P3]) -> P3 {
    let mut s = [0.0; 3];
    for p in pts {
        for m in 0..3 {
            s[m] += p[m];
        }
    }
    scl(&s, 1.0 / pts.len() as f64)
}

/// Smallest dihedral angle of tet `tid`.
pub fn tet_angle(mesh: &Mesh, tid: usize) -> f64 {
    min_angle(&mesh.corners(&mesh.tets[tid]))
}

pub fn tets_min(mesh: &Mesh, tids: &[usize]) -> f64 {
    tids.iter().map(|&t| tet_angle(mesh, t)).fold(f64::INFINITY, f64::min)
}

// -- edge removal ---------------------------------------------------------

pub fn intersect(a: &[usize], b: &[usize]) -> Vec<usize> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out.push(a[i]);
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// The tets around edge `u v` and their outer nodes in rotation order.
pub fn edge_ring(mesh: &Mesh, u: usize, v: usize, max_ring: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    let tids = intersect(&mesh.vtets[u], &mesh.vtets[v]);
    let n = tids.len();
    if n < 3 || n > max_ring {
        return None;
    }
    let mut nxt: Vec<(usize, usize)> = Vec::with_capacity(n);
    for &tid in &tids {
        let t = &mesh.tets[tid];
        let mut rest = t.iter().cloned().filter(|&w| w != u && w != v);
        let (mut x, mut y) = (rest.next()?, rest.next()?);
        let pos = |w: usize| t.iter().position(|&q| q == w).unwrap();
        let idx = [pos(u), pos(v), pos(x), pos(y)];
        let mut inv = 0;
        for i in 0..4 {
            for j in i + 1..4 {
                if idx[i] > idx[j] {
                    inv += 1;
                }
            }
        }
        if inv % 2 == 1 {
            std::mem::swap(&mut x, &mut y);
        }
        if nxt.iter().any(|e| e.0 == x) {
            return None;
        }
        nxt.push((x, y));
    }
    let next_of = |x: usize| nxt.iter().find(|e| e.0 == x).map(|e| e.1);
    let start = nxt[0].0;
    let mut ring = vec![start];
    let mut cur = nxt[0].1;
    while cur != start {
        if next_of(cur).is_none() || ring.len() > n {
            return None;
        }
        ring.push(cur);
        cur = next_of(cur).unwrap();
    }
    if ring.len() != n {
        return None;
    }
    if ring.iter().any(|&x| mesh.is_hull_face(&key(u, v, x))) {
        return None;
    }
    Some((tids, ring))
}

pub fn edge_removal(mesh: &mut Mesh, u: usize, v: usize) -> Option<Vec<usize>> {
    let (tids, ring) = edge_ring(mesh, u, v, MAX_RING)?;
    let n = ring.len();
    let old = tets_min(mesh, &tids);
    let pl = &mesh.pl;
    // cands[(i,k,j)] = (two new tets), quality
    let mut cands: FxMap<(usize, usize, usize), ([Tet; 2], f64)> = FxMap::default();
    for i in 0..n {
        for k in i + 1..n {
            for j in k + 1..n {
                let (a, b, c) = (ring[i], ring[k], ring[j]);
                let sa = orient(&pl[a], &pl[b], &pl[c], &pl[u]);
                let sb = orient(&pl[a], &pl[b], &pl[c], &pl[v]);
                if sa * sb >= 0 {
                    continue;
                }
                let s0 = orient(&pl[u], &pl[v], &pl[a], &pl[b]);
                if s0 == 0
                    || orient(&pl[u], &pl[v], &pl[b], &pl[c]) != s0
                    || orient(&pl[u], &pl[v], &pl[c], &pl[a]) != s0
                {
                    continue;
                }
                let t1 = if sa > 0 { [a, b, c, u] } else { [a, c, b, u] };
                let t2 = if sb > 0 { [a, b, c, v] } else { [a, c, b, v] };
                let q = min_angle(&mesh.corners(&t1)).min(min_angle(&mesh.corners(&t2)));
                cands.insert((i, k, j), ([t1, t2], q));
            }
        }
    }
    if cands.is_empty() {
        return None;
    }
    let mut best = vec![vec![(f64::INFINITY, usize::MAX); n]; n];
    for length in 2..n {
        for i in 0..n - length {
            let j = i + length;
            let mut top = (f64::NEG_INFINITY, usize::MAX);
            for k in i + 1..j {
                if let Some(&(_, q)) = cands.get(&(i, k, j)) {
                    let q = q.min(best[i][k].0).min(best[k][j].0);
                    if q > top.0 {
                        top = (q, k);
                    }
                }
            }
            best[i][j] = top;
        }
    }
    let q_new = best[0][n - 1].0;
    if !(q_new > old + MIN_GAIN) {
        return None;
    }
    let mut new: Vec<Tet> = Vec::new();
    let mut todo = vec![(0usize, n - 1)];
    while let Some((i, j)) = todo.pop() {
        if j - i < 2 {
            continue;
        }
        let k = best[i][j].1;
        let c = cands.get(&(i, k, j))?;
        new.push(c.0[0]);
        new.push(c.0[1]);
        todo.push((i, k));
        todo.push((k, j));
    }
    let corners: Vec<[P3; 4]> = new.iter().map(|t| mesh.corners(t)).collect();
    if mesh.oversizes(&tids, &corners) {
        return None;
    }
    Some(mesh.replace(&tids, &new, None))
}

// -- face flip ------------------------------------------------------------

pub fn face_flip(mesh: &mut Mesh, tid: usize, kk: &Key) -> Option<Vec<usize>> {
    let other = mesh.across(tid, kk)?;
    let pl = &mesh.pl;
    let d = *mesh.tets[tid].iter().find(|w| !kk.contains(w))?;
    let e = *mesh.tets[other].iter().find(|w| !kk.contains(w))?;
    let [a, b, c] = *kk;
    let mut new: Vec<Tet> = Vec::new();
    let mut signs = [0i32; 3];
    for (n, &(x, y)) in [(a, b), (b, c), (c, a)].iter().enumerate() {
        let s = orient(&pl[x], &pl[y], &pl[d], &pl[e]);
        signs[n] = s;
        new.push(if s > 0 { [x, y, d, e] } else { [x, y, e, d] });
    }
    if signs[0] == 0 || signs[1] != signs[0] || signs[2] != signs[0] {
        return None;
    }
    let old = tets_min(mesh, &[tid, other]);
    let q = new.iter().map(|t| min_angle(&mesh.corners(t))).fold(f64::INFINITY, f64::min);
    if !(q > old + MIN_GAIN) {
        return None;
    }
    Some(mesh.replace(&[tid, other], &new, None))
}

// -- smoothing --------------------------------------------------------------

/// Exact check that every tet of `star` stays positive with `v` at `p`.
pub fn star_positive(mesh: &Mesh, star: &[usize], v: usize, p: &P3) -> bool {
    star.iter().all(|&t| {
        let tt = &mesh.tets[t];
        let pt = |i: usize| if tt[i] == v { p } else { &mesh.pl[tt[i]] };
        orient(pt(0), pt(1), pt(2), pt(3)) > 0
    })
}

/// Max-min optimisation of a point; `angles_fn` gives, for each trial position, the angles
/// that depend on it (negative where a tet is invalid).
pub fn maximin_ascent(
    angles_fn: &mut dyn FnMut(&[P3]) -> Vec<Vec<f64>>,
    start: P3,
    scale: f64,
    floor: f64,
    exact_ok: &mut dyn FnMut(&P3) -> bool,
    iters: usize,
) -> (Option<P3>, f64) {
    let mut pos = start;
    let mut best = floor;
    let mut found: Option<P3> = None;
    let h = 1e-6 * scale;
    let mut radius = 0.4 * scale;
    let fractions = [1.0, 0.6, 0.35, 0.2, 0.1, 0.04];
    for _ in 0..iters {
        let mut probe = vec![pos];
        for m in 0..3 {
            let mut p = pos;
            p[m] += h;
            probe.push(p);
        }
        for m in 0..3 {
            let mut p = pos;
            p[m] -= h;
            probe.push(p);
        }
        let ang = angles_fn(&probe);
        let a0 = &ang[0];
        let amin = a0.iter().cloned().fold(f64::INFINITY, f64::min);
        if amin < 0.0 {
            break;
        }
        let kk = a0.len();
        let mut g = Vec::new();
        let mut a = Vec::new();
        for i in 0..kk {
            if a0[i] <= amin + 4.0 {
                g.push([
                    (ang[1][i] - ang[4][i]) / (2.0 * h),
                    (ang[2][i] - ang[5][i]) / (2.0 * h),
                    (ang[3][i] - ang[6][i]) / (2.0 * h),
                ]);
                a.push(a0[i]);
            }
        }
        let Some((d, _)) = lp::maximin(&g, &a, [-radius; 3], [radius; 3]) else {
            break;
        };
        if !(norm(&d) > 0.0) {
            break;
        }
        let trial: Vec<P3> = fractions.iter().map(|f| add(&pos, &scl(&d, *f))).collect();
        let sc: Vec<f64> = angles_fn(&trial)
            .iter()
            .map(|r| r.iter().cloned().fold(f64::INFINITY, f64::min))
            .collect();
        let mut order: Vec<usize> = (0..sc.len()).collect();
        order.sort_by(|&x, &y| sc[y].partial_cmp(&sc[x]).unwrap_or(std::cmp::Ordering::Equal));
        let mut moved = false;
        for &k in order.iter().take(3) {
            if sc[k] <= best + MIN_GAIN {
                break;
            }
            if exact_ok(&trial[k]) {
                pos = trial[k];
                best = sc[k];
                found = Some(trial[k]);
                moved = true;
                break;
            }
        }
        if !moved {
            if radius < 0.05 * scale {
                break;
            }
            radius *= 0.3;
        }
    }
    match found {
        Some(p) => (Some(p), best),
        None => (None, floor),
    }
}

pub fn smooth_vertex(mesh: &mut Mesh, v: usize, rounds: usize, memo: &mut FxMap<usize, u64>) -> bool {
    let mut moved = false;
    if memo.get(&v) == Some(&mesh.touch[v]) {
        return false;
    }
    for _ in 0..rounds {
        let star = mesh.vtets[v].clone();
        let k = star.len();
        if k == 0 {
            break;
        }
        let base: Vec<[P3; 4]> = star.iter().map(|&t| mesh.corners(&mesh.tets[t])).collect();
        let slot: Vec<usize> =
            star.iter().map(|&t| mesh.tets[t].iter().position(|&w| w == v).unwrap()).collect();
        let cur = mesh.pl[v];
        let now: Vec<f64> = base.iter().map(min_angle).collect();
        let mut worst = 0;
        for i in 1..k {
            if now[i] < now[worst] {
                worst = i;
            }
        }
        let mut nrm = vec![[0.0; 3]; k];
        let mut edge = vec![0.0; k];
        let mut ideal = vec![[0.0; 3]; k];
        let mut link_sum = [0.0; 3];
        for r in 0..k {
            let opp: Vec<P3> = (0..4).filter(|&m| m != slot[r]).map(|m| base[r][m]).collect();
            let g = mean(&opp);
            let mut n = cross(&sub(&opp[1], &opp[0]), &sub(&opp[2], &opp[0]));
            let mut nl = norm(&n);
            if nl == 0.0 {
                nl = 1.0;
            }
            n = scl(&n, 1.0 / nl);
            if dot(&n, &sub(&cur, &g)) < 0.0 {
                n = scl(&n, -1.0);
            }
            edge[r] = (norm(&sub(&opp[1], &opp[0])) + norm(&sub(&opp[2], &opp[1]))
                + norm(&sub(&opp[0], &opp[2])))
                / 3.0;
            ideal[r] = add(&g, &scl(&n, (2.0f64 / 3.0).sqrt() * edge[r]));
            nrm[r] = n;
            for o in &opp {
                link_sum = add(&link_sum, o);
            }
        }
        let mean_ideal = mean(&ideal);
        let link = scl(&link_sum, 1.0 / (3 * k) as f64);
        let mut cand: Vec<P3> = Vec::new();
        for f in [1.0, 0.5, 0.25] {
            cand.push(add(&cur, &scl(&sub(&mean_ideal, &cur), f)));
            cand.push(add(&cur, &scl(&sub(&ideal[worst], &cur), f)));
        }
        for f in [1.0, 0.5] {
            cand.push(add(&cur, &scl(&sub(&link, &cur), f)));
        }
        for f in [0.3, 0.1, 0.03] {
            cand.push(add(&cur, &scl(&nrm[worst], f * edge[worst])));
        }
        let score: Vec<f64> = cand.iter().map(|c| star_score(&base, &slot, c)).collect();
        let mut order: Vec<usize> = (0..cand.len()).collect();
        order.sort_by(|&x, &y| score[y].partial_cmp(&score[x]).unwrap_or(std::cmp::Ordering::Equal));
        let mut best_pos: Option<P3> = None;
        let best = now[worst];
        for &ci in &order {
            if score[ci] <= best + MIN_GAIN {
                break;
            }
            if star_positive(mesh, &star, v, &cand[ci]) {
                best_pos = Some(cand[ci]);
                break;
            }
        }
        if best_pos.is_none() {
            let emean = edge.iter().sum::<f64>() / k as f64;
            let mut fnc = |trial: &[P3]| -> Vec<Vec<f64>> {
                trial
                    .iter()
                    .map(|c| {
                        let mut out = Vec::with_capacity(6 * k);
                        for r in 0..k {
                            let mut t = base[r];
                            t[slot[r]] = *c;
                            out.extend_from_slice(&positive_angles(&t));
                        }
                        out
                    })
                    .collect()
            };
            let meshref: &Mesh = mesh;
            let mut ok = |p: &P3| star_positive(meshref, &star, v, p);
            best_pos = maximin_ascent(&mut fnc, cur, emean, now[worst], &mut ok, 6).0;
        }
        match best_pos {
            None => {
                memo.insert(v, mesh.touch[v]);
                break;
            }
            Some(p) => {
                mesh.move_point(v, p);
                moved = true;
            }
        }
    }
    moved
}

/// Smallest angle of the star with its slot corners replaced by `c` (-1 if a tet inverts).
fn star_score(base: &[[P3; 4]], slot: &[usize], c: &P3) -> f64 {
    let mut s = f64::INFINITY;
    for (b, &sl) in base.iter().zip(slot) {
        let mut t = *b;
        t[sl] = *c;
        let v = if det6(&t) > 0.0 { min_angle(&t) } else { -1.0 };
        if v < s {
            s = v;
        }
    }
    s
}

pub fn tet_edges(t: &Tet) -> Vec<(usize, usize)> {
    EDGES.iter().map(|&(i, j)| (t[i].min(t[j]), t[i].max(t[j]))).collect()
}

pub fn tet_faces(t: &Tet) -> [Key; 4] {
    [tet_key(t, 0), tet_key(t, 1), tet_key(t, 2), tet_key(t, 3)]
}
