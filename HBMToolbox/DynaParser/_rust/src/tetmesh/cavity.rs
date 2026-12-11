//! Moves that change the vertex set: collapse, insertion into a cavity, apex insertion, and
//! re-triangulating a cavity by the Delaunay mesh of its nodes (port of `_refine_cavity.py`).

use super::delaunay::delaunay;
use super::improve::*;
use super::lp;
use super::mesh::{key, tet_key, FxMap, FxSet, Key, Mesh, Tet, INWARD};
use super::predicates::{orient, P3};
use super::quality::{det6, min_angle, positive_angles, volume};

pub fn neighbours(mesh: &Mesh, v: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for &tid in &mesh.vtets[v] {
        out.extend(mesh.tets[tid].iter().cloned());
    }
    out.sort_unstable();
    out.dedup();
    out.retain(|&w| w != v);
    out
}

pub fn star_min(mesh: &Mesh, star: &[usize]) -> f64 {
    tets_min(mesh, star)
}

/// The checks of `vertex_collapse` that do not change the mesh: the new tets and their smallest
/// angle, or `None` when refused.
fn collapse_plan(
    mesh: &Mesh,
    v: usize,
    w: usize,
    old_min: f64,
    max_volume: Option<f64>,
) -> Option<(Vec<Tet>, f64, Vec<usize>)> {
    let star = mesh.vtets[v].clone();
    let mut new: Vec<Tet> = Vec::new();
    let mut new_min = f64::INFINITY;
    for &tid in &star {
        let t = mesh.tets[tid];
        if t.contains(&w) {
            continue;
        }
        let nt = [
            if t[0] == v { w } else { t[0] },
            if t[1] == v { w } else { t[1] },
            if t[2] == v { w } else { t[2] },
            if t[3] == v { w } else { t[3] },
        ];
        let ang = min_angle(&mesh.corners(&nt));
        if ang <= old_min + MIN_GAIN {
            return None;
        }
        new_min = new_min.min(ang);
        new.push(nt);
    }
    if new.is_empty() {
        return None;
    }
    let pl = &mesh.pl;
    for nt in &new {
        if orient(&pl[nt[0]], &pl[nt[1]], &pl[nt[2]], &pl[nt[3]]) <= 0 {
            return None;
        }
    }
    if let Some(mv) = max_volume {
        if new.iter().any(|nt| volume(&mesh.corners(nt)) > mv) {
            return None;
        }
    }
    let vol_old: f64 = star.iter().map(|&t| mesh.info[t][5]).sum();
    let vol_new: f64 = new.iter().map(|nt| volume(&mesh.corners(nt)).abs()).sum();
    if (vol_new - vol_old).abs() > 1e-9 * vol_old.abs() {
        return None;
    }
    Some((new, new_min, star))
}

pub fn best_collapse(mesh: &mut Mesh, v: usize, max_volume: Option<f64>) -> Option<Vec<usize>> {
    let old_min = star_min(mesh, &mesh.vtets[v]);
    let mut best = f64::NEG_INFINITY;
    let mut best_w = None;
    for w in neighbours(mesh, v) {
        if let Some((_, m, _)) = collapse_plan(mesh, v, w, old_min, max_volume) {
            if m > best {
                best = m;
                best_w = Some(w);
            }
        }
    }
    let w = best_w?;
    let (new, _, star) = collapse_plan(mesh, v, w, old_min, max_volume)?;
    // a face the collapse creates must not already exist (a third tet would share it)
    for nt in &new {
        for f in 0..4 {
            let kk = tet_key(nt, f);
            if mesh.share(&kk).iter().filter(|t| !star.contains(t)).count() > 1 {
                return None;
            }
        }
    }
    Some(mesh.replace(&star, &new, None))
}

// -- cavities ---------------------------------------------------------------

pub fn cavity_boundary(mesh: &Mesh, cav: &[usize], mut owners: Option<&mut Vec<usize>>) -> Vec<[usize; 3]> {
    let inside: FxSet<usize> = cav.iter().cloned().collect();
    let mut out = Vec::new();
    for &tid in cav {
        let t = mesh.tets[tid];
        for (f, &[i, j, k]) in INWARD.iter().enumerate() {
            let other = mesh.across(tid, &tet_key(&t, f));
            if other.map_or(true, |o| !inside.contains(&o)) {
                out.push([t[i], t[j], t[k]]);
                if let Some(o) = owners.as_deref_mut() {
                    o.push(tid);
                }
            }
        }
    }
    out
}

fn face_pts(mesh: &Mesh, f: &[usize; 3]) -> [P3; 3] {
    [mesh.pl[f[0]], mesh.pl[f[1]], mesh.pl[f[2]]]
}

/// The point that sees the faces of `boundary` from inside with the largest margin, with the
/// margin of each face.
pub fn kernel_point(mesh: &Mesh, boundary: &[[usize; 3]]) -> Option<(P3, Vec<f64>)> {
    let f: Vec<[P3; 3]> = boundary.iter().map(|b| face_pts(mesh, b)).collect();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for fc in &f {
        for p in fc {
            for m in 0..3 {
                lo[m] = lo[m].min(p[m]);
                hi[m] = hi[m].max(p[m]);
            }
        }
    }
    let mut scale = (0..3).map(|m| hi[m] - lo[m]).fold(0.0, f64::max);
    if scale == 0.0 {
        scale = 1.0;
    }
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let mut g = Vec::with_capacity(f.len());
    let mut a = Vec::with_capacity(f.len());
    let mut nd = Vec::with_capacity(f.len());
    for fc in &f {
        let mut n = cross(&sub(&fc[1], &fc[0]), &sub(&fc[2], &fc[0]));
        let mut l = norm(&n);
        if l == 0.0 {
            l = 1.0;
        }
        n = scl(&n, 1.0 / l);
        let d = dot(&n, &fc[0]);
        // in coordinates relative to c: n . (x - c) - s >= d - n . c
        g.push(n);
        a.push(-(d - dot(&n, &c)));
        nd.push((n, d));
    }
    let r = 1.5 * scale;
    let (x, _) = lp::maximin(&g, &a, [-r; 3], [r; 3])?;
    let p = add(&x, &c);
    let margin = nd.iter().map(|(n, d)| dot(n, &p) - d).collect();
    Some((p, margin))
}

pub fn star_cavity(mesh: &Mesh, cav0: &[usize]) -> Option<(Vec<usize>, P3)> {
    let mut cav: Vec<usize> = cav0.to_vec();
    for _ in 0..10 {
        let mut owners = Vec::new();
        let boundary = cavity_boundary(mesh, &cav, Some(&mut owners));
        let (p, margin) = kernel_point(mesh, &boundary)?;
        let amax = p.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let tol = 1e-9 * (amax + 1.0);
        let mut add_set: Vec<usize> = Vec::new();
        let mut any = false;
        for (m, &mg) in margin.iter().enumerate() {
            if mg <= tol {
                any = true;
                let f = boundary[m];
                let other = mesh.across(owners[m], &key(f[0], f[1], f[2]))?;
                add_set.push(other);
            }
        }
        if !any {
            cav.sort_unstable();
            return Some((cav, p));
        }
        add_set.sort_unstable();
        add_set.dedup();
        for o in add_set {
            if !cav.contains(&o) {
                cav.push(o);
            }
        }
        if cav.len() > 40 {
            return None;
        }
    }
    None
}

pub fn grow_cavity(mesh: &Mesh, seed: usize, level: usize, cap: usize) -> Vec<usize> {
    let mut cav = vec![seed];
    for _ in 0..level {
        let mut add_set: Vec<usize> = Vec::new();
        for &tid in &cav {
            let t = mesh.tets[tid];
            for f in 0..4 {
                if let Some(o) = mesh.across(tid, &tet_key(&t, f)) {
                    if !cav.contains(&o) {
                        add_set.push(o);
                    }
                }
            }
        }
        add_set.sort_unstable();
        add_set.dedup();
        cav.extend(add_set);
        if cav.len() > cap {
            break;
        }
    }
    cav.sort_unstable();
    cav
}

/// Smallest dihedral angle of the tets `face + point` for each candidate (-1 where a face is not
/// seen from its inner side).
pub fn score_points(faces: &[[P3; 3]], cands: &[P3]) -> Vec<f64> {
    let mut scale = 1e-300f64;
    for f in faces {
        for p in f {
            for m in 0..3 {
                scale = scale.max(p[m].abs());
            }
        }
    }
    for p in cands {
        for m in 0..3 {
            scale = scale.max(p[m].abs());
        }
    }
    cands
        .iter()
        .map(|c| {
            let mut s = f64::INFINITY;
            for f in faces {
                let t = [f[0], f[1], f[2], *c];
                let v = if det6(&t) > 1e-12 * scale.powi(3) { min_angle(&t) } else { -1.0 };
                s = s.min(v);
            }
            s
        })
        .collect()
}

fn fixed_face_angles(faces: &[[P3; 3]]) -> impl FnMut(&[P3]) -> Vec<Vec<f64>> + '_ {
    move |trial: &[P3]| {
        trial
            .iter()
            .map(|c| {
                let mut out = Vec::with_capacity(6 * faces.len());
                for f in faces {
                    out.extend_from_slice(&positive_angles(&[f[0], f[1], f[2], *c]));
                }
                out
            })
            .collect()
    }
}

fn mean_edge(faces: &[[P3; 3]]) -> f64 {
    faces.iter().map(|f| norm(&sub(&f[1], &f[0]))).sum::<f64>() / faces.len() as f64
}

fn all_inward(mesh: &Mesh, boundary: &[[usize; 3]], p: &P3) -> bool {
    boundary.iter().all(|f| orient(&mesh.pl[f[0]], &mesh.pl[f[1]], &mesh.pl[f[2]], p) > 0)
}

pub fn optimise_point(
    mesh: &Mesh,
    boundary: &[[usize; 3]],
    cav: &[usize],
    start: Option<P3>,
) -> (Option<P3>, f64) {
    let faces: Vec<[P3; 3]> = boundary.iter().map(|b| face_pts(mesh, b)).collect();
    let mut nodes: Vec<usize> = boundary.iter().flat_map(|f| f.iter().cloned()).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let pts: Vec<P3> = nodes.iter().map(|&v| mesh.pl[v]).collect();
    let fmeans: Vec<P3> = faces.iter().map(|f| mean(f)).collect();
    let mut cands = vec![mean(&pts), mean(&fmeans)];
    for &t in cav {
        cands.push(mean(&mesh.corners(&mesh.tets[t])));
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for &t in cav {
        for &a in &mesh.tets[t] {
            for &b in &mesh.tets[t] {
                if a < b {
                    pairs.push((a, b));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    for (a, b) in pairs {
        cands.push(scl(&add(&mesh.pl[a], &mesh.pl[b]), 0.5));
    }
    cands.extend(fmeans.iter().cloned());
    if let Some(s) = start {
        cands.push(s);
    }
    let score = score_points(&faces, &cands);
    let smax = score.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if smax < 0.0 {
        return (None, -1.0);
    }
    let scale = mean_edge(&faces);
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|&x, &y| score[y].partial_cmp(&score[x]).unwrap_or(std::cmp::Ordering::Equal));
    let mut best_pos: Option<P3> = None;
    let mut best = -1.0;
    for &k in order.iter().take(2) {
        if score[k] < 0.0 {
            break;
        }
        let mut fnc = fixed_face_angles(&faces);
        let mut exact = |p: &P3| all_inward(mesh, boundary, p);
        let (pos, val) = maximin_ascent(&mut fnc, cands[k], scale, score[k], &mut exact, 6);
        let (pos, val) = match pos {
            Some(p) => (p, val),
            None => (cands[k], score[k]),
        };
        if val > best {
            best_pos = Some(pos);
            best = val;
        }
    }
    (best_pos, best)
}

pub fn insert_in_cavity(mesh: &mut Mesh, cav0: &[usize]) -> Option<(Vec<usize>, f64)> {
    let (cav, start) = star_cavity(mesh, cav0)?;
    let old_min = star_min(mesh, &cav);
    let boundary = cavity_boundary(mesh, &cav, None);
    let (pos, best) = optimise_point(mesh, &boundary, &cav, Some(start));
    let p = pos?;
    if best <= old_min + MIN_GAIN {
        return None;
    }
    if !all_inward(mesh, &boundary, &p) {
        return None;
    }
    let idx = mesh.pl.len();
    let new: Vec<Tet> = boundary.iter().map(|f| [f[0], f[1], f[2], idx]).collect();
    mesh.add_point(p);
    let new_min = new.iter().map(|t| min_angle(&mesh.corners(t))).fold(f64::INFINITY, f64::min);
    let corners: Vec<[P3; 4]> = new.iter().map(|t| mesh.corners(t)).collect();
    if new_min <= old_min + MIN_GAIN || mesh.oversizes(&cav, &corners) {
        mesh.drop_last_point();
        return None;
    }
    Some((mesh.replace(&cav, &new, None), new_min))
}

pub fn insert_apex(mesh: &mut Mesh, tid: usize) -> Option<(Vec<usize>, f64)> {
    let t = mesh.tets[tid];
    let mut best: Option<(f64, P3, Vec<usize>, Vec<[usize; 3]>)> = None;
    for &[i, j, k] in INWARD.iter() {
        let (a, b, c) = (mesh.pl[t[i]], mesh.pl[t[j]], mesh.pl[t[k]]);
        let mut n = cross(&sub(&b, &a), &sub(&c, &a));
        let nn = norm(&n);
        if nn == 0.0 {
            continue;
        }
        n = scl(&n, 1.0 / nn);
        let edge = (norm(&sub(&b, &a)) + norm(&sub(&c, &b)) + norm(&sub(&a, &c))) / 3.0;
        let centre = scl(&add(&add(&a, &b), &c), 1.0 / 3.0);
        for side in [1.0, -1.0] {
            for f in [0.8, 0.5, 0.3] {
                let p = add(&centre, &scl(&n, side * f * (2.0f64 / 3.0).sqrt() * edge));
                let Some((cav, boundary)) = mesh.cavity(p, tid, 400) else {
                    continue;
                };
                let faces: Vec<[P3; 3]> = boundary.iter().map(|b| face_pts(mesh, b)).collect();
                let score = score_points(&faces, &[p])[0];
                if best.as_ref().map_or(true, |b| score > b.0) {
                    best = Some((score, p, cav, boundary));
                }
            }
        }
    }
    let (score, mut p, cav, boundary) = best?;
    if score < 0.0 {
        return None;
    }
    let old_min = star_min(mesh, &cav);
    if score <= old_min + MIN_GAIN {
        let faces: Vec<[P3; 3]> = boundary.iter().map(|b| face_pts(mesh, b)).collect();
        let scale = mean_edge(&faces);
        let mut fnc = fixed_face_angles(&faces);
        let meshref: &Mesh = mesh;
        let mut exact = |x: &P3| all_inward(meshref, &boundary, x);
        let (pos, val) = maximin_ascent(&mut fnc, p, scale, score, &mut exact, 6);
        match pos {
            Some(q) if val > old_min + MIN_GAIN => p = q,
            _ => return None,
        }
    }
    let idx = mesh.pl.len();
    let new: Vec<Tet> = boundary.iter().map(|f| [f[0], f[1], f[2], idx]).collect();
    mesh.add_point(p);
    let new_min = new.iter().map(|t| min_angle(&mesh.corners(t))).fold(f64::INFINITY, f64::min);
    let positive = new.iter().all(|t| {
        let c = mesh.corners(t);
        orient(&c[0], &c[1], &c[2], &c[3]) > 0
    });
    let corners: Vec<[P3; 4]> = new.iter().map(|t| mesh.corners(t)).collect();
    if new_min <= old_min + MIN_GAIN || !positive || mesh.oversizes(&cav, &corners) {
        mesh.drop_last_point();
        return None;
    }
    Some((mesh.replace(&cav, &new, None), new_min))
}

// -- re-triangulating a cavity by its Delaunay mesh ----------------------------

pub struct Remeshed {
    pub tets: Vec<Tet>,
    pub points: Vec<P3>,
}

pub fn remesh_cavity(mesh: &Mesh, cav: &[usize], seeds: &[P3]) -> Option<Remeshed> {
    let boundary = cavity_boundary(mesh, cav, None);
    let mut nodes: Vec<usize> = boundary.iter().flat_map(|f| f.iter().cloned()).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let nn = nodes.len();
    let mut coords: Vec<P3> = nodes.iter().map(|&v| mesh.pl[v]).collect();
    coords.extend_from_slice(seeds);
    let simp = delaunay(&coords)?;
    let mut tets: Vec<Tet> = Vec::with_capacity(simp.len());
    for s in simp {
        let sign = orient(&coords[s[0]], &coords[s[1]], &coords[s[2]], &coords[s[3]]);
        if sign == 0 {
            return None;
        }
        tets.push(if sign > 0 { s } else { [s[0], s[1], s[3], s[2]] });
    }
    let mut faces: FxMap<Key, Vec<usize>> = FxMap::default();
    for (n, t) in tets.iter().enumerate() {
        for f in 0..4 {
            faces.entry(tet_key(t, f)).or_default().push(n);
        }
    }
    let local = |v: usize| nodes.binary_search(&v).unwrap();
    let wall: FxSet<Key> = boundary.iter().map(|f| key(local(f[0]), local(f[1]), local(f[2]))).collect();
    if !wall.iter().all(|k| faces.contains_key(k)) {
        return None;
    }
    let mut todo: Vec<usize> = Vec::new();
    for f in &boundary {
        let (a, b, c) = (local(f[0]), local(f[1]), local(f[2]));
        for &n in &faces[&key(a, b, c)] {
            let w = *tets[n].iter().find(|&&i| i != a && i != b && i != c)?;
            if orient(&coords[a], &coords[b], &coords[c], &coords[w]) > 0 {
                todo.push(n);
            }
        }
    }
    let mut inside: FxSet<usize> = todo.iter().cloned().collect();
    while let Some(n) = todo.pop() {
        let t = tets[n];
        for f in 0..4 {
            let kk = tet_key(&t, f);
            if wall.contains(&kk) {
                continue;
            }
            for &m in &faces[&kk] {
                if inside.insert(m) {
                    todo.push(m);
                }
            }
        }
    }
    let mut chosen_ids: Vec<usize> = inside.into_iter().collect();
    chosen_ids.sort_unstable();
    let chosen: Vec<Tet> = chosen_ids.iter().map(|&n| tets[n]).collect();
    if chosen.is_empty() {
        return None;
    }
    // the chosen tets must close up: wall faces once, every other face twice
    let mut count: FxMap<Key, u32> = FxMap::default();
    for t in &chosen {
        for f in 0..4 {
            *count.entry(tet_key(t, f)).or_insert(0) += 1;
        }
    }
    for (k, &c) in &count {
        if c != if wall.contains(k) { 1 } else { 2 } {
            return None;
        }
    }
    let vol: f64 = chosen.iter().map(|t| volume(&[coords[t[0]], coords[t[1]], coords[t[2]], coords[t[3]]])).sum();
    let old: f64 = cav.iter().map(|&t| mesh.info[t][5]).sum();
    if (vol - old).abs() > 1e-9 * vol.abs() {
        return None;
    }
    let mut used: Vec<usize> = chosen.iter().flat_map(|t| t.iter().cloned()).filter(|&i| i >= nn).collect();
    used.sort_unstable();
    used.dedup();
    let base = mesh.pl.len();
    let glob = |i: usize| -> usize {
        if i < nn {
            nodes[i]
        } else {
            base + used.binary_search(&i).unwrap()
        }
    };
    Some(Remeshed {
        tets: chosen.iter().map(|t| [glob(t[0]), glob(t[1]), glob(t[2]), glob(t[3])]).collect(),
        points: used.iter().map(|&i| coords[i]).collect(),
    })
}

/// Smallest angle of the remeshed tets (positions of the new nodes included).
pub fn remeshed_min(mesh: &Mesh, r: &Remeshed) -> f64 {
    let pt = |x: usize| if x < mesh.pl.len() { mesh.pl[x] } else { r.points[x - mesh.pl.len()] };
    r.tets
        .iter()
        .map(|t| min_angle(&[pt(t[0]), pt(t[1]), pt(t[2]), pt(t[3])]))
        .fold(f64::INFINITY, f64::min)
}

/// Apply a remeshing if its smallest angle beats `old_min` and volumes check out.
pub fn apply_remeshed(mesh: &mut Mesh, cav: &[usize], r: &Remeshed, old_min: f64) -> Option<Vec<usize>> {
    let np = mesh.pl.len();
    let pt = |x: usize| if x < np { mesh.pl[x] } else { r.points[x - np] };
    let new_min = remeshed_min(mesh, r);
    if new_min <= old_min + MIN_GAIN {
        return None;
    }
    let vol_old: f64 = cav.iter().map(|&t| mesh.info[t][5]).sum();
    let vols: Vec<f64> =
        r.tets.iter().map(|t| volume(&[pt(t[0]), pt(t[1]), pt(t[2]), pt(t[3])])).collect();
    let vol_new: f64 = vols.iter().sum();
    if (vol_new - vol_old).abs() > 1e-9 * vol_old.abs() || vols.iter().any(|&v| v <= 0.0) {
        return None;
    }
    let corners: Vec<[P3; 4]> =
        r.tets.iter().map(|t| [pt(t[0]), pt(t[1]), pt(t[2]), pt(t[3])]).collect();
    if mesh.oversizes(cav, &corners) {
        return None;
    }
    for p in &r.points {
        mesh.add_point(*p);
    }
    Some(mesh.replace(cav, &r.tets, None))
}
