// Temporary probe for the IN3 staggered vertex-trace identity.
use nalgebra::{DMatrix, DVector};
use nested_fock_algebra::exact_inner::{
    ActionLimits, InnerExpr, JointInnerBasis, JointOuterBasis, NestedVector,
};
use nested_fock_algebra::phi4_momentum::ScalarMomCont;
use num_complex::Complex64 as C;
use std::collections::{BTreeMap, BTreeSet};

fn contour_window(max_degree: u32) -> BTreeSet<JointOuterBasis> {
    // Rectangular product window: full degree in the field mode, even
    // momentum occupations {0, 2} in each spatial mode.  This is a tensor
    // product window, so the coordinate operators on different modes commute
    // exactly and the matched time-sliced action factorizes.
    let mut labels = BTreeSet::new();
    for n0 in 0..=max_degree {
        for n1 in [0u32, 2] {
            for n2 in [0u32, 2] {
                for n3 in [0u32, 2] {
                    let occupations = [n0, n1, n2, n3];
                    let inner = JointInnerBasis::new(
                        occupations.iter().enumerate().map(|(mode, &n)| (mode as u32, n)),
                        [],
                    )
                    .expect("valid occupations");
                    labels.insert(JointOuterBasis::bosonic([(inner, 1)]).expect("bosonic label"));
                }
            }
        }
    }
    labels
}

fn in3_dense_operator(
    h: &InnerExpr,
    labels: &[JointOuterBasis],
    index: &BTreeMap<JointOuterBasis, usize>,
) -> DMatrix<C> {
    let n = labels.len();
    let mut m = DMatrix::<C>::zeros(n, n);
    for (j, basis) in labels.iter().enumerate() {
        let seed = NestedVector::from([(basis.clone(), C::new(1.0, 0.0))]);
        let image = h.d_gamma(&seed, ActionLimits::default()).expect("dGamma");
        for (target, amp) in image {
            if let Some(&i) = index.get(&target) {
                m[(i, j)] += amp;
            }
        }
    }
    m
}

fn in3_dense_state(
    state: &NestedVector,
    labels: &[JointOuterBasis],
    index: &BTreeMap<JointOuterBasis, usize>,
) -> DVector<C> {
    let mut v = DVector::<C>::zeros(labels.len());
    for (label, amp) in state {
        if let Some(&i) = index.get(label) {
            v[i] += *amp;
        }
    }
    v
}

struct Strang {
    potential_base: DMatrix<C>,
    phi_op: DMatrix<C>,
    kinetic: Vec<DMatrix<C>>,
    initial: DVector<C>,
    m: usize,
    dt: f64,
}

impl Strang {
    fn new(
        model: &ScalarMomCont,
        labels: &[JointOuterBasis],
        index: &BTreeMap<JointOuterBasis, usize>,
        initial: &DVector<C>,
        kappa: f64,
        m: usize,
        t_total: f64,
    ) -> Self {
        let phi_expr = InnerExpr::coordinate(0).scaled(C::new(model.width_phi, 0.0));
        let phi_op = in3_dense_operator(&phi_expr, labels, index);
        let p0 = InnerExpr::momentum(0);
        let kinetic_expr = InnerExpr::Product(vec![p0.clone(), p0]);
        let kinetic_mat = in3_dense_operator(&kinetic_expr, labels, index)
            * C::new(0.5 / (model.width_phi * model.width_phi), 0.0);
        // Build the potential directly from matrix products so that every piece
        // commutes with the field operator and the discrete path sum factorizes.
        let id = DMatrix::<C>::identity(labels.len(), labels.len());
        let phi2 = &phi_op * &phi_op;
        let wall = (&phi2 - &id * C::new(model.v * model.v, 0.0))
            * (&phi2 - &id * C::new(model.v * model.v, 0.0))
            * C::new(model.lam / 4.0, 0.0);
        let mut gradient = DMatrix::<C>::zeros(labels.len(), labels.len());
        for r in 1..4u32 {
            let qr = InnerExpr::coordinate(r);
            let qr2 = in3_dense_operator(&InnerExpr::Product(vec![qr.clone(), qr]), labels, index);
            gradient += &qr2 * &phi2 * C::new(0.5 * model.width_k * model.width_k, 0.0);
        }
        let potential_base = wall + gradient + &phi2 * C::new(0.5 * kappa * kappa, 0.0);
        { let comm = &phi_op * &potential_base - &potential_base * &phi_op; eprintln!("commutator norm {:.3e}", comm.norm()); }
        let dt = t_total / m as f64;
        let kinetic = vec![
            (kinetic_mat.clone() * C::new(0.0, -dt * 0.5)).exp(),
            (kinetic_mat.clone() * C::new(0.0, -dt * 0.5)).exp(),
        ];
        Self {
            potential_base,
            phi_op,
            kinetic,
            initial: initial.clone(),
            m,
            dt,
        }
    }

    fn branch(&self, lams: &[C]) -> DVector<C> {
        let mut v = &self.kinetic[0] * &self.initial;
        for j in 0..self.m {
            let mat = (&self.potential_base - &self.phi_op * lams[j]) * C::new(0.0, -self.dt);
            v = mat.exp() * &v;
            let kin = if j + 1 == self.m {
                &self.kinetic[0]
            } else {
                &((&self.kinetic[0]) * (&self.kinetic[0]))
            };
            v = kin * &v;
        }
        v
    }

    fn w_x(&self, x: &[C]) -> C {
        let mut lp = vec![C::new(0.0, 0.0); self.m];
        let mut lm = vec![C::new(0.0, 0.0); self.m];
        for j in 0..self.m {
            let jc = x[j];
            let jq = x[self.m + j];
            lp[j] = jc + jq * C::new(0.5, 0.0);
            lm[j] = jc - jq * C::new(0.5, 0.0);
        }
        let up = self.branch(&lp);
        let um = self.branch(&lm);
        let z: C = um.iter().zip(up.iter()).map(|(a, b)| a.conj() * b).sum();
        -C::i() * z.ln()
    }

    fn phi(&self, x: &[C], h: f64) -> Vec<C> {
        let n = 2 * self.m;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[i] += C::new(h, 0.0);
            xm[i] -= C::new(h, 0.0);
            out.push((self.w_x(&xp) - self.w_x(&xm)) / C::new(2.0 * h, 0.0));
        }
        out
    }
}

fn f_real(st: &Strang, z: &DVector<f64>, target: &[C], h: f64) -> DVector<f64> {
    let n = 2 * st.m;
    let x: Vec<C> = (0..n).map(|i| C::new(z[i], z[n + i])).collect();
    let phi = st.phi(&x, h);
    let mut f = DVector::<f64>::zeros(2 * n);
    for i in 0..n {
        f[i] = phi[i].re - target[i].re;
        f[n + i] = phi[i].im - target[i].im;
    }
    f
}

#[test]
fn probe_strang_identity() {
    let degree = 4_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();
    let initial_nested = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
    let initial = in3_dense_state(&initial_nested, &labels, &index);
    let kappa = 1.0_f64;
    let m = 2_usize;
    let n = 2 * m;
    let t_total = 0.05_f64;
    let dt = t_total / m as f64;
    let h = 1e-3_f64;
    let h_k = 1e-4_f64;
    let st = Strang::new(&model, &labels, &index, &initial, kappa, m, t_total);
    let x0 = vec![C::new(0.0, 0.0); n];
    let phi0 = st.phi(&x0, h);
    let mut target = vec![C::new(0.0, 0.0); n];
    for i in 0..m {
        target[m + i] = phi0[m + i];
    }

    let delta = 1e-5_f64;
    let mut z = DVector::<f64>::zeros(2 * n);
    for _iter in 0..60 {
        let f = f_real(&st, &z, &target, h);
        let fmax = f.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if fmax < 1e-10 {
            break;
        }
        let mut jac = DMatrix::<f64>::zeros(2 * n, 2 * n);
        for c in 0..2 * n {
            let mut zp = z.clone();
            zp[c] += delta;
            let fp = f_real(&st, &zp, &target, h);
            for r in 0..2 * n {
                jac[(r, c)] = (fp[r] - f[r]) / delta;
            }
        }
        let rhs = -&f;
        let dz = jac.clone().lu().solve(&rhs).unwrap_or_else(|| {
            let jt = jac.transpose();
            let mut normal = &jt * &jac;
            for i in 0..2 * n {
                normal[(i, i)] += 1e-8;
            }
            normal.lu().solve(&(&jt * rhs)).expect("solve")
        });
        let f0 = f.norm();
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..30 {
            let zn = &z + &dz * alpha;
            let fnorm = f_real(&st, &zn, &target, h).norm();
            if fnorm < f0 {
                z = zn;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let x: Vec<C> = (0..n).map(|i| C::new(z[i], z[n + i])).collect();
    let phi = st.phi(&x, h);
    let resid = phi
        .iter()
        .zip(target.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    println!("strang background resid={resid:.3e} phi_q={:.3e}", (0..m)
        .map(|i| phi[i].norm())
        .fold(0.0_f64, f64::max));

    let w0 = st.w_x(&x);
    let mut g = DMatrix::<C>::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            if a == b {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[a] += C::new(h, 0.0);
                xm[a] -= C::new(h, 0.0);
                g[(a, b)] = (st.w_x(&xp) - w0 * C::new(2.0, 0.0) + st.w_x(&xm))
                    / C::new(h * h, 0.0);
            } else {
                let mut xpp = x.clone();
                let mut xpm = x.clone();
                let mut xmp = x.clone();
                let mut xmm = x.clone();
                xpp[a] += C::new(h, 0.0);
                xpp[b] += C::new(h, 0.0);
                xpm[a] += C::new(h, 0.0);
                xpm[b] -= C::new(h, 0.0);
                xmp[a] -= C::new(h, 0.0);
                xmp[b] += C::new(h, 0.0);
                xmm[a] -= C::new(h, 0.0);
                xmm[b] -= C::new(h, 0.0);
                g[(a, b)] = (st.w_x(&xpp) - st.w_x(&xpm) - st.w_x(&xmp) + st.w_x(&xmm))
                    / C::new(4.0 * h * h, 0.0);
            }
        }
    }
    let ginv = g.clone().try_inverse().expect("hessian invertible");
    let mut w3 = vec![vec![vec![C::new(0.0, 0.0); n]; n]; n];
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                let mut sum = C::new(0.0, 0.0);
                for &sa in &[-1.0_f64, 1.0] {
                    for &sb in &[-1.0_f64, 1.0] {
                        for &sc in &[-1.0_f64, 1.0] {
                            let mut zp = x.clone();
                            zp[a] += C::new(sa * h, 0.0);
                            zp[b] += C::new(sb * h, 0.0);
                            zp[c] += C::new(sc * h, 0.0);
                            sum += st.w_x(&zp) * C::new(sa * sb * sc, 0.0);
                        }
                    }
                }
                w3[a][b][c] = sum / C::new(8.0 * h * h * h, 0.0);
            }
        }
    }
    let mut rdot = DMatrix::<C>::zeros(n, n);
    for i in 0..m {
        rdot[(i, m + i)] = C::new(2.0 * kappa / dt, 0.0);
        rdot[(m + i, i)] = C::new(2.0 * kappa / dt, 0.0);
    }
    let mut trace = vec![C::new(0.0, 0.0); m];
    for k in 0..m {
        let mut dg = DMatrix::<C>::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                let mut val = C::new(0.0, 0.0);
                for mm in 0..n {
                    val += ginv[(mm, k)] * w3[a][b][mm];
                }
                dg[(a, b)] = val;
            }
        }
        let mut tr = C::new(0.0, 0.0);
        for a in 0..n {
            for b in 0..n {
                tr += rdot[(a, b)] * dg[(b, a)];
            }
        }
        trace[k] = C::new(0.0, 0.5) * tr;
    }
    let st_p = Strang::new(&model, &labels, &index, &initial, kappa + h_k, m, t_total);
    let st_m = Strang::new(&model, &labels, &index, &initial, kappa - h_k, m, t_total);
    let phi_p = st_p.phi(&x, h);
    let phi_m = st_m.phi(&x, h);
    let dphi_dk = DVector::<C>::from_vec(
        (0..n)
            .map(|i| (phi_p[i] - phi_m[i]) / C::new(2.0 * h_k, 0.0))
            .collect(),
    );
    let dxdk = -&ginv * &dphi_dk;
    let mut l_total = vec![C::new(0.0, 0.0); m];
    for k in 0..m {
        l_total[k] = -dxdk[k] + C::new(2.0 * kappa / dt, 0.0) * phi[m + k];
    }
    let gap = (0..m)
        .map(|k| (trace[k] - l_total[k]).norm() / l_total[k].norm().max(1e-30))
        .fold(0.0_f64, f64::max);
    println!("STRANG trace={trace:?} L={l_total:?} gap={gap:.3e}");
    // Also print G singular values.
    let sv = g.clone().svd(false, false).singular_values;
    println!("G singular values: {:?}", sv.as_slice());
}

#[test]
fn probe_wetterich_identity() {
    let degree = 4_u32;
    let model = ScalarMomCont::unit();
    let window = contour_window(degree);
    let labels: Vec<JointOuterBasis> = window.iter().cloned().collect();
    let index: BTreeMap<JointOuterBasis, usize> = labels
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, basis)| (basis, i))
        .collect();
    let initial_nested = model.one_particle(&[([0, 0, 0, 0], 1.0), ([1, 0, 0, 0], 0.4)]);
    let initial = in3_dense_state(&initial_nested, &labels, &index);
    let kappa = 1.0_f64;
    let m = 2_usize;
    let n = 2 * m;
    let t_total = 0.05_f64;
    let dt = t_total / m as f64;
    let h = 5e-3_f64;
    let h_k = 1e-4_f64;
    let st = Strang::new(&model, &labels, &index, &initial, kappa, m, t_total);
    let st_p = Strang::new(&model, &labels, &index, &initial, kappa + h_k, m, t_total);
    let st_m = Strang::new(&model, &labels, &index, &initial, kappa - h_k, m, t_total);
    let x = vec![C::new(0.05, 0.0), C::new(0.05, 0.0), C::new(0.03, 0.0), C::new(0.03, 0.0)];
    let w0 = st.w_x(&x);
    let dw_dk = (st_p.w_x(&x) - st_m.w_x(&x)) / C::new(2.0 * h_k, 0.0);
    // Hessian G at x=0
    let mut g = DMatrix::<C>::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            if a == b {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[a] += C::new(h, 0.0);
                xm[a] -= C::new(h, 0.0);
                g[(a, b)] = (st.w_x(&xp) - w0 * C::new(2.0, 0.0) + st.w_x(&xm))
                    / C::new(h * h, 0.0);
            } else {
                let mut xpp = x.clone(); let mut xpm = x.clone();
                let mut xmp = x.clone(); let mut xmm = x.clone();
                xpp[a] += C::new(h, 0.0); xpp[b] += C::new(h, 0.0);
                xpm[a] += C::new(h, 0.0); xpm[b] -= C::new(h, 0.0);
                xmp[a] -= C::new(h, 0.0); xmp[b] += C::new(h, 0.0);
                xmm[a] -= C::new(h, 0.0); xmm[b] -= C::new(h, 0.0);
                g[(a, b)] = (st.w_x(&xpp) - st.w_x(&xpm) - st.w_x(&xmp) + st.w_x(&xmm))
                    / C::new(4.0 * h * h, 0.0);
            }
        }
    }
    let mut rdot = DMatrix::<C>::zeros(n, n);
    for i in 0..m {
        rdot[(i, m + i)] = C::new(2.0 * kappa / dt, 0.0);
        rdot[(m + i, i)] = C::new(2.0 * kappa / dt, 0.0);
    }
    // trace of rdot * g
    let mut tr = C::new(0.0, 0.0);
    for a in 0..n { for b in 0..n { tr += rdot[(a, b)] * g[(b, a)]; } }
    let phi = st.phi(&x, h);
    let mut mean = C::new(0.0, 0.0);
    for a in 0..n { for b in 0..n { mean += phi[a] * rdot[(a, b)] * phi[b]; } }
    println!("dW/dk={dw_dk:?}  (i/2)Tr[Rdot G]={:?}  (i/2)phiRphi={:?} sum={:?}",
        C::new(0.0, 0.5) * tr, C::new(0.0, 0.5) * mean,
        C::new(0.0, 0.5) * (tr + mean));
    println!("phi={:?}", phi);
    for a in 0..n { println!("G row {a}: {:?}", (0..n).map(|b| g[(a,b)]).collect::<Vec<_>>()); }
    // Try also rdot = diagonal blocks?
    let mut rdiag = DMatrix::<C>::zeros(n, n);
    for i in 0..m { rdiag[(i, i)] = C::new(2.0 * kappa / dt, 0.0); rdiag[(m + i, m + i)] = C::new(2.0 * kappa / dt, 0.0); }
    let mut trd = C::new(0.0, 0.0);
    for a in 0..n { trd += rdiag[(a, a)] * g[(a, a)]; }
    println!("(i/2)Tr[diag G]={:?}", C::new(0.0, 0.5) * trd);
}
