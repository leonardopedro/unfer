use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;

struct Ctx {
    phi: DMatrix<C>,
    wall: DMatrix<C>,
    reg: DMatrix<C>,
    kh: DMatrix<C>,
    kf: DMatrix<C>,
    m: usize,
    dt: f64,
    initial: DVector<C>,
}

impl Ctx {
    fn w_with_reg(&self, wall: &DMatrix<C>, x: &[C], reg: &DMatrix<C>) -> C {
        let m = self.m;
        let dt = self.dt;
        let mut lp = vec![C::new(0.0, 0.0); m];
        let mut lm = vec![C::new(0.0, 0.0); m];
        for j in 0..m {
            lp[j] = x[j] + x[m + j] * C::new(0.5, 0.0);
            lm[j] = x[j] - x[m + j] * C::new(0.5, 0.0);
        }
        let branch = |lams: &[C]| -> DVector<C> {
            let mut v = &self.kh * &self.initial;
            for j in 0..m {
                let mat = (wall + reg - &self.phi * lams[j]) * C::new(0.0, -dt);
                v = mat.exp() * &v;
                v = if j + 1 == m { &self.kh * &v } else { &self.kf * &v };
            }
            v
        };
        let up = branch(&lp);
        let um = branch(&lm);
        let z: C = um.iter().zip(up.iter()).map(|(a, b)| a.conj() * b).sum();
        -C::i() * z.ln()
    }
    fn w(&self, x: &[C]) -> C { self.w_with_reg(&self.wall, x, &self.reg) }
    fn grad(&self, x: &[C], h: f64) -> Vec<C> {
        let n = 2 * self.m;
        (0..n).map(|i| {
            let mut xp = x.to_vec(); let mut xm = x.to_vec();
            xp[i] += C::new(h, 0.0); xm[i] -= C::new(h, 0.0);
            (self.w(&xp) - self.w(&xm)) / C::new(2.0 * h, 0.0)
        }).collect()
    }
    fn hess(&self, x: &[C], h: f64) -> DMatrix<C> {
        let n = 2 * self.m;
        let w0 = self.w(x);
        let mut g = DMatrix::<C>::zeros(n, n);
        for a in 0..n { for b in 0..n {
            if a == b {
                let mut xp = x.to_vec(); let mut xm = x.to_vec();
                xp[a] += C::new(h, 0.0); xm[a] -= C::new(h, 0.0);
                g[(a, b)] = (self.w(&xp) - w0 * C::new(2.0, 0.0) + self.w(&xm)) / C::new(h * h, 0.0);
            } else {
                let mut xpp = x.to_vec(); let mut xpm = x.to_vec(); let mut xmp = x.to_vec(); let mut xmm = x.to_vec();
                xpp[a] += C::new(h,0.0); xpp[b] += C::new(h,0.0);
                xpm[a] += C::new(h,0.0); xpm[b] -= C::new(h,0.0);
                xmp[a] -= C::new(h,0.0); xmp[b] += C::new(h,0.0);
                xmm[a] -= C::new(h,0.0); xmm[b] -= C::new(h,0.0);
                g[(a, b)] = (self.w(&xpp) - self.w(&xpm) - self.w(&xmp) + self.w(&xmm)) / C::new(4.0 * h * h, 0.0);
            }
        }}
        g
    }
}

#[test]
fn probe_eom_matched() {
    let deg = 4_usize;
    let n_basis = deg + 1;
    let mut q = DMatrix::<C>::zeros(n_basis, n_basis);
    for n in 0..deg {
        q[(n, n + 1)] = C::new(((n + 1) as f64).sqrt(), 0.0);
        q[(n + 1, n)] = C::new(((n + 1) as f64).sqrt(), 0.0);
    }
    let phi = q.clone();
    let q2 = &phi * &phi;
    let v = 1.0_f64;
    let lam = 1.0_f64;
    let wall = (&q2 - DMatrix::<C>::identity(n_basis, n_basis) * C::new(v * v, 0.0))
        * (&q2 - DMatrix::<C>::identity(n_basis, n_basis) * C::new(v * v, 0.0))
        * C::new(lam / 4.0, 0.0);
    let mut a = DMatrix::<C>::zeros(n_basis, n_basis);
    for n in 0..deg { a[(n, n + 1)] = C::new(((n + 1) as f64).sqrt(), 0.0); }
    let p = (a.transpose() - &a) * C::new(0.0, 0.5);
    let kin = &p * &p * C::new(0.5, 0.0);
    let kappa = 1.0_f64;
    let m = 2_usize;
    let dt = 0.025_f64;
    let reg = &q2 * C::new(0.5 * kappa * kappa, 0.0);
    let mut initial = DVector::<C>::zeros(n_basis);
    initial[0] = C::new(1.0, 0.0);
    initial[1] = C::new(0.4, 0.0);
    let norm = initial.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    initial = initial / C::new(norm, 0.0);
    let kh = (kin.clone() * C::new(0.0, -dt * 0.5)).exp();
    let kf = (kin.clone() * C::new(0.0, -dt)).exp();
    let ctx = Ctx { phi: phi.clone(), wall, reg: reg.clone(), kh, kf, m, dt, initial };
    let n = 2 * m;
    let h = 1e-3_f64;
    let hk = 1e-4_f64;
    let mut x = vec![C::new(0.0, 0.0); n];
    let phi_at_zero = ctx.grad(&x, h);
    let target: Vec<C> = (0..n).map(|i| if i < m { C::new(0.0,0.0) } else { phi_at_zero[i] }).collect();
    eprintln!("start newton");
    for _iter in 0..30 {
        let f = ctx.grad(&x, h);
        let maxr = (0..n).map(|i| (f[i] - target[i]).norm()).fold(0.0_f64, f64::max);
        if maxr < 1e-13 { break; }
        let jac = ctx.hess(&x, h);
        let mut r = DVector::<C>::zeros(n);
        for i in 0..n { r[i] = f[i] - target[i]; }
        eprintln!("iter {_iter} maxr={maxr:.3e}");
        let dx = jac.lu().solve(&r).unwrap();
        for i in 0..n { x[i] -= dx[i]; }
        if maxr < 1e-12 { break; }
        if _iter >= 29 { break; }
    }
    eprintln!("newton done");
    let phi_vec = ctx.grad(&x, h);
    let g = ctx.hess(&x, h);
    let ginv = g.clone().try_inverse().unwrap();
    let sv: Vec<f64> = g.clone().svd(false, false).singular_values.iter().copied().collect();
    let mp = Ctx { reg: &q2 * C::new(0.5*(kappa+hk)*(kappa+hk), 0.0), ..Ctx{ phi: ctx.phi.clone(), wall: ctx.wall.clone(), reg: ctx.reg.clone(), kh: ctx.kh.clone(), kf: ctx.kf.clone(), m, dt, initial: ctx.initial.clone() } };
    let mm = Ctx { reg: &q2 * C::new(0.5*(kappa-hk)*(kappa-hk), 0.0), ..Ctx{ phi: ctx.phi.clone(), wall: ctx.wall.clone(), reg: ctx.reg.clone(), kh: ctx.kh.clone(), kf: ctx.kf.clone(), m, dt, initial: ctx.initial.clone() } };
    let fp = mp.grad(&x, h);
    let fm = mm.grad(&x, h);
    let mut dphi = vec![C::new(0.0,0.0); n];
    for i in 0..n { dphi[i] = (fp[i]-fm[i])/C::new(2.0*hk,0.0); }
    let dxdk = &ginv * DVector::from_vec(dphi.clone());
    let mut rdot = DMatrix::<C>::zeros(n, n);
    for i in 0..m { rdot[(i,m+i)] = C::new(2.0*kappa/dt,0.0); rdot[(m+i,i)] = C::new(2.0*kappa/dt,0.0); }
    let w3_at = |a: usize, b: usize, c: usize, hh: f64| -> C {
        let mut xp = x.clone(); let mut xm = x.clone();
        xp[c] += C::new(hh,0.0); xm[c] -= C::new(hh,0.0);
        let gp = ctx.hess(&xp, hh);
        let gm = ctx.hess(&xm, hh);
        (gp[(a,b)] - gm[(a,b)]) / C::new(2.0*hh,0.0)
    };
    eprintln!("start w3");
    for k in 0..1 {
        let mut tr = C::new(0.0,0.0);
        for a in 0..n { for b in 0..n { for mm_i in 0..n {
            let w3 = w3_at(b, a, mm_i, hk);
            tr += rdot[(a,b)] * ginv[(mm_i,k)] * w3;
        }}}
        let trace = C::new(0.0,0.5) * tr;
        let ltotal = -dxdk[k] + C::new(2.0*kappa/dt, 0.0) * phi_vec[m+k];
        println!("k={k} trace={trace:?} ltotal={ltotal:?} gap={:e}", (trace-ltotal).norm());
    }
    eprintln!("G sv={sv:?}");
    println!("phi={phi_vec:?}");
}
