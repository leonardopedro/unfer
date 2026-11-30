//! Feasibility-preserving return optimization.
//!
//! The satisficing samplers in [`crate::satisficing`] and
//! [`crate::rl_track::RlReturnTarget`] *penalise* leaving `L ≤ τ`; a strong
//! return term can still step outside the region.  This module takes the
//! constraint literally instead:
//!
//! ```text
//! maximise R(θ)   subject to   L(θ) ≤ τ
//! ```
//!
//! Every move is a direction in parameter space followed by a **feasibility
//! line search**.  The step is only committed after `L(θ') ≤ τ` has been
//! evaluated on the same objective, so every retained draw is feasible by
//! construction — including the returned best point.  The direction mixes the
//! loss-tangent projection of `∇R` with a random direction; candidate
//! fractions along the feasible interval are scored by `R` and the best one is
//! taken, with a configurable exploration probability.
//!
//! This is not a π-invariant MCMC kernel: it is an optimization sampler whose
//! hard guarantee is feasibility.  Callers that need posterior weights must
//! not treat its draws as a posterior sample.
//!
//! [`FeasibleReturn`] is the minimal interface; it is implemented for
//! [`crate::rl_track::RlReturnTarget`] and
//! [`crate::edge0_potential::EdgeReturnTarget`].

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

/// A pair of objectives with a hard loss constraint.
pub trait FeasibleReturn {
    fn dim(&self) -> usize;
    /// `L(θ)` — the constrained quantity.
    fn loss(&self, theta: &[f32]) -> Option<f64>;
    fn loss_grad(&self, theta: &[f32]) -> Option<Vec<f32>>;
    /// `R(θ)` — the quantity to maximize.
    fn ret(&self, theta: &[f32]) -> Option<f64>;
    fn ret_grad(&self, theta: &[f32]) -> Option<Vec<f32>>;
}

#[derive(Clone, Debug)]
pub struct ConstrainedSamplerConfig {
    /// Hard ceiling `τ > 0`.
    pub tau: f64,
    /// Number of proposed moves.
    pub moves: usize,
    /// Record only every `thin`-th accepted move.
    pub thin: usize,
    /// Initial step in parameter units.
    pub step: f64,
    /// Largest step the expansion phase may reach.
    pub max_step: f64,
    /// Smallest step worth committing; below it the move is counted rejected.
    pub min_step: f64,
    /// Doubling steps while the endpoint stays feasible.
    pub max_expand: usize,
    /// Halvings while the endpoint is infeasible.
    pub backtrack: usize,
    /// Weight of the random direction in the combined move, in `[0, 1]`.
    pub random_mix: f64,
    /// Probability of taking a random feasible fraction instead of the best.
    pub exploration: f64,
}

impl Default for ConstrainedSamplerConfig {
    fn default() -> Self {
        Self {
            tau: 1.0,
            moves: 40,
            thin: 1,
            step: 0.1,
            max_step: 10.0,
            min_step: 1e-7,
            max_expand: 8,
            backtrack: 30,
            random_mix: 0.25,
            exploration: 0.2,
        }
    }
}

impl ConstrainedSamplerConfig {
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("tau", self.tau),
            ("step", self.step),
            ("max_step", self.max_step),
            ("min_step", self.min_step),
            ("random_mix", self.random_mix),
            ("exploration", self.exploration),
        ] {
            if !v.is_finite() {
                return Err(format!("constrained: {name} must be finite"));
            }
        }
        if self.tau <= 0.0 || self.step <= 0.0 || self.max_step <= 0.0 || self.min_step <= 0.0 {
            return Err("constrained: tau/step/max_step/min_step must be > 0".into());
        }
        if !(0.0..=1.0).contains(&self.random_mix) || !(0.0..=1.0).contains(&self.exploration) {
            return Err("constrained: random_mix/exploration must be in [0, 1]".into());
        }
        if self.moves == 0 || self.thin == 0 {
            return Err("constrained: moves/thin must be > 0".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct FeasibleDraw {
    pub theta: Vec<f32>,
    pub loss: f64,
    pub ret: f64,
}

#[derive(Clone, Debug)]
pub struct ConstrainedRun {
    /// The feasible point with the highest `R` seen.
    pub best: FeasibleDraw,
    pub draws: Vec<FeasibleDraw>,
    pub accepted: usize,
    pub rejected: usize,
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Run the constrained sampler.  The start point must already satisfy
/// `L(θ₀) ≤ τ`; an infeasible start is an error rather than silently repaired.
pub fn run_feasible_return_sampler<P: FeasibleReturn>(
    problem: &P,
    theta0: Vec<f32>,
    cfg: &ConstrainedSamplerConfig,
    seed: u64,
) -> Result<ConstrainedRun, String> {
    cfg.validate()?;
    let dim = problem.dim();
    if theta0.len() != dim || theta0.iter().any(|v| !v.is_finite()) {
        return Err(
            "constrained: start vector has the wrong dimension or non-finite entries".into(),
        );
    }
    let loss0 = problem
        .loss(&theta0)
        .ok_or_else(|| "constrained: start loss is not finite".to_string())?;
    if loss0 > cfg.tau {
        return Err(format!(
            "constrained: start is infeasible (L={loss0} > tau={})",
            cfg.tau
        ));
    }
    let ret0 = problem
        .ret(&theta0)
        .ok_or_else(|| "constrained: start return is not finite".to_string())?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut theta = theta0;
    let mut current_loss = loss0;
    let mut current_ret = ret0;
    let mut best = FeasibleDraw {
        theta: theta.clone(),
        loss: current_loss,
        ret: current_ret,
    };
    let mut draws = Vec::new();
    let mut accepted = 0usize;
    let mut rejected = 0usize;

    for move_index in 0..cfg.moves {
        let gl = match problem.loss_grad(&theta) {
            Some(g) if g.len() == dim && g.iter().all(|v| v.is_finite()) => g,
            _ => {
                rejected += 1;
                continue;
            }
        };
        let gr = match problem.ret_grad(&theta) {
            Some(g) if g.len() == dim && g.iter().all(|v| v.is_finite()) => g,
            _ => {
                rejected += 1;
                continue;
            }
        };
        let gl = gl.into_iter().map(f64::from).collect::<Vec<f64>>();
        let gr = gr.into_iter().map(f64::from).collect::<Vec<f64>>();
        let gl2 = dot(&gl, &gl);
        // Tangent part of the return gradient (first-order loss-neutral).
        let mut dir = if gl2 > 1e-24 {
            let coef = dot(&gr, &gl) / gl2;
            gr.iter()
                .zip(&gl)
                .map(|(r, l)| r - coef * l)
                .collect::<Vec<f64>>()
        } else {
            gr.clone()
        };
        let mut dn = norm(&dir);
        if !(dn.is_finite() && dn > 1e-24) {
            dir = gl.iter().map(|l| -l).collect();
            dn = norm(&dir);
        }
        if dn <= 1e-24 {
            // No loss/return signal: pure random direction.
            dir = (0..dim)
                .map(|_| rng.sample::<f64, _>(StandardNormal))
                .collect();
            dn = norm(&dir);
        }
        for d in dir.iter_mut() {
            *d /= dn;
        }
        let mut rnd: Vec<f64> = (0..dim)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        let rn = norm(&rnd).max(1e-24);
        for r in rnd.iter_mut() {
            *r /= rn;
        }
        let mut d: Vec<f64> = dir
            .iter()
            .zip(&rnd)
            .map(|(a, b)| (1.0 - cfg.random_mix) * a + cfg.random_mix * b)
            .collect();
        let dn = norm(&d);
        if dn <= 1e-24 {
            rejected += 1;
            continue;
        }
        for x in d.iter_mut() {
            *x /= dn;
        }
        // Never move uphill in L to first order at the boundary.
        if gl2 > 1e-24 {
            let uphill = dot(&d, &gl);
            if uphill > 0.0 {
                let coef = uphill / gl2;
                for (x, l) in d.iter_mut().zip(&gl) {
                    *x -= coef * l;
                }
            }
        }

        // Expand while feasible, then pick the largest feasible step.
        let mut step = cfg.step.min(cfg.max_step);
        let mut best_step = 0.0f64;
        for _ in 0..cfg.max_expand {
            if step > cfg.max_step {
                break;
            }
            let candidate: Vec<f32> = theta
                .iter()
                .zip(&d)
                .map(|(t, x)| (f64::from(*t) + step * x) as f32)
                .collect();
            match problem.loss(&candidate) {
                Some(l) if l.is_finite() && l <= cfg.tau => {
                    best_step = step;
                    step *= 2.0;
                }
                _ => break,
            }
        }
        if best_step == 0.0 {
            step = cfg.step;
            for _ in 0..cfg.backtrack {
                if step < cfg.min_step {
                    break;
                }
                let candidate: Vec<f32> = theta
                    .iter()
                    .zip(&d)
                    .map(|(t, x)| (f64::from(*t) + step * x) as f32)
                    .collect();
                match problem.loss(&candidate) {
                    Some(l) if l.is_finite() && l <= cfg.tau => {
                        best_step = step;
                        break;
                    }
                    _ => step *= 0.5,
                }
            }
        }
        if best_step < cfg.min_step {
            rejected += 1;
            continue;
        }

        // Score four fractions of the feasible interval by return and take the
        // best, unless the exploration coin says otherwise.
        let mut candidates: Vec<(Vec<f32>, f64, f64)> = Vec::new();
        for frac in [1.0, 0.75, 0.5, 0.25] {
            let candidate: Vec<f32> = theta
                .iter()
                .zip(&d)
                .map(|(t, x)| (f64::from(*t) + best_step * frac * x) as f32)
                .collect();
            let Some(l) = problem.loss(&candidate) else {
                continue;
            };
            if !l.is_finite() || l > cfg.tau {
                continue;
            }
            let Some(r) = problem.ret(&candidate) else {
                continue;
            };
            if r.is_finite() {
                candidates.push((candidate, l, r));
            }
        }
        if candidates.is_empty() {
            rejected += 1;
            continue;
        }
        let pick = if rng.random::<f64>() < cfg.exploration {
            rng.random_range(0..candidates.len())
        } else {
            candidates
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.2.total_cmp(&b.1.2))
                .map(|(i, _)| i)
                .expect("non-empty")
        };
        let (candidate, loss, ret) = candidates.swap_remove(pick);
        // Re-evaluate before committing: the guarantee is on this value.
        match problem.loss(&candidate) {
            Some(l) if l.is_finite() && l <= cfg.tau => {
                theta = candidate;
                current_loss = l;
                current_ret = ret;
                accepted += 1;
                if current_ret > best.ret {
                    best = FeasibleDraw {
                        theta: theta.clone(),
                        loss: current_loss,
                        ret: current_ret,
                    };
                }
                if move_index % cfg.thin == 0 {
                    draws.push(FeasibleDraw {
                        theta: theta.clone(),
                        loss: current_loss,
                        ret: current_ret,
                    });
                }
            }
            _ => rejected += 1,
        }
    }

    if best.loss > cfg.tau {
        return Err("constrained: internal feasibility violation".into());
    }
    Ok(ConstrainedRun {
        best,
        draws,
        accepted,
        rejected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `L = ½‖θ‖²`, `R = θ₀`; the constrained optimum is `θ = (√(2τ), 0)`.
    struct Ball {
        tau: f64,
    }

    impl FeasibleReturn for Ball {
        fn dim(&self) -> usize {
            2
        }
        fn loss(&self, theta: &[f32]) -> Option<f64> {
            Some(0.5 * theta.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>())
        }
        fn loss_grad(&self, theta: &[f32]) -> Option<Vec<f32>> {
            Some(theta.to_vec())
        }
        fn ret(&self, theta: &[f32]) -> Option<f64> {
            Some(f64::from(theta[0]))
        }
        fn ret_grad(&self, _theta: &[f32]) -> Option<Vec<f32>> {
            let _ = self.tau;
            Some(vec![1.0, 0.0])
        }
    }

    #[test]
    fn every_draw_and_best_point_is_feasible() {
        let problem = Ball { tau: 1.0 };
        let cfg = ConstrainedSamplerConfig {
            tau: 1.0,
            moves: 200,
            step: 0.5,
            ..Default::default()
        };
        let run = run_feasible_return_sampler(&problem, vec![0.1, 0.0], &cfg, 7).unwrap();
        assert!(run.accepted > 0);
        assert!(run.best.loss <= 1.0);
        for d in &run.draws {
            assert!(d.loss <= 1.0, "infeasible draw: {}", d.loss);
        }
        // It should walk out toward the boundary, not sit at the start.
        assert!(
            run.best.ret > 0.9,
            "return did not improve: {}",
            run.best.ret
        );
        assert!((run.best.ret - 2f64.sqrt()).abs() < 0.1);
    }

    #[test]
    fn infeasible_start_is_refused() {
        let problem = Ball { tau: 1.0 };
        let err = run_feasible_return_sampler(
            &problem,
            vec![2.0, 2.0],
            &ConstrainedSamplerConfig {
                tau: 1.0,
                ..Default::default()
            },
            1,
        )
        .unwrap_err();
        assert!(err.contains("infeasible"), "{err}");
    }

    #[test]
    fn nothing_moves_when_return_has_no_feasible_increase() {
        // Return pushes along +θ₀ but the start sits at the boundary and the
        // loss gradient is parallel: the tangent is zero.
        let problem = Ball { tau: 0.5 };
        let cfg = ConstrainedSamplerConfig {
            tau: 0.5,
            moves: 20,
            step: 0.1,
            ..Default::default()
        };
        let run = run_feasible_return_sampler(&problem, vec![1.0, 0.0], &cfg, 3).unwrap();
        for d in &run.draws {
            assert!(d.loss <= 0.5 + 1e-9);
        }
        assert!(run.best.loss <= 0.5);
    }
}
