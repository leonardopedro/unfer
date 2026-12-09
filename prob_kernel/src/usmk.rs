//! `U-SMK_{D,M,ρ,B}` — the ultrafinitist witness layer (UL0/UL2/UL3/UL4 of
//! `PLAN_ULTRAFINITIST_LIQUID_COMPILER.md`).
//!
//! The compiler plan splits each proof obligation into a *generator* (Rust or
//! OCaml) and a *polynomial-time checker* (Why3/MM0). This module is the
//! Rust-side half for the rational witnesses:
//!
//! * [`Rat`] — a canonical rational `num/den` (`den > 0`) whose numerator and
//!   denominator are strictly inside `(-2⁶², 2⁶²)`. Every operation is checked:
//!   leaving the carrier is an error, never a silent wrap.
//! * [`Enclosure`] — an ordered pair of [`Rat`] endpoints. An `f64` may enter
//!   `TRL-U` only here, and widening by `n·u·‖·‖` (`u = 2⁻⁵³`) is an explicit
//!   call, not an implicit conversion.
//! * [`ln_enclosure`], [`ProbVec::kl`], [`ProbVec::entropy`] — transcendental
//!   quantities bracketed by rational Taylor/Padé envelopes at fixed degree.
//!   No float, no `f64::ln`, no SMT transcendental heuristic: a caller gets an
//!   interval or an error that says the carrier was exceeded.
//! * [`decide_gram`] — exact `O(m³)` LDLᵀ decidability of `G ⪰ 0 ∧ rank ≤ R`
//!   over `ℚ` (the `decideGram` procedure of `ChapterGramPolyDecision`), with a
//!   [`GramWitness`] that a second party can re-check.
//! * [`LadderContract`] — the `Tent2M` ladder obligations, including N11's
//!   refusal of any non-`±1`-commutator ladder and the N6 guard that forbids
//!   `a†a` on mirror modes.
//! * [`tent_shift_invert_mirror_bound_holds`], [`tent_u4_stopping_holds`], … —
//!   the Rust parity checks for the `2M`-dimensional `±1`-commutator U-SIRK of
//!   `ChapterUltrafinitistSirk` §8 (`tentCommMat_opBound_one`,
//!   `tentShiftInvert_mirror_bound`, `tent_uSirk_order_mehler_feasible`,
//!   `tent_uSirk_U4_stopping`, `tent_uSirk_c6_bound`).
//! * [`ConditionalGap::certify`] — the non-forgeable promotion from a
//!   conditional gap estimate to [`CertifiedGap`] (N4), and the provenance
//!   guards ([`TransferPool`], [`swa_mean`], [`VectorDistillTarget`]) of N6.
//!
//! What this is **not**: a Why3/MM0 emitter, an LRAT/BV checker, or a
//! compiler pass. Those are UL2's WhyML leg, UL4b, UL6 and UL7 in the plan and
//! remain proposed. The MM0 side that *is* implemented is the theory in
//! `logos/mm0/ultrafinitist_usmk.mm{0,1}`; `scripts/check-ultrafinitist-usmk`
//! compiles it and runs this module's tests as one gate.

use std::cmp::Ordering;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The carrier bound of A1: `|v| < 2⁶²` for every numerator and denominator.
pub const CARRIER_BOUND: i64 = 1 << 62;

/// IEEE-754 binary64 unit roundoff `u = 2⁻⁵³`, as the denominator of a [`Rat`].
pub const ROUNDOFF_DENOMINATOR: i64 = 1 << 53;

/// Default series degree for [`ln_enclosure`]. At `|z| ≤ 1/3` twelve terms leave
/// a remainder below `2⁻³⁸`, far inside the `2⁻⁴⁸` grid, and the series keeps
/// every magnitude on that grid so no denominator is ever renormalized into a
/// growing common one. A larger degree is permitted (it just adds grid-sized
/// terms); the carrier never becomes the limit of the series.
pub const DEFAULT_LN_TERMS: usize = 12;

/// Everything the witness layer refuses. Each variant names the check that
/// failed, so a refusal is a structured diagnostic rather than a bool.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UsmkError {
    #[error("rational denominator is zero")]
    ZeroDenominator,
    #[error("rational numerator or denominator exceeds the U-SMK carrier (-2⁶², 2⁶²): {value}")]
    CarrierOverflow { value: String },
    #[error("division by a zero rational")]
    ZeroDivisor,
    #[error("enclosure endpoints are inverted: lo = {lo}, hi = {hi}")]
    InvertedEnclosure { lo: Rat, hi: Rat },
    #[error("not an IEEE-754 finite value: {value}")]
    NonFiniteFloat { value: String },
    #[error("series domain violated (|z| ≥ 1): the enclosure is not convergent")]
    SeriesDomain,
    #[error("series degree must be at least 1")]
    SeriesTerms,
    #[error("probability vector is empty")]
    EmptyProbVec,
    #[error("probability entry {index} is negative: {value}")]
    NegativeProbability { index: usize, value: Rat },
    #[error("probability vector does not sum to 1 (sum = {sum})")]
    SimplexMismatch { sum: Rat },
    #[error("KL divergence is infinite: p[{index}] > 0 but q[{index}] = 0")]
    InfiniteKl { index: usize },
    #[error("mixture lengths differ: {left} vs {right}")]
    LengthMismatch { left: usize, right: usize },
    #[error("Gram matrix is not square: {rows} rows, row {row} has {cols} entries")]
    NotSquare {
        rows: usize,
        row: usize,
        cols: usize,
    },
    #[error("Gram matrix is empty")]
    EmptyMatrix,
    #[error("Gram matrix is not symmetric at ({i}, {j})")]
    NotSymmetric { i: usize, j: usize },
    #[error("Gram matrix is not positive semidefinite: negative pivot at index {at}")]
    NotPsd { at: usize },
    #[error("Gram matrix rank {rank} exceeds the declared bound R = {bound}")]
    RankExceeded { rank: usize, bound: usize },
    #[error("Gram witness does not re-check against the matrix it claims")]
    WitnessMismatch,
    #[error("horizon is invalid: {reason}")]
    HorizonInvalid { reason: String },
    #[error("support clearance violated: L_occ + deg = {sum} exceeds M = {m}")]
    ClearanceViolated { sum: u32, m: u32 },
    #[error(
        "N6: a†a is not a Hamiltonian on mirror mode {mode} of a 2M tent ladder (interior is 0..{m})"
    )]
    MirrorHamiltonian { mode: u32, m: u32 },
    #[error("gap is not certifiable: {reason}")]
    GapNotCertified { reason: String },
    #[error(
        "N11: ladder `{ladder}` is not the 2M-dimensional ±1-commutator tent algebra and is excluded from TRL-U"
    )]
    NonPm1Commutator { ladder: String },
    #[error("U-SIRK budget domain violated: {reason}")]
    SirkDomain { reason: String },
    #[error("N6: transfer pool admits a TestSplit tag (evidence must stay disjoint)")]
    TestSplitLeak,
    #[error("N6: adaptation is not frozen, so the pool is not transferable")]
    AdaptationUnfrozen,
    #[error("N6: SWA checkpoints come from distinct basins ({left:?} vs {right:?})")]
    MixedBasins { left: String, right: String },
    #[error("N6: a mean-only vector target cannot certify spread/uncertainty")]
    SpreadCollapsed,
    #[error("content id is not 64 hex digits")]
    BadContentId,
    #[error("checkpoint parameter lengths differ: {left} vs {right}")]
    ParameterMismatch { left: usize, right: usize },
    #[error("N12: CRT frame is invalid: {reason}")]
    CrtDomain { reason: String },
    #[error("N12: CRT wraparound is not guarded: 2·S·|x| + 1 = {guard} reaches P = {range}")]
    CrtWraparound { guard: String, range: String },
    #[error("N12: rational denominator {den} does not divide the CRT scale S = {scale}")]
    CrtScale { den: i64, scale: i64 },
}

// ── exact rationals ─────────────────────────────────────────────────────────

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// A canonical rational `num/den` inside the U-SMK carrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rat {
    num: i64,
    den: i64,
}

// `add`/`sub`/`mul`/`div`/`neg` are fallible here (`Result<_, UsmkError>`: a
// zero divisor and carrier overflow are refused, never totalized), so they
// cannot be the `std::ops` traits; `should_implement_trait` cannot express that
// and the names are the DSL the module documents.
#[allow(clippy::should_implement_trait)]
impl Rat {
    pub const ZERO: Rat = Rat { num: 0, den: 1 };
    pub const ONE: Rat = Rat { num: 1, den: 1 };
    pub const HALF: Rat = Rat { num: 1, den: 2 };
    pub const TWO: Rat = Rat { num: 2, den: 1 };

    /// `num/den`, reduced, `den > 0`, both parts inside the carrier.
    pub fn new(num: i64, den: i64) -> Result<Rat, UsmkError> {
        if den == 0 {
            return Err(UsmkError::ZeroDenominator);
        }
        let (mut num, mut den) = (num, den);
        if den < 0 {
            num = num
                .checked_neg()
                .ok_or_else(|| UsmkError::CarrierOverflow {
                    value: format!("{num}/-{den}"),
                })?;
            den = -den;
        }
        if num <= -CARRIER_BOUND || num >= CARRIER_BOUND || den >= CARRIER_BOUND {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{num}/{den}"),
            });
        }
        let g = gcd_u128(num.unsigned_abs() as u128, den as u128) as i64;
        Ok(Rat {
            num: num / g,
            den: den / g,
        })
    }

    /// An exact integer.
    pub fn from_i64(v: i64) -> Result<Rat, UsmkError> {
        Rat::new(v, 1)
    }

    fn from_i128(num: i128, den: i128) -> Result<Rat, UsmkError> {
        if den == 0 {
            return Err(UsmkError::ZeroDenominator);
        }
        let (mut num, mut den) = (num, den);
        if den < 0 {
            num = -num;
            den = -den;
        }
        let g = gcd_u128(num.unsigned_abs(), den as u128) as i128;
        let (num, den) = (num / g, den / g);
        if num <= -(CARRIER_BOUND as i128)
            || num >= CARRIER_BOUND as i128
            || den >= CARRIER_BOUND as i128
        {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{num}/{den}"),
            });
        }
        Ok(Rat {
            num: num as i64,
            den: den as i64,
        })
    }

    pub fn num(&self) -> i64 {
        self.num
    }

    pub fn den(&self) -> i64 {
        self.den
    }

    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    pub fn is_positive(&self) -> bool {
        self.num > 0
    }

    pub fn is_negative(&self) -> bool {
        self.num < 0
    }

    pub fn abs(&self) -> Rat {
        Rat {
            num: self.num.unsigned_abs() as i64,
            den: self.den,
        }
    }

    pub fn add(self, other: Rat) -> Result<Rat, UsmkError> {
        // Reduce first so the cross products stay far inside i128.
        let g = gcd_u128(self.den as u128, other.den as u128) as i128;
        let a = self.den as i128 / g;
        let b = other.den as i128 / g;
        let num = self.num as i128 * b + other.num as i128 * a;
        Rat::from_i128(num, a * other.den as i128)
    }

    pub fn sub(self, other: Rat) -> Result<Rat, UsmkError> {
        self.add(other.neg()?)
    }

    pub fn neg(self) -> Result<Rat, UsmkError> {
        Rat::from_i128(-(self.num as i128), self.den as i128)
    }

    pub fn mul(self, other: Rat) -> Result<Rat, UsmkError> {
        Rat::from_i128(
            self.num as i128 * other.num as i128,
            self.den as i128 * other.den as i128,
        )
    }

    /// `self^{-1}`; a zero rational is refused, never a totalized `1/0`.
    pub fn recip(self) -> Result<Rat, UsmkError> {
        if self.is_zero() {
            return Err(UsmkError::ZeroDivisor);
        }
        Rat::new(self.den, self.num)
    }

    pub fn div(self, other: Rat) -> Result<Rat, UsmkError> {
        self.mul(other.recip()?)
    }

    pub fn pow(self, mut exp: u32) -> Result<Rat, UsmkError> {
        let mut acc = Rat::ONE;
        let mut base = self;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(base)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(base)?;
            }
        }
        Ok(acc)
    }

    /// The exact rational value of a finite `f64`. This is a *point* value: it
    /// carries no analysis error because nothing was rounded, only decoded.
    pub fn from_f64_exact(x: f64) -> Result<Rat, UsmkError> {
        if !x.is_finite() {
            return Err(UsmkError::NonFiniteFloat {
                value: format!("{x}"),
            });
        }
        let bits = x.to_bits();
        let negative = (bits >> 63) != 0;
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1u64 << 52) - 1);
        let (mantissa, exp) = if exponent == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1u64 << 52), exponent - 1075)
        };
        let sign = if negative { -1i128 } else { 1i128 };
        let mantissa = mantissa as i128;
        let (num, den) = if exp >= 0 {
            (sign * mantissa * (1i128 << exp as u32), 1)
        } else {
            (sign * mantissa, 1i128 << (-exp) as u32)
        };
        Rat::from_i128(num, den)
    }

    pub fn to_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl Ord for Rat {
    fn cmp(&self, other: &Rat) -> Ordering {
        (self.num as i128 * other.den as i128).cmp(&(other.num as i128 * self.den as i128))
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, other: &Rat) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Rat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// The dyadic grid interval endpoints are rounded outward to: `2⁻⁴⁸`.
///
/// Without it, interval arithmetic on independent rational series grows the
/// common denominator by multiplying two unrelated denominators per operation,
/// and an `ln`-based KL sum leaves the carrier in a handful of steps. Rounding
/// every arithmetic result *outward* onto a fixed grid keeps every endpoint
/// representable and the enclosure still a superset — soundness never depends
/// on the grid being fine, only on the rounding direction. The grid is finer
/// than `u = 2⁻⁵³` by five bits and leaves the grid's representable range at
/// `±2¹⁴` (a `2⁻⁶⁰` grid could only hold `±4`, which `ln` leaves at once).
const GRID_DENOMINATOR: i64 = 1 << 48;

fn floor_div(n: i128, d: i128) -> i128 {
    let q = n / d;
    if n % d != 0 && n < 0 { q - 1 } else { q }
}

/// Round `r` outward (`down` = toward −∞, otherwise toward +∞) to the grid.
fn quantize(r: Rat, down: bool) -> Result<Rat, UsmkError> {
    let n = r.num as i128 * GRID_DENOMINATOR as i128;
    let d = r.den as i128;
    let q = if down {
        floor_div(n, d)
    } else {
        -floor_div(-n, d)
    };
    if q <= -(CARRIER_BOUND as i128) || q >= CARRIER_BOUND as i128 {
        return Err(UsmkError::CarrierOverflow {
            value: format!("{q}/{GRID_DENOMINATOR}"),
        });
    }
    Rat::new(q as i64, GRID_DENOMINATOR)
}

fn max_rat(a: Rat, b: Rat) -> Rat {
    if a >= b { a } else { b }
}

fn min_rat(a: Rat, b: Rat) -> Rat {
    if a <= b { a } else { b }
}

// ── rational enclosures ─────────────────────────────────────────────────────

/// An ordered pair `lo ≤ hi` of rational endpoints. The *only* way an `f64`
/// may enter `TRL-U` (N3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Enclosure {
    lo: Rat,
    hi: Rat,
}

// Same reason as `impl Rat`: the enclosure arithmetic is fallible (rounding
// refusal, overflow) and these are the names the A5 dictionary uses.
#[allow(clippy::should_implement_trait)]
impl Enclosure {
    pub fn new(lo: Rat, hi: Rat) -> Result<Enclosure, UsmkError> {
        if lo > hi {
            return Err(UsmkError::InvertedEnclosure { lo, hi });
        }
        Ok(Enclosure { lo, hi })
    }

    pub fn exact(x: Rat) -> Enclosure {
        Enclosure { lo: x, hi: x }
    }

    /// The point enclosure of the value an `f64` actually stores. It is an
    /// exact statement about that value, not about the real number it
    /// approximates; widen it with [`Enclosure::roundoff`] before comparing
    /// against any computed quantity.
    pub fn from_f64(x: f64) -> Result<Enclosure, UsmkError> {
        Ok(Enclosure::exact(Rat::from_f64_exact(x)?))
    }

    pub fn lo(&self) -> Rat {
        self.lo
    }

    pub fn hi(&self) -> Rat {
        self.hi
    }

    pub fn width(&self) -> Result<Rat, UsmkError> {
        self.hi.sub(self.lo)
    }

    pub fn contains(&self, x: Rat) -> bool {
        self.lo <= x && x <= self.hi
    }

    pub fn widened_by(self, margin: Rat) -> Result<Enclosure, UsmkError> {
        if margin.is_negative() {
            return Err(UsmkError::InvertedEnclosure {
                lo: margin,
                hi: Rat::ZERO,
            });
        }
        Enclosure::new(self.lo.sub(margin)?, self.hi.add(margin)?)
    }

    /// Widen by `times` on both sides.
    pub fn widen(self, times: Rat) -> Result<Enclosure, UsmkError> {
        self.widened_by(times)
    }

    /// Widen by `n·u·max(|lo|, |hi|)` with `u = 2⁻⁵³`: the `c(n)·u·‖Ĝ‖`
    /// roundoff term of A5, with `n` in the position of the conditioning
    /// constant.
    pub fn roundoff(self, n: u64) -> Result<Enclosure, UsmkError> {
        if n >= CARRIER_BOUND as u64 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{n}·u"),
            });
        }
        let scale = max_rat(self.lo.abs(), self.hi.abs());
        // Round the margin *up* onto the grid: `4·u·‖x‖` is typically a tiny
        // rational whose exact denominator (2⁵³ times the value's own) is
        // outside the carrier, while the grid step is always representable and
        // the widened interval is still a superset.
        let unit = Grid::from_rat_up(Rat::new(n as i64, ROUNDOFF_DENOMINATOR)?)?;
        let margin = unit.mul_up(Grid::from_rat_up(scale)?)?.to_rat()?;
        self.widened_by(margin)
    }

    /// Add the backward-error term `c·u·‖G‖` (A5).
    pub fn with_backward_error(self, c: Rat, norm: Rat) -> Result<Enclosure, UsmkError> {
        if c.is_negative() || norm.is_negative() {
            return Err(UsmkError::SeriesDomain);
        }
        let scaled_c = Grid::from_rat_up(c.mul(Rat::new(1, ROUNDOFF_DENOMINATOR)?)?)?;
        let margin = scaled_c.mul_up(Grid::from_rat_up(norm)?)?.to_rat()?;
        self.widened_by(margin)
    }

    pub fn add(self, other: Enclosure) -> Result<Enclosure, UsmkError> {
        Enclosure::new(
            quantize(self.lo.add(other.lo)?, true)?,
            quantize(self.hi.add(other.hi)?, false)?,
        )
    }

    pub fn sub(self, other: Enclosure) -> Result<Enclosure, UsmkError> {
        Enclosure::new(
            quantize(self.lo.sub(other.hi)?, true)?,
            quantize(self.hi.sub(other.lo)?, false)?,
        )
    }

    pub fn neg(self) -> Result<Enclosure, UsmkError> {
        Enclosure::new(self.hi.neg()?, self.lo.neg()?)
    }

    pub fn mul(self, other: Enclosure) -> Result<Enclosure, UsmkError> {
        let candidates = [
            self.lo.mul(other.lo)?,
            self.lo.mul(other.hi)?,
            self.hi.mul(other.lo)?,
            self.hi.mul(other.hi)?,
        ];
        let mut lo = candidates[0];
        let mut hi = candidates[0];
        for c in &candidates[1..] {
            lo = min_rat(lo, *c);
            hi = max_rat(hi, *c);
        }
        Enclosure::new(quantize(lo, true)?, quantize(hi, false)?)
    }
}

impl fmt::Display for Enclosure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}]", self.lo, self.hi)
    }
}

// ── transcendental elimination (A5) ─────────────────────────────────────────

/// `ln x` for `x ∈ [1/2, 2]`, bracketed by a rational series.
///
/// `ln x = 2·atanh z`, `z = (x-1)/(x+1)`, so `|z| ≤ 1/3`; truncating after
/// `terms` odd powers leaves
///
/// ```text
/// |R| ≤ 2·|z|^(2·terms+1) / ((2·terms+1)·(1-|z|²))
/// ```
///
/// The powers are maintained as magnitudes rounded **up** on the `2⁻⁴⁸` grid
/// (never renormalized into a growing common denominator), so the partial sum
/// `T_up` dominates the true sum `T_true` and `T_true ≥ T_up − E` with
/// `E = 2·(terms+2)·2⁻⁴⁸` — each rounding moves one term by at most one grid
/// step, and the power chain contributes only absolute (not relative) error.
/// The returned enclosure is sound, and bounded because every step stays on the
/// grid.
fn ln_small(x: Rat, terms: usize) -> Result<Enclosure, UsmkError> {
    if terms == 0 {
        return Err(UsmkError::SeriesTerms);
    }
    let z = x.sub(Rat::ONE)?.div(x.add(Rat::ONE)?)?;
    if z.abs() >= Rat::ONE {
        return Err(UsmkError::SeriesDomain);
    }
    let az = Grid::from_rat_up(z.abs())?;
    let z2 = az.mul_up(az)?;
    let mut sum_up = Grid(0);
    let mut pow_up = az;
    for j in 0..terms {
        let term = pow_up.div_int_up(2 * j as i64 + 1)?;
        sum_up = sum_up.add_up(term)?;
        pow_up = pow_up.mul_up(z2)?;
    }
    // |R| ≤ 2|z|^(2N+1)/((2N+1)(1-z²)) ≤ 3|z|^(2N+1) on |z| ≤ 1/3, evaluated on
    // the inflated power, so the bound stays valid.
    let remainder = Grid::from_int(3)?.mul_up(pow_up.mul_up(az)?)?;
    // Each rounding moves one term by at most one grid step.
    let error = Grid(2 * (terms as i64 + 2));

    let sum_lo = sum_up.sub_up(error)?;
    let (partial_lo, partial_hi) = if z.is_negative() {
        (
            Grid::from_int(2)?.mul_up(sum_up)?.neg(),
            Grid::from_int(2)?.mul_up(sum_lo)?.neg(),
        )
    } else {
        (
            Grid::from_int(2)?.mul_up(sum_lo)?,
            Grid::from_int(2)?.mul_up(sum_up)?,
        )
    };
    Enclosure::new(
        partial_lo.sub_up(remainder)?.to_rat()?,
        partial_hi.add_up(remainder)?.to_rat()?,
    )
}

/// A value `n / 2⁻⁴⁸` held on the grid without ever being reduced into a
/// `Rat`. Reducing a grid value (`2⁻⁴⁸/2⁻⁴⁸ → 1`) would silently change the
/// scale of every later product, so the series keeps its own representation.
#[derive(Debug, Clone, Copy)]
struct Grid(i64);

impl Grid {
    fn from_int(k: i64) -> Result<Grid, UsmkError> {
        let n = k as i128 * GRID_DENOMINATOR as i128;
        if n <= -(CARRIER_BOUND as i128) || n >= CARRIER_BOUND as i128 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{k}·2⁶⁰"),
            });
        }
        Ok(Grid(n as i64))
    }

    /// `ceil(r·2⁶⁰)`.
    fn from_rat_up(r: Rat) -> Result<Grid, UsmkError> {
        let n = r.num as i128 * GRID_DENOMINATOR as i128;
        let q = -floor_div(-n, r.den as i128);
        if q <= -(CARRIER_BOUND as i128) || q >= CARRIER_BOUND as i128 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{q}/{GRID_DENOMINATOR}"),
            });
        }
        Ok(Grid(q as i64))
    }

    fn to_rat(self) -> Result<Rat, UsmkError> {
        Rat::new(self.0, GRID_DENOMINATOR)
    }

    fn mul_up(self, other: Grid) -> Result<Grid, UsmkError> {
        let n = self.0 as i128 * other.0 as i128; // over G²
        let q = -floor_div(-n, GRID_DENOMINATOR as i128);
        if q <= -(CARRIER_BOUND as i128) || q >= CARRIER_BOUND as i128 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{q}/{GRID_DENOMINATOR}"),
            });
        }
        Ok(Grid(q as i64))
    }

    fn div_int_up(self, k: i64) -> Result<Grid, UsmkError> {
        let q = -floor_div(-(self.0 as i128), k as i128);
        if q <= -(CARRIER_BOUND as i128) || q >= CARRIER_BOUND as i128 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{q}/{GRID_DENOMINATOR}"),
            });
        }
        Ok(Grid(q as i64))
    }

    fn add_up(self, other: Grid) -> Result<Grid, UsmkError> {
        let q = self.0 as i128 + other.0 as i128;
        if q >= CARRIER_BOUND as i128 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{q}/{GRID_DENOMINATOR}"),
            });
        }
        Ok(Grid(q as i64))
    }

    fn sub_up(self, other: Grid) -> Result<Grid, UsmkError> {
        let q = self.0 as i128 - other.0 as i128;
        if q <= -(CARRIER_BOUND as i128) || q >= CARRIER_BOUND as i128 {
            return Err(UsmkError::CarrierOverflow {
                value: format!("{q}/{GRID_DENOMINATOR}"),
            });
        }
        Ok(Grid(q as i64))
    }

    fn neg(self) -> Grid {
        Grid(-self.0)
    }
}

/// `ln 2` as a rational enclosure.
pub fn ln2_enclosure(terms: usize) -> Result<Enclosure, UsmkError> {
    ln_small(Rat::TWO, terms)
}

/// A rational enclosure of `ln x` for any positive `x` in the carrier.
///
/// The argument is scaled by powers of two into `[1/2, 1]` and
/// `ln x = k·ln 2 + ln m` is evaluated with exact interval arithmetic. An
/// `x` whose intermediate rationals leave the carrier is refused
/// ([`UsmkError::CarrierOverflow`]) rather than rounded.
pub fn ln_enclosure(x: Rat, terms: usize) -> Result<Enclosure, UsmkError> {
    if !x.is_positive() {
        return Err(UsmkError::SeriesDomain);
    }
    let mut m = x;
    let mut k: i64 = 0;
    // Scale into [1/2, 2) — the series domain — so a moderate argument needs no
    // `k·ln 2` shift at all and the two rational denominators never multiply.
    while m >= Rat::TWO {
        m = m.div(Rat::TWO)?;
        k += 1;
    }
    while m < Rat::HALF {
        m = m.mul(Rat::TWO)?;
        k -= 1;
    }
    let scaled = ln_small(m, terms)?;
    if k == 0 {
        return Ok(scaled);
    }
    let shift = ln2_enclosure(terms)?.mul(Enclosure::exact(Rat::from_i64(k)?))?;
    scaled.add(shift)
}

// ── probability vectors ─────────────────────────────────────────────────────

/// A length-`K` vector of nonnegative rationals summing to exactly `1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbVec {
    p: Vec<Rat>,
}

impl ProbVec {
    pub fn new(p: Vec<Rat>) -> Result<ProbVec, UsmkError> {
        if p.is_empty() {
            return Err(UsmkError::EmptyProbVec);
        }
        let mut sum = Rat::ZERO;
        for (index, value) in p.iter().enumerate() {
            if value.is_negative() {
                return Err(UsmkError::NegativeProbability {
                    index,
                    value: *value,
                });
            }
            sum = sum.add(*value)?;
        }
        if sum != Rat::ONE {
            return Err(UsmkError::SimplexMismatch { sum });
        }
        Ok(ProbVec { p })
    }

    pub fn as_slice(&self) -> &[Rat] {
        &self.p
    }

    pub fn len(&self) -> usize {
        self.p.len()
    }

    pub fn is_empty(&self) -> bool {
        self.p.is_empty()
    }

    /// Total-variation distance `½·Σ|p - q|`, computed exactly.
    pub fn tv_distance(&self, q: &ProbVec) -> Result<Rat, UsmkError> {
        if self.len() != q.len() {
            return Err(UsmkError::LengthMismatch {
                left: self.len(),
                right: q.len(),
            });
        }
        let mut total = Rat::ZERO;
        for (a, b) in self.p.iter().zip(&q.p) {
            total = total.add(a.sub(*b)?.abs())?;
        }
        total.mul(Rat::HALF)
    }

    /// `KL(p ‖ q) = Σ p_i (ln p_i − ln q_i)` as a rational enclosure.
    ///
    /// Terms with `p_i = 0` contribute nothing (`0·ln 0 = 0` by convention);
    /// `p_i > 0` with `q_i = 0` is `+∞` and is refused
    /// ([`UsmkError::InfiniteKl`]), never reported as a finite number.
    pub fn kl(&self, q: &ProbVec, terms: usize) -> Result<Enclosure, UsmkError> {
        if self.len() != q.len() {
            return Err(UsmkError::LengthMismatch {
                left: self.len(),
                right: q.len(),
            });
        }
        let mut total = Enclosure::exact(Rat::ZERO);
        for (index, (a, b)) in self.p.iter().zip(&q.p).enumerate() {
            if a.is_zero() {
                continue;
            }
            if b.is_zero() {
                return Err(UsmkError::InfiniteKl { index });
            }
            let diff = ln_enclosure(*a, terms)?.sub(ln_enclosure(*b, terms)?)?;
            let term = Enclosure::exact(*a).mul(diff)?;
            total = total.add(term)?;
        }
        Ok(total)
    }

    /// `H(p) = −Σ p_i ln p_i` as a rational enclosure.
    pub fn entropy(&self, terms: usize) -> Result<Enclosure, UsmkError> {
        let mut total = Enclosure::exact(Rat::ZERO);
        for a in &self.p {
            if a.is_zero() {
                continue;
            }
            let term = Enclosure::exact(*a).mul(ln_enclosure(*a, terms)?)?;
            total = total.sub(term)?;
        }
        Ok(total)
    }

    /// Weighted mixture `Σ w_m p_m`; the weights are themselves a [`ProbVec`].
    pub fn mixture(ensemble: &[ProbVec], weights: &ProbVec) -> Result<ProbVec, UsmkError> {
        if ensemble.len() != weights.len() {
            return Err(UsmkError::LengthMismatch {
                left: ensemble.len(),
                right: weights.len(),
            });
        }
        let width = ensemble[0].len();
        let mut acc = vec![Rat::ZERO; width];
        for (dist, weight) in ensemble.iter().zip(weights.as_slice()) {
            if dist.len() != width {
                return Err(UsmkError::LengthMismatch {
                    left: width,
                    right: dist.len(),
                });
            }
            for (slot, p) in acc.iter_mut().zip(dist.as_slice()) {
                *slot = slot.add(weight.mul(*p)?)?;
            }
        }
        ProbVec::new(acc)
    }

    /// The rational Pinsker inequality `2·TV(p,q)² ≤ KL(p‖q)`, decided with
    /// `TV` exact and `KL` taken at its *lower* endpoint: a `true` verdict is a
    /// proof, a `false` verdict means the enclosure was not tight enough (or
    /// the inequality genuinely fails), which is a completed decision.
    pub fn pinsker_holds(&self, q: &ProbVec, terms: usize) -> Result<bool, UsmkError> {
        let tv = self.tv_distance(q)?;
        let lhs = Rat::from_i64(2)?.mul(tv.mul(tv)?)?;
        // `TV` is a metric on finite probability vectors, so `TV = 0` decides
        // `p = q` (and `KL = 0`) outright — without this case the grid-rounded
        // lower endpoint is `−2⁻⁴⁸` rather than `0` and the identity fails to
        // certify itself.
        if lhs.is_zero() {
            return Ok(true);
        }
        Ok(lhs <= self.kl(q, terms)?.lo())
    }
}

// ── Gram decidability (A3) ──────────────────────────────────────────────────

/// A re-checkable witness that `G ⪰ 0` and `rank(G) ≤ R` over `ℚ`.
///
/// `pivots` are the diagonal entries of the `D` factor in `G = L·D·Lᵀ`; the
/// number of positive pivots is the rank, and no pivot may be negative.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GramWitness {
    pub dim: usize,
    pub rank: usize,
    pub pivots: Vec<Rat>,
}

/// `decideGram G R` — exact `O(m³)` LDLᵀ decision of positive
/// semidefiniteness and rank, without any real-closed-field procedure and
/// without taking a square root.
///
/// A semidefinite (not definite) `G` legitimately produces zero pivots; the
/// algorithm then requires the rest of that column to vanish, and reports
/// [`UsmkError::NotPsd`] the moment it does not.
pub fn decide_gram(g: &[Vec<Rat>], rank_bound: usize) -> Result<GramWitness, UsmkError> {
    let dim = g.len();
    if dim == 0 {
        return Err(UsmkError::EmptyMatrix);
    }
    for (row, entries) in g.iter().enumerate() {
        if entries.len() != dim {
            return Err(UsmkError::NotSquare {
                rows: dim,
                row,
                cols: entries.len(),
            });
        }
    }
    for (i, row) in g.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate().take(i) {
            if entry != g[j][i] {
                return Err(UsmkError::NotSymmetric { i, j });
            }
        }
    }

    let mut l = vec![vec![Rat::ZERO; dim]; dim];
    let mut pivots: Vec<Rat> = Vec::with_capacity(dim);
    for i in 0..dim {
        for k in 0..i {
            let mut s = g[i][k];
            for j in 0..k {
                if pivots[j].is_zero() {
                    continue;
                }
                let t = l[i][j].mul(l[k][j])?.mul(pivots[j])?;
                s = s.sub(t)?;
            }
            l[i][k] = if pivots[k].is_zero() {
                if !s.is_zero() {
                    return Err(UsmkError::NotPsd { at: i });
                }
                Rat::ZERO
            } else {
                s.div(pivots[k])?
            };
        }
        let mut d = g[i][i];
        for k in 0..i {
            if pivots[k].is_zero() {
                continue;
            }
            d = d.sub(l[i][k].mul(l[i][k])?.mul(pivots[k])?)?;
        }
        if d.is_negative() {
            return Err(UsmkError::NotPsd { at: i });
        }
        pivots.push(d);
    }

    let rank = pivots.iter().filter(|p| p.is_positive()).count();
    if rank > rank_bound {
        return Err(UsmkError::RankExceeded {
            rank,
            bound: rank_bound,
        });
    }
    Ok(GramWitness { dim, rank, pivots })
}

impl GramWitness {
    /// Re-run the decision and compare against this witness — the check a
    /// second party (or an MM0/WhyML predicate) performs on a synthesized
    /// factorization. A witness produced by [`decide_gram`] always passes; one
    /// edited in transit does not.
    pub fn recheck(&self, g: &[Vec<Rat>]) -> Result<(), UsmkError> {
        let again = decide_gram(g, self.rank)?;
        if again.dim == self.dim && again.rank == self.rank && again.pivots == self.pivots {
            Ok(())
        } else {
            Err(UsmkError::WitnessMismatch)
        }
    }
}

/// The Gram matrix `VᵀV` of a whitened/orthonormalized Krylov basis.
pub fn gram_matrix(v: &[Vec<Rat>]) -> Result<Vec<Vec<Rat>>, UsmkError> {
    let cols = v.first().map_or(0, |row| row.len());
    for row in v {
        if row.len() != cols {
            return Err(UsmkError::NotSquare {
                rows: v.len(),
                row: 0,
                cols: row.len(),
            });
        }
    }
    let mut g = vec![vec![Rat::ZERO; cols]; cols];
    for i in 0..cols {
        for j in 0..cols {
            let mut s = Rat::ZERO;
            for row in v {
                s = s.add(row[i].mul(row[j])?)?;
            }
            g[i][j] = s;
        }
    }
    Ok(g)
}

/// The largest entry of `VᵀV − I` in absolute value: the isometry defect that
/// `uSirk_isometry_decideGram` bounds.
pub fn isometry_defect(v: &[Vec<Rat>]) -> Result<Rat, UsmkError> {
    let g = gram_matrix(v)?;
    let mut defect = Rat::ZERO;
    for (i, row) in g.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            let target = if i == j { Rat::ONE } else { Rat::ZERO };
            defect = max_rat(defect, entry.sub(target)?.abs());
        }
    }
    Ok(defect)
}

// ── horizons and ladders (A2) ───────────────────────────────────────────────

/// `Horizon[D, M, R, B]`: the finite carrier parameters of `U-SMK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Horizon {
    pub d: u32,
    pub m: u32,
    pub r: u32,
    /// `B` as a power of two: coefficients are bounded by `2^b`.
    pub b: u32,
}

impl Horizon {
    pub fn new(d: u32, m: u32, r: u32, b: u32) -> Result<Horizon, UsmkError> {
        if d == 0 {
            return Err(UsmkError::HorizonInvalid {
                reason: "D must be positive".into(),
            });
        }
        if m == 0 {
            return Err(UsmkError::HorizonInvalid {
                reason: "M must be positive".into(),
            });
        }
        if r > m {
            return Err(UsmkError::HorizonInvalid {
                reason: format!("R = {r} exceeds M = {m}"),
            });
        }
        if b == 0 || b >= 62 {
            return Err(UsmkError::HorizonInvalid {
                reason: format!("B = 2^{b} is outside (0, 2⁶²)"),
            });
        }
        Ok(Horizon { d, m, r, b })
    }
}

/// The ladder algebras admitted by A2.
///
/// **N11:** the `2M`-dimensional mirrored-tent algebra with the exact `±1`
/// commutator `[a_M, a_M†] = diag(+1, …, +1, -1, …, -1)` is the *only* ladder
/// `TRL-U` accepts. The deformed Krawtchouk CCR (`I - (2/M) N̂`) and the
/// `(M+1)`-dimensional `-M`-spike sharp ceiling (`I - (M+1) Π_M`) are archived in
/// `../timepiece/Book/UltrafinitistAlternativeCCR.lean`; [`LadderKind::admit`]
/// refuses them by name so a profile, `Horizon`, or Why3/MM0 witness cannot be
/// built for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LadderKind {
    /// `2M`-dim mirrored-tent Gegenbauer→Hermite (`±1` commutator).
    Tent2M,
}

impl LadderKind {
    /// Resolve a ladder name, refusing every non-`±1`-commutator theory (N11).
    ///
    /// `"Tent2M"` (also `"tent2m"`, `"tent"`, `"±1"`) is admitted; the retired
    /// names are refused with [`UsmkError::NonPm1Commutator`] rather than a
    /// silent fallback, so a stale profile fails to build.
    pub fn admit(name: &str) -> Result<LadderKind, UsmkError> {
        let normalized = name.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "tent2m" | "tent" | "±1" | "+-1" | "pm1" => Ok(LadderKind::Tent2M),
            _ => Err(UsmkError::NonPm1Commutator {
                ladder: name.to_string(),
            }),
        }
    }

    /// The serialized name, as accepted by [`LadderKind::admit`].
    pub fn name(self) -> &'static str {
        match self {
            LadderKind::Tent2M => "Tent2M",
        }
    }
}

/// A ladder together with the horizon it is declared at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LadderContract {
    pub kind: LadderKind,
    pub horizon: Horizon,
}

impl LadderContract {
    pub fn new(kind: LadderKind, horizon: Horizon) -> LadderContract {
        LadderContract { kind, horizon }
    }

    /// Build a contract from a ladder *name*, so a profile naming a retired
    /// non-`±1` ladder is refused at construction (N11).
    pub fn admit(name: &str, horizon: Horizon) -> Result<LadderContract, UsmkError> {
        Ok(LadderContract::new(LadderKind::admit(name)?, horizon))
    }

    /// `L_occ + deg(H) ≤ M` — static support clearance. On `Tent2M` this is
    /// the *interior* clearance; mirror modes are governed by
    /// [`Self::hamiltonian_operator`].
    pub fn occupation_clearance(&self, occupied: u32, degree: u32) -> Result<(), UsmkError> {
        let sum = occupied.saturating_add(degree);
        if sum > self.horizon.m {
            return Err(UsmkError::ClearanceViolated {
                sum,
                m: self.horizon.m,
            });
        }
        Ok(())
    }

    /// May the ladder's `a†a` serve as a Hamiltonian on `mode`?
    ///
    /// On a `2M` tent ladder `tentCreOp_tentAnnOp_mirror` folds `a†a` back onto
    /// `2M − k`, so using it on a mirror mode (`k ≥ M`) is refused (N6). The
    /// monotone `tentNumOp` is the operator that remains available there; this
    /// type has no way to spell that substitution, so it refuses instead.
    pub fn hamiltonian_operator(&self, mode: u32) -> Result<(), UsmkError> {
        if self.kind == LadderKind::Tent2M && mode >= self.horizon.m {
            return Err(UsmkError::MirrorHamiltonian {
                mode,
                m: self.horizon.m,
            });
        }
        if mode >= self.horizon.m {
            return Err(UsmkError::ClearanceViolated {
                sum: mode,
                m: self.horizon.m,
            });
        }
        Ok(())
    }

    /// The `(1 + Mβ)⁻¹` Mehler ceiling `(1-β)^M ≤ 1/(1+Mβ)` for a suppression
    /// factor `β ∈ (0, 1)`: an algebraic, square-root-free predicate.
    pub fn mehler_ceiling_holds(&self, beta: Rat, terms: usize) -> Result<bool, UsmkError> {
        if !beta.is_positive() || beta >= Rat::ONE {
            return Err(UsmkError::SeriesDomain);
        }
        let _ = terms;
        // (1 - β)^M ≤ 1/(1 + Mβ)  ⇔  (1 - β)^M (1 + Mβ) ≤ 1  (both sides > 0)
        let lhs = Rat::ONE
            .sub(beta)?
            .pow(self.horizon.m)?
            .mul(Rat::ONE.add(Rat::from_i64(self.horizon.m as i64)?.mul(beta)?)?)?;
        Ok(lhs <= Rat::ONE)
    }
}

// ── 2M ±1-commutator U-SIRK parity (A4) ─────────────────────────────────────
//
// Each function below is the executable half of one `ChapterUltrafinitistSirk`
// §8 theorem. The Lean side states the theorem over `Fin (2 * M) → ℚ`; here the
// carrier is a `Vec<Rat>` of the same `2M` diagonal entries, every operation is
// checked against the `2⁶²` carrier, and a violated hypothesis is an error
// rather than a silently-false verdict.

/// `tentNumMat M` — the monotone grade number operator `diag(0, …, 2M−1)`.
///
/// This is *not* `a†a`: on mirror modes `M ≤ k < 2M` the monotone energy stays
/// `≥ M` where `a†a` folds back to `2M − k` (N6).
pub fn tent_num_diag(m: u32) -> Result<Vec<Rat>, UsmkError> {
    let dim = tent_dimension(m)?;
    (0..dim)
        .map(|k| Rat::from_i64(k as i64))
        .collect::<Result<Vec<_>, _>>()
}

/// `tentCommMat M` — the exact commutator `[a_M, a_M†] = diag(+1, …, +1, −1, …, −1)`.
pub fn tent_comm_diag(m: u32) -> Result<Vec<Rat>, UsmkError> {
    let dim = tent_dimension(m)?;
    let negative = Rat::ONE.neg()?;
    (0..dim)
        .map(|k| Ok(if k < m as usize { Rat::ONE } else { negative }))
        .collect::<Result<Vec<_>, _>>()
}

/// `tentShiftInvert M γ` — the exact rational shift-invert `(N̂ + γ I)⁻¹`.
pub fn tent_shift_invert_diag(m: u32, gamma: Rat) -> Result<Vec<Rat>, UsmkError> {
    let dim = tent_dimension(m)?;
    if !gamma.is_positive() {
        return Err(UsmkError::SirkDomain {
            reason: format!("γ = {gamma} must be positive"),
        });
    }
    (0..dim)
        .map(|k| Rat::ONE.div(Rat::from_i64(k as i64)?.add(gamma)?))
        .collect::<Result<Vec<_>, _>>()
}

/// `tentShiftedProp M γ τ` — the rational shifted propagator
/// `(I − τ (N̂ + γ I)⁻¹)⁻¹`, defined only for `0 < γ` and `τ < γ`.
pub fn tent_shifted_prop_diag(m: u32, gamma: Rat, tau: Rat) -> Result<Vec<Rat>, UsmkError> {
    let dim = tent_dimension(m)?;
    tent_shift_domain(gamma, tau)?;
    (0..dim)
        .map(|k| {
            let shifted = Rat::from_i64(k as i64)?.add(gamma)?;
            shifted.div(shifted.sub(tau)?)
        })
        .collect::<Result<Vec<_>, _>>()
}

fn tent_dimension(m: u32) -> Result<usize, UsmkError> {
    if m == 0 {
        return Err(UsmkError::HorizonInvalid {
            reason: "M must be positive".into(),
        });
    }
    Ok(2 * m as usize)
}

fn tent_shift_domain(gamma: Rat, tau: Rat) -> Result<(), UsmkError> {
    if !gamma.is_positive() {
        return Err(UsmkError::SirkDomain {
            reason: format!("γ = {gamma} must be positive"),
        });
    }
    if tau >= gamma {
        return Err(UsmkError::SirkDomain {
            reason: format!("τ = {tau} must be below γ = {gamma}"),
        });
    }
    Ok(())
}

/// `D v` for a diagonal operator stored as its entries.
pub fn tent_apply(diag: &[Rat], v: &[Rat]) -> Result<Vec<Rat>, UsmkError> {
    if diag.len() != v.len() {
        return Err(UsmkError::LengthMismatch {
            left: diag.len(),
            right: v.len(),
        });
    }
    diag.iter()
        .zip(v.iter())
        .map(|(d, x)| d.mul(*x))
        .collect::<Result<Vec<_>, _>>()
}

/// `vecSqNorm v = Σ v_i²` on `ℚ`.
pub fn vec_sq_norm(v: &[Rat]) -> Result<Rat, UsmkError> {
    v.iter()
        .try_fold(Rat::ZERO, |acc, x| -> Result<Rat, UsmkError> {
            acc.add(x.mul(*x)?)
        })
}

/// The operator bound `c` of a diagonal operator: `max_i |d_i|`.
///
/// [`tent_op_bound_holds`] then re-checks the theorem's inequality
/// `‖A v‖² ≤ c² ‖v‖²` for a concrete vector, so a caller can never take the
/// bound on faith.
pub fn tent_op_bound(diag: &[Rat]) -> Result<Rat, UsmkError> {
    if diag.is_empty() {
        return Err(UsmkError::EmptyMatrix);
    }
    diag.iter()
        .try_fold(Rat::ZERO, |acc, d| -> Result<Rat, UsmkError> {
            Ok(acc.max(d.abs()))
        })
}

/// `opBound A c`, re-checked on `v`: `‖A v‖² ≤ c² ‖v‖²`.
pub fn tent_op_bound_holds(diag: &[Rat], c: Rat, v: &[Rat]) -> Result<bool, UsmkError> {
    if c.is_negative() {
        return Ok(false);
    }
    let applied = tent_apply(diag, v)?;
    let lhs = vec_sq_norm(&applied)?;
    let rhs = c.mul(c)?.mul(vec_sq_norm(v)?)?;
    Ok(lhs <= rhs)
}

/// The two sides of **`tentCommMat_opBound_one`** as exact rationals: the
/// operator bound of `tentCommMat M` and the theorem's `1`.
///
/// [`tent_comm_op_bound_one`] is `lhs = rhs` plus the structural `|±1|` check;
/// this pair is the same statement the Why3 leg ([`crate::whyml`]) re-checks as
/// an integer goal, so the two legs cannot disagree about the figures.
pub fn tent_comm_bound_pair(m: u32) -> Result<(Rat, Rat), UsmkError> {
    let diag = tent_comm_diag(m)?;
    Ok((tent_op_bound(&diag)?, Rat::ONE))
}

/// **`tentCommMat_opBound_one`:** the `±1` commutator's operator bound is
/// exactly `1` — there is no `−(M+1)` boundary spike.
pub fn tent_comm_op_bound_one(m: u32) -> Result<bool, UsmkError> {
    let diag = tent_comm_diag(m)?;
    let (bound, one) = tent_comm_bound_pair(m)?;
    // Every entry is ±1, so the bound is 1; assert it structurally instead of
    // restating the construction.
    Ok(diag.iter().all(|d| d.abs() == Rat::ONE) && bound == one)
}

/// The two sides of **`tentShiftInvert_mirror_bound`** as exact rationals:
/// `‖(N̂ + γ I)⁻¹ v‖²` and `(1/(M+γ))² ‖v‖²`.
///
/// The hypotheses — a `2M`-long vector, `0 < γ`, and support only on mirror
/// modes (`M ≤ k < 2M`) — are refused here, so both
/// [`tent_shift_invert_mirror_bound_holds`] and the Why3 leg
/// ([`crate::whyml`]) refuse a non-mirror vector instead of silently weakening
/// the statement to the general `1/γ` bound.
pub fn tent_mirror_contract_pair(m: u32, gamma: Rat, v: &[Rat]) -> Result<(Rat, Rat), UsmkError> {
    let dim = tent_dimension(m)?;
    if v.len() != dim {
        return Err(UsmkError::LengthMismatch {
            left: dim,
            right: v.len(),
        });
    }
    if !gamma.is_positive() {
        return Err(UsmkError::SirkDomain {
            reason: format!("γ = {gamma} must be positive"),
        });
    }
    if v[..m as usize].iter().any(|x| !x.is_zero()) {
        return Err(UsmkError::SirkDomain {
            reason: "vector is not supported on the mirror sector (k ≥ M)".into(),
        });
    }
    let contraction = Rat::ONE.div(Rat::from_i64(m as i64)?.add(gamma)?)?;
    let diag = tent_shift_invert_diag(m, gamma)?;
    let applied = tent_apply(&diag, v)?;
    let lhs = vec_sq_norm(&applied)?;
    let rhs = contraction.mul(contraction)?.mul(vec_sq_norm(v)?)?;
    Ok((lhs, rhs))
}

/// **`tentShiftInvert_mirror_bound`:** on a vector supported only on mirror
/// modes (`M ≤ k < 2M`), the monotone resolvent contracts by `1 / (M + γ)`:
/// `‖(N̂ + γ I)⁻¹ v‖² ≤ (1/(M+γ))² ‖v‖²`.
///
/// A vector with weight below `M` is not a mirror vector, so it is refused
/// rather than silently weakened to the general `1/γ` bound.
pub fn tent_shift_invert_mirror_bound_holds(
    m: u32,
    gamma: Rat,
    v: &[Rat],
) -> Result<bool, UsmkError> {
    let (lhs, rhs) = tent_mirror_contract_pair(m, gamma, v)?;
    Ok(lhs <= rhs)
}

/// **`tentShiftedProp_inv`:** `(1 − τ (N̂+γI)⁻¹) · P = 1` entry by entry.
pub fn tent_shifted_prop_inverse_holds(m: u32, gamma: Rat, tau: Rat) -> Result<bool, UsmkError> {
    let shift = tent_shift_invert_diag(m, gamma)?;
    let prop = tent_shifted_prop_diag(m, gamma, tau)?;
    shift.iter().zip(prop.iter()).try_fold(true, |ok, (s, p)| {
        let factor = Rat::ONE.sub(tau.mul(*s)?)?;
        Ok(ok && factor.mul(*p)? == Rat::ONE)
    })
}

/// `⌊log₂ M⌋ + 3` — the logarithmic U-SIRK order, with `M ≥ 1` required.
pub fn log_krylov_order(m: u32) -> Result<u32, UsmkError> {
    if m == 0 {
        return Err(UsmkError::HorizonInvalid {
            reason: "⌊log₂ M⌋ needs M ≥ 1".into(),
        });
    }
    Ok(31 - m.leading_zeros() + 3)
}

/// The two sides of **`tent_uSirk_order_mehler_feasible`** as exact
/// rationals: the Mehler/Bernoulli floor `1 − m/M` and `(1 − 1/M)^m`.
///
/// The hypothesis `M ≥ 8` is refused here, so the Rust checker and the Why3
/// leg ([`crate::whyml`]) share it.
pub fn tent_mehler_pair(m: u32) -> Result<(Rat, Rat), UsmkError> {
    if m < 8 {
        return Err(UsmkError::SirkDomain {
            reason: format!("the tent U-SIRK order theorem requires M ≥ 8, got {m}"),
        });
    }
    let order = log_krylov_order(m)?;
    let dim = Rat::from_i64(m as i64)?;
    let order_q = Rat::from_i64(order as i64)?;
    let rho = Rat::ONE.sub(Rat::ONE.div(dim)?)?;
    let floor = Rat::ONE.sub(order_q.div(dim)?)?;
    Ok((floor, rho.pow(order)?))
}

/// **`tent_uSirk_order_mehler_feasible`:** for `M ≥ 8` the order
/// `m = ⌊log₂ M⌋ + 3` stays inside the physical `+1` sector (`m ≤ M`) and the
/// Mehler/Bernoulli floor `1 − m/M ≤ (1 − 1/M)^m` is positive.
pub fn tent_order_mehler_feasible(m: u32) -> Result<bool, UsmkError> {
    let order = log_krylov_order(m)?;
    let (floor, effect) = tent_mehler_pair(m)?;
    Ok(order <= m && floor <= effect)
}

/// `uSirkBudget M m q Chor tail = Chor/M + 2 q^m / (1 − q) + tail`.
///
/// This is the pure rational U2 error budget: horizon defect, geometric U-SIRK
/// tail, and the certified omitted-space/Gauss/rounding floor.
pub fn u_sirk_budget(
    m_dim: u64,
    order: u32,
    q_sirk: Rat,
    chor: Rat,
    tail: Rat,
) -> Result<Rat, UsmkError> {
    if m_dim == 0 {
        return Err(UsmkError::SirkDomain {
            reason: "budget horizon M must be positive".into(),
        });
    }
    if q_sirk.is_negative() || q_sirk >= Rat::ONE {
        return Err(UsmkError::SirkDomain {
            reason: format!("contraction factor q = {q_sirk} must lie in [0, 1)"),
        });
    }
    let dim = Rat::from_i64(m_dim as i64)?;
    let geometric = Rat::TWO
        .mul(q_sirk.pow(order)?)?
        .div(Rat::ONE.sub(q_sirk)?)?;
    chor.div(dim)?.add(geometric)?.add(tail)
}

/// The two sides of **`tent_uSirk_U4_stopping`** as exact rationals: the
/// order-`⌊log₂ M⌋ + 3` budget and `Δ_cert`.
///
/// The hypotheses (`M ≥ 8`, `q ∈ [0, ½]`) are refused here; the conclusion is
/// the strict comparison `lhs < rhs`, which the Why3 leg ([`crate::whyml`])
/// emits as `<` rather than `<=`.
pub fn tent_u4_stopping_pair(
    m: u32,
    q_sirk: Rat,
    tail: Rat,
    delta_cert: Rat,
) -> Result<(Rat, Rat), UsmkError> {
    if m < 8 {
        return Err(UsmkError::SirkDomain {
            reason: format!("the tent U4 stopping theorem requires M ≥ 8, got {m}"),
        });
    }
    if q_sirk.is_negative() || q_sirk > Rat::HALF {
        return Err(UsmkError::SirkDomain {
            reason: format!("q = {q_sirk} must lie in [0, 1/2]"),
        });
    }
    let order = log_krylov_order(m)?;
    Ok((
        u_sirk_budget(m as u64, order, q_sirk, Rat::ZERO, tail)?,
        delta_cert,
    ))
}

/// **`tent_uSirk_U4_stopping`:** on the `±1`-commutator space the interior CCR
/// defect is zero, so the stopping budget at order `⌊log₂ M⌋ + 3` is below
/// `Δ_cert` whenever `1 < (Δ_cert − tail)·M` holds.
pub fn tent_u4_stopping_holds(
    m: u32,
    q_sirk: Rat,
    tail: Rat,
    delta_cert: Rat,
) -> Result<bool, UsmkError> {
    let (budget, delta) = tent_u4_stopping_pair(m, q_sirk, tail, delta_cert)?;
    Ok(budget < delta)
}

/// **`tent_uSirk_c6_bound`:** the dyadic `C6` Cauchy-increment solver remainder
/// along `M_q = 4^(q+2)` and `m_q = 2q + 7` is at most `1/6`.
///
/// The checker re-derives the bound on a concrete window: it verifies each
/// solver remainder `ε q` against `uSirkBudget (4^(q+2)) (2q+7) q 0 0`, verifies
/// the Cauchy increment hypothesis, and then compares the telescoped left side
/// with `Σ_{q<n} |Ŝ(q+1) − Ŝ q| + 1/6`.
pub fn tent_c6_bound_holds(
    n: usize,
    s: &[Rat],
    s_hat: &[Rat],
    eps: &[Rat],
    q_sirk: Rat,
) -> Result<bool, UsmkError> {
    if s.len() <= n || s_hat.len() <= n || eps.len() <= n {
        return Err(UsmkError::LengthMismatch {
            left: n + 1,
            right: s.len().min(s_hat.len()).min(eps.len()),
        });
    }
    if q_sirk.is_negative() || q_sirk > Rat::HALF {
        return Err(UsmkError::SirkDomain {
            reason: format!("q = {q_sirk} must lie in [0, 1/2]"),
        });
    }
    for (q, eps_q) in eps.iter().enumerate().take(n + 1) {
        let dyadic = u_sirk_budget(
            dyadic_horizon(q)?,
            2 * q as u32 + 7,
            q_sirk,
            Rat::ZERO,
            Rat::ZERO,
        )?;
        if dyadic < *eps_q {
            return Ok(false);
        }
    }
    for q in 0..n {
        let increment = s_hat[q + 1].sub(s_hat[q])?.abs();
        let solver = eps[q + 1].add(eps[q])?;
        if s[q + 1].sub(s[q])?.abs() > increment.add(solver)? {
            return Ok(false);
        }
    }
    let (lhs, rhs) = tent_c6_pair(n, s, s_hat)?;
    Ok(lhs <= rhs)
}

/// The two sides of **`tent_uSirk_c6_bound`**'s telescoped conclusion:
/// `|s_n − s_0|` against `Σ_{q<n} |Ŝ(q+1) − Ŝ q| + 1/6`.
///
/// The theorem's two premises — each solver remainder inside its dyadic
/// `uSIRKBudget`, and each physical increment inside `|ΔŜ| + ε_{q+1} + ε_q` —
/// are re-checked by [`tent_c6_bound_holds`], which reports a violated premise
/// as a `false` verdict; this pair is the conclusion the Why3 leg
/// ([`crate::whyml`]) re-checks as an integer goal.
pub fn tent_c6_pair(n: usize, s: &[Rat], s_hat: &[Rat]) -> Result<(Rat, Rat), UsmkError> {
    if s.len() <= n || s_hat.len() <= n {
        return Err(UsmkError::LengthMismatch {
            left: n + 1,
            right: s.len().min(s_hat.len()),
        });
    }
    let mut physical = Rat::ZERO;
    for q in 0..n {
        physical = physical.add(s_hat[q + 1].sub(s_hat[q])?.abs())?;
    }
    let sixth = Rat::new(1, 6)?;
    Ok((s[n].sub(s[0])?.abs(), physical.add(sixth)?))
}

/// `4^(q+2)` as a budget horizon, refusing a value outside the `u64` range
/// before any rational is formed.
fn dyadic_horizon(q: usize) -> Result<u64, UsmkError> {
    let horizon = 4u64
        .checked_pow(q as u32 + 2)
        .ok_or_else(|| UsmkError::CarrierOverflow {
            value: format!("4^{}", q + 2),
        })?;
    Ok(horizon)
}

// ── gap promotion (N4) ──────────────────────────────────────────────────────

/// A certificate record for one sector ground state: `θ` inside
/// `[θ−δ, θ+δ]` with `δ = residual + roundoff + enclosure`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorGroundWitness {
    theta: Rat,
    delta: Rat,
    lo: Rat,
    hi: Rat,
}

impl SectorGroundWitness {
    /// Re-validate the *record* (δ is the sum of its three components, the
    /// interval is ordered, `θ` lies inside it). This does not re-solve the
    /// sector; the residual itself is the numerical solver's output and is
    /// trusted exactly as `fock_sirk::Certificate` is.
    pub fn from_record(
        theta: Rat,
        residual: Rat,
        roundoff: Rat,
        enclosure: Rat,
    ) -> Result<SectorGroundWitness, UsmkError> {
        for part in [residual, roundoff, enclosure] {
            if part.is_negative() {
                return Err(UsmkError::GapNotCertified {
                    reason: "delta component is negative".into(),
                });
            }
        }
        let delta = residual.add(roundoff)?.add(enclosure)?;
        let lo = theta.sub(delta)?;
        let hi = theta.add(delta)?;
        if !(lo <= theta && theta <= hi) {
            return Err(UsmkError::GapNotCertified {
                reason: "theta is outside its own enclosure".into(),
            });
        }
        Ok(SectorGroundWitness {
            theta,
            delta,
            lo,
            hi,
        })
    }

    pub fn delta(&self) -> Rat {
        self.delta
    }
}

/// A gap estimate assembled from two sector solves. It is **not** a proof of a
/// gap: `fock_sirk::certified_mass_gap` also returns only this shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionalGap {
    lo: Rat,
    hi: Rat,
}

impl ConditionalGap {
    pub fn new(lo: Rat, hi: Rat) -> Result<ConditionalGap, UsmkError> {
        if lo > hi {
            return Err(UsmkError::InvertedEnclosure { lo, hi });
        }
        Ok(ConditionalGap { lo, hi })
    }

    pub fn lo(&self) -> Rat {
        self.lo
    }

    pub fn hi(&self) -> Rat {
        self.hi
    }

    /// The three non-forgable preconditions of N4, then the promotion.
    pub fn certify(&self, pre: &GapPreconditions) -> Result<CertifiedGap, UsmkError> {
        // 1. the odd-sector ground must be witnessed (θᵒ₀ within δᵒ).
        if pre.odd_ground.delta().is_negative() {
            return Err(UsmkError::GapNotCertified {
                reason: "odd-sector delta is negative".into(),
            });
        }
        // 2. full-space block decomposition: δ_B + 2δ_QP + δ_QQ ≤ E_tail.
        let block = pre
            .delta_b
            .add(pre.delta_qp.mul(Rat::TWO)?)?
            .add(pre.delta_qq)?;
        if block > pre.e_tail {
            return Err(UsmkError::GapNotCertified {
                reason: format!("block bound {block} exceeds E_tail {}", pre.e_tail),
            });
        }
        // 3. square-root-free Schur coercivity b² < a_head · d_tail.
        if !pre.schur_a_head.is_positive() || !pre.schur_d_tail.is_positive() {
            return Err(UsmkError::GapNotCertified {
                reason: "Schur pivot is not positive".into(),
            });
        }
        let rhs = pre.schur_a_head.mul(pre.schur_d_tail)?;
        if pre.schur_b.mul(pre.schur_b)? >= rhs {
            return Err(UsmkError::GapNotCertified {
                reason: "Schur margin b² < a_head·d_tail fails".into(),
            });
        }
        if pre.e_tail >= pre.delta_cert {
            return Err(UsmkError::GapNotCertified {
                reason: "E_tail is not below Δ_cert".into(),
            });
        }
        CertifiedGap::new(self.lo, self.hi)
    }
}

/// A certified gap. No public constructor: it exists only as the output of
/// [`ConditionalGap::certify`], so no caller can fabricate one (N4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertifiedGap {
    lo: Rat,
    hi: Rat,
}

impl CertifiedGap {
    fn new(lo: Rat, hi: Rat) -> Result<CertifiedGap, UsmkError> {
        if lo > hi {
            return Err(UsmkError::InvertedEnclosure { lo, hi });
        }
        Ok(CertifiedGap { lo, hi })
    }

    pub fn lo(&self) -> Rat {
        self.lo
    }

    pub fn hi(&self) -> Rat {
        self.hi
    }

    pub fn is_positive(&self) -> bool {
        self.lo.is_positive()
    }
}

/// The preconditions of [`ConditionalGap::certify`], as a record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GapPreconditions {
    pub odd_ground: SectorGroundWitness,
    pub delta_b: Rat,
    pub delta_qp: Rat,
    pub delta_qq: Rat,
    pub e_tail: Rat,
    pub schur_b: Rat,
    pub schur_a_head: Rat,
    pub schur_d_tail: Rat,
    pub delta_cert: Rat,
}

// ── provenance and basin guards (N6) ────────────────────────────────────────

/// Where a batch of observations came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SupportTag {
    Train,
    UnlabeledPool,
    Ood,
    TestSplit,
}

/// A pool that may feed a transfer/evidence stream. Construction refuses a
/// `TestSplit` tag and unfrozen adaptation (N6 / D0).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferPool {
    tags: Vec<SupportTag>,
    adaptation_frozen: bool,
}

impl TransferPool {
    pub fn admit(
        tags: Vec<SupportTag>,
        adaptation_frozen: bool,
    ) -> Result<TransferPool, UsmkError> {
        if !adaptation_frozen {
            return Err(UsmkError::AdaptationUnfrozen);
        }
        if tags.contains(&SupportTag::TestSplit) {
            return Err(UsmkError::TestSplitLeak);
        }
        Ok(TransferPool {
            tags,
            adaptation_frozen,
        })
    }

    pub fn tags(&self) -> &[SupportTag] {
        &self.tags
    }
}

/// A 32-byte content-addressed identity (the `pcnl/src/certificate.rs` hash).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContentId([u8; 32]);

impl ContentId {
    pub fn from_hex(s: &str) -> Result<ContentId, UsmkError> {
        if s.len() != 64 || !s.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(UsmkError::BadContentId);
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
                .map_err(|_| UsmkError::BadContentId)?;
        }
        Ok(ContentId(out))
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        self.0.iter().map(|b| format!("{b:02x}")).collect()
    }
}

macro_rules! nominal_id {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub struct $name(ContentId);

        impl $name {
            pub fn from_hex(s: &str) -> Result<$name, UsmkError> {
                Ok($name(ContentId::from_hex(s)?))
            }

            pub fn id(&self) -> ContentId {
                self.0
            }
        }
    };
}

nominal_id!(TargetId, "The satisficing target's content hash (D0).");
nominal_id!(KernelId, "The Markov proposal kernel's content hash (D0).");
nominal_id!(BasinId, "A parameter basin's content hash (S2/S4).");

/// An SWA checkpoint, tagged with the basin it was optimized in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwaCheckpoint {
    pub basin: BasinId,
    pub params: Vec<Rat>,
}

/// The basin-gated SWA average `θ_swa = K⁻¹ Σ θ_k`.
///
/// Averaging across distinct basins is refused (N6): `relu_swap_midpoint_error`
/// is a statement about endpoints of one basin's convex floor, and mixing two
/// basins samples a midpoint nobody optimized.
pub fn swa_mean(checkpoints: &[SwaCheckpoint]) -> Result<Vec<Rat>, UsmkError> {
    let first = checkpoints
        .first()
        .ok_or_else(|| UsmkError::GapNotCertified {
            reason: "no SWA checkpoints".into(),
        })?;
    let width = first.params.len();
    let k = Rat::from_i64(checkpoints.len() as i64)?;
    let mut acc = vec![Rat::ZERO; width];
    for checkpoint in checkpoints {
        if checkpoint.basin != first.basin {
            return Err(UsmkError::MixedBasins {
                left: first.basin.id().to_hex(),
                right: checkpoint.basin.id().to_hex(),
            });
        }
        if checkpoint.params.len() != width {
            return Err(UsmkError::ParameterMismatch {
                left: width,
                right: checkpoint.params.len(),
            });
        }
        for (slot, p) in acc.iter_mut().zip(&checkpoint.params) {
            *slot = slot.add(*p)?;
        }
    }
    acc.into_iter().map(|v| v.div(k)).collect()
}

/// A vector distillation target. Only the dual-head form may certify
/// uncertainty/coverage; `MeanOnly` is tagged `SpreadCollapsed` (N6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorDistillTarget {
    MeanOnly { mean: Vec<Rat> },
    Dual { mean: Vec<Rat>, spread: Vec<Rat> },
}

impl VectorDistillTarget {
    /// `mean_plus_minus`: does this target carry a spread head?
    pub fn certify_uncertainty(&self) -> Result<(), UsmkError> {
        match self {
            VectorDistillTarget::Dual { mean, spread } => {
                if mean.len() != spread.len() {
                    return Err(UsmkError::LengthMismatch {
                        left: mean.len(),
                        right: spread.len(),
                    });
                }
                Ok(())
            }
            VectorDistillTarget::MeanOnly { .. } => Err(UsmkError::SpreadCollapsed),
        }
    }

    pub fn is_spread_collapsed(&self) -> bool {
        matches!(self, VectorDistillTarget::MeanOnly { .. })
    }
}

// ── UL3b: arbitrarily large CRT finite precision ─────────────────────────────

/// `CrtFrame[k, P, S]`: `k` pairwise-coprime residue channels, the product
/// `P = ∏ mᵢ` those channels reconstruct, and the scale `S > 0` every value
/// admitted here is a multiple of `1/S`.
///
/// `U-SMK` keeps each *channel* inside the carrier (`mᵢ < 2⁶²`), so `P` is
/// tracked in `i128` and never materialized in `B` (§6, the CRT dynamic-range
/// risk). Enlarging the frame is a solver-budget choice, not a physical cutoff
/// (`crt_precision_not_continuum`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrtFrame {
    moduli: Vec<i64>,
    range: i128,
    scale: i64,
}

impl CrtFrame {
    /// `k` moduli, each `>= 2` and `< 2⁶²`, pairwise coprime, and a positive
    /// scale inside the carrier. Pairwise coprimality is the hypothesis of
    /// `ZMod.prodEquivPi`, so a frame without it cannot reconstruct at all
    /// (N12.2).
    pub fn new(moduli: Vec<i64>, scale: i64) -> Result<CrtFrame, UsmkError> {
        if moduli.is_empty() {
            return Err(UsmkError::CrtDomain {
                reason: "no residue channels".into(),
            });
        }
        if scale <= 0 || scale >= CARRIER_BOUND {
            return Err(UsmkError::CrtDomain {
                reason: format!("scale {scale} is outside (0, 2⁶²)"),
            });
        }
        let mut range: i128 = 1;
        for (i, &m) in moduli.iter().enumerate() {
            if !(2..CARRIER_BOUND).contains(&m) {
                return Err(UsmkError::CrtDomain {
                    reason: format!("modulus {m} is outside [2, 2⁶²)"),
                });
            }
            for (j, &prev) in moduli[..i].iter().enumerate() {
                if gcd_i128(prev as i128, m as i128) != 1 {
                    return Err(UsmkError::CrtDomain {
                        reason: format!("moduli {j} = {prev} and {i} = {m} are not coprime"),
                    });
                }
            }
            range = range
                .checked_mul(m as i128)
                .ok_or_else(|| UsmkError::CrtDomain {
                    reason: "the dynamic range overflows i128".into(),
                })?;
        }
        Ok(CrtFrame {
            moduli,
            range,
            scale,
        })
    }

    /// The `k` coprime moduli, in reconstruction order.
    pub fn moduli(&self) -> &[i64] {
        &self.moduli
    }

    /// `P = ∏ mᵢ`, the dynamic range of one frame.
    pub fn range(&self) -> i128 {
        self.range
    }

    /// `S`, the scale every admitted value is a multiple of `1/S` on.
    pub fn scale(&self) -> i64 {
        self.scale
    }

    /// `k`, the number of residue channels.
    pub fn channels(&self) -> usize {
        self.moduli.len()
    }

    /// The centered integer `v` with `q = v/S`, refusing a `q` whose
    /// denominator does not divide `S` and a `v` outside the wraparound guard
    /// `2·S·|q| + 1 < P` (`crtQuantInt_range_of_bound`).
    fn quantized_int(&self, value: Rat) -> Result<i128, UsmkError> {
        if self.scale % value.den() != 0 {
            return Err(UsmkError::CrtScale {
                den: value.den(),
                scale: self.scale,
            });
        }
        let v = value.num() as i128 * (self.scale / value.den()) as i128;
        let guard = 2 * v.abs() + 1;
        if guard >= self.range {
            return Err(UsmkError::CrtWraparound {
                guard: guard.to_string(),
                range: self.range.to_string(),
            });
        }
        Ok(v)
    }

    /// `crtEncode`: the `k` residues of `q`, each in `[0, mᵢ)`.
    pub fn encode(&self, value: Rat) -> Result<Vec<i64>, UsmkError> {
        let v = self.quantized_int(value)?;
        Ok(self
            .moduli
            .iter()
            .map(|&m| v.rem_euclid(m as i128) as i64)
            .collect())
    }

    /// `crtDecodeInt`: Garner reconstruction into the centered representative
    /// `|v| < P/2`, then `q = v/S`.
    pub fn decode(&self, residues: &[i64]) -> Result<Rat, UsmkError> {
        if residues.len() != self.moduli.len() {
            return Err(UsmkError::LengthMismatch {
                left: self.moduli.len(),
                right: residues.len(),
            });
        }
        let mut x: i128 = 0;
        let mut prod: i128 = 1;
        for (&m, &r) in self.moduli.iter().zip(residues) {
            let m = m as i128;
            if r < 0 || r as i128 >= m {
                return Err(UsmkError::CrtDomain {
                    reason: format!("residue {r} is not in [0, {m})"),
                });
            }
            let diff = (r as i128 - x).rem_euclid(m);
            let inv = mod_inverse(prod.rem_euclid(m), m).ok_or_else(|| UsmkError::CrtDomain {
                reason: format!("mixed radix {prod} is not invertible modulo {m}"),
            })?;
            x += prod * (diff * inv).rem_euclid(m);
            prod *= m;
        }
        if 2 * x >= self.range {
            x -= self.range;
        }
        let guard = 2 * x.abs() + 1;
        if guard >= self.range {
            return Err(UsmkError::CrtWraparound {
                guard: guard.to_string(),
                range: self.range.to_string(),
            });
        }
        Rat::from_i128(x, self.scale as i128)
    }

    /// `crtDecodeInt_crtEncode`: does the frame carry `value` through both ways?
    pub fn roundtrips(&self, value: Rat) -> Result<bool, UsmkError> {
        match self.encode(value) {
            Ok(residues) => Ok(self.decode(&residues)? == value),
            Err(UsmkError::CrtScale { .. } | UsmkError::CrtWraparound { .. }) => Ok(false),
            Err(other) => Err(other),
        }
    }

    /// `ExactCrtRat[q, S, P]`: `q.den | S` **and** `2·S·|q| + 1 < P`, the two
    /// preconditions `real_eq_uSirk_error_of_exact_crt` charges before it can
    /// assert zero quantization error (N12.3).
    pub fn rounds_exactly(&self, value: Rat) -> bool {
        self.quantized_int(value).is_ok()
    }

    /// Round to the nearest multiple of `1/S` (ties away from zero), refusing a
    /// value whose rounded integer leaves the wraparound guard.
    pub fn quantize(&self, value: Rat) -> Result<Rat, UsmkError> {
        let numerator = value.num() as i128 * self.scale as i128;
        let den = value.den() as i128;
        let magnitude = (2 * numerator.abs() + den) / (2 * den);
        let v = if numerator < 0 { -magnitude } else { magnitude };
        let guard = 2 * v.abs() + 1;
        if guard >= self.range {
            return Err(UsmkError::CrtWraparound {
                guard: guard.to_string(),
                range: self.range.to_string(),
            });
        }
        Rat::from_i128(v, self.scale as i128)
    }

    /// `crtQuantMatrix`: quantize a square reduced matrix entrywise. Each entry
    /// moves by at most `1/S`, so `‖B - quant(B)‖_op <= m/S`
    /// (`crt_sqMatrix_opNorm_le`).
    pub fn quantize_matrix(&self, b: &[Vec<Rat>]) -> Result<Vec<Vec<Rat>>, UsmkError> {
        if b.is_empty() {
            return Err(UsmkError::EmptyMatrix);
        }
        for (i, row) in b.iter().enumerate() {
            if row.len() != b.len() {
                return Err(UsmkError::NotSquare {
                    rows: b.len(),
                    row: i,
                    cols: row.len(),
                });
            }
        }
        b.iter()
            .map(|row| row.iter().map(|&x| self.quantize(x)).collect())
            .collect()
    }

    /// `crtRoundingTerm_le` / `errorBudget_crt_nonGrowth`: the rank-uniform
    /// budget needs `m <= F₀·S` at a fixed scale. Asking a fixed `S` for a
    /// larger rank is exactly what `sirk_fixed_precision_floor` forbids
    /// (N12.1).
    pub fn matrix_budget_holds(&self, m: usize, f0: i64) -> Result<bool, UsmkError> {
        if f0 <= 0 {
            return Err(UsmkError::CrtDomain {
                reason: format!("F₀ = {f0} must be positive"),
            });
        }
        Ok(m as i128 <= f0 as i128 * self.scale as i128)
    }
}

/// `HorizonSchedule.dyadicCrtScale`: `S_q = m_q · M_q`, the scale that aligns
/// `m_q / S_q = 1 / M_q`.
pub fn dyadic_crt_scale(m_q: i64, horizon_q: i64) -> Result<i64, UsmkError> {
    if m_q <= 0 || horizon_q <= 0 {
        return Err(UsmkError::CrtDomain {
            reason: format!("m_q = {m_q}, M_q = {horizon_q} must both be positive"),
        });
    }
    let s = m_q as i128 * horizon_q as i128;
    if s >= CARRIER_BOUND as i128 {
        return Err(UsmkError::CrtDomain {
            reason: format!("S_q = {s} leaves the carrier"),
        });
    }
    Ok(s as i64)
}

/// `dyadic_crt_remainder_summable`'s three-term condition, as a check:
/// `m_q <= S_q / 4^q`, i.e. `m_q · 4^q <= S_q` (`fixed_crt_scale_not_summable`
/// is the refusal when it fails at a fixed `S`).
pub fn crt_schedule_holds(m_q: i64, s_q: i64, q: u32) -> Result<bool, UsmkError> {
    if m_q <= 0 || s_q <= 0 {
        return Err(UsmkError::CrtDomain {
            reason: format!("m_q = {m_q}, S_q = {s_q} must both be positive"),
        });
    }
    let four_q = 4i128.checked_pow(q).ok_or_else(|| UsmkError::CrtDomain {
        reason: format!("4^{q} overflows i128"),
    })?;
    Ok(m_q as i128 * four_q <= s_q as i128)
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn mod_inverse(a: i128, m: i128) -> Option<i128> {
    let (mut old_r, mut new_r) = (a.rem_euclid(m), m);
    let (mut old_s, mut new_s) = (1i128, 0i128);
    while new_r != 0 {
        let q = old_r / new_r;
        let r = old_r - q * new_r;
        old_r = new_r;
        new_r = r;
        let s = old_s - q * new_s;
        old_s = new_s;
        new_s = s;
    }
    if old_r != 1 {
        None
    } else {
        Some(old_s.rem_euclid(m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: i64, d: i64) -> Rat {
        Rat::new(n, d).expect("rational")
    }

    #[test]
    fn rationals_stay_inside_the_carrier() {
        assert_eq!(r(2, 4), r(1, 2));
        assert_eq!(r(1, -2), r(-1, 2));
        assert!(Rat::new(1, 0).is_err());
        assert!(Rat::new(CARRIER_BOUND, 1).is_err());
        assert_eq!(r(1, 3).add(r(1, 6)).unwrap(), r(1, 2));
    }

    #[test]
    fn float_entry_is_exact_and_widening_is_explicit() {
        let half = Enclosure::from_f64(0.5).unwrap();
        assert_eq!(half.lo(), r(1, 2));
        assert_eq!(half.hi(), r(1, 2));
        let widened = half.roundoff(1).unwrap();
        assert!(widened.contains(r(1, 2)));
        assert!(widened.width().unwrap() > Rat::ZERO);
        assert!(Enclosure::from_f64(f64::NAN).is_err());
    }

    #[test]
    fn log_is_bracketed_not_approximated() {
        // ln 1 = 0 exactly at the centre of the bracket.
        let one = ln_enclosure(Rat::ONE, DEFAULT_LN_TERMS).unwrap();
        assert!(one.contains(Rat::ZERO));
        // ln 2 ≈ 0.6931…; the bracket must straddle it.
        let two = ln2_enclosure(DEFAULT_LN_TERMS).unwrap();
        assert!(two.contains(r(69_314_718_056, 100_000_000_000)));
        assert!(two.width().unwrap() < r(1, 1_000_000));
        // A higher degree stays on the grid instead of overflowing: the
        // enclosure remains a bracket of the same value.
        let more = ln_enclosure(Rat::TWO, 40).unwrap();
        assert!(more.contains(r(69_314_718_056, 100_000_000_000)));
    }

    #[test]
    fn gram_decides_psd_and_rank_without_sqrt() {
        let g = vec![vec![r(2, 1), r(1, 1)], vec![r(1, 1), r(2, 1)]];
        let witness = decide_gram(&g, 2).unwrap();
        assert_eq!(witness.rank, 2);
        witness.recheck(&g).unwrap();

        // rank-1 Gram matrix (two copies of the same column).
        let rank_one = vec![vec![r(1, 1), r(1, 1)], vec![r(1, 1), r(1, 1)]];
        let witness = decide_gram(&rank_one, 1).unwrap();
        assert_eq!(witness.rank, 1);
        assert!(matches!(
            decide_gram(&rank_one, 0),
            Err(UsmkError::RankExceeded { .. })
        ));
    }

    #[test]
    fn indefinite_and_asymmetric_grams_are_refused() {
        let indefinite = vec![vec![r(1, 1), r(2, 1)], vec![r(2, 1), r(1, 1)]];
        assert!(matches!(
            decide_gram(&indefinite, 2),
            Err(UsmkError::NotPsd { .. })
        ));
        let asymmetric = vec![vec![r(1, 1), r(0, 1)], vec![r(1, 1), r(1, 1)]];
        assert!(matches!(
            decide_gram(&asymmetric, 2),
            Err(UsmkError::NotSymmetric { .. })
        ));
    }

    #[test]
    fn kl_and_pinsker() {
        let p = ProbVec::new(vec![r(1, 2), r(1, 2)]).unwrap();
        let q = ProbVec::new(vec![r(1, 4), r(3, 4)]).unwrap();
        let kl = p.kl(&q, DEFAULT_LN_TERMS).unwrap();
        assert!(kl.lo() >= Rat::ZERO, "KL must be nonnegative, got {kl}");
        assert!(p.pinsker_holds(&q, DEFAULT_LN_TERMS).unwrap());
        assert!(p.pinsker_holds(&p, DEFAULT_LN_TERMS).unwrap());
        // A distribution with a zero on a positive p entry has infinite KL.
        let hostile = ProbVec::new(vec![Rat::ZERO, Rat::ONE]).unwrap();
        assert!(matches!(
            p.kl(&hostile, DEFAULT_LN_TERMS),
            Err(UsmkError::InfiniteKl { .. })
        ));
    }

    #[test]
    fn crt_frame_carries_the_exact_entry() {
        // `crt_tent_m2_entry00_exact`: M = 2, [3, 5, 7], P = 105, S = 4, 7/4.
        let frame = CrtFrame::new(vec![3, 5, 7], 4).unwrap();
        assert_eq!(frame.range(), 105);
        assert_eq!(frame.channels(), 3);
        let entry = r(7, 4);
        assert!(frame.rounds_exactly(entry));
        let residues = frame.encode(entry).unwrap();
        assert_eq!(residues, vec![1, 2, 0]);
        assert_eq!(frame.decode(&residues).unwrap(), entry);
        assert!(frame.roundtrips(entry).unwrap());
    }

    #[test]
    fn crt_wraparound_and_scale_are_refused() {
        let frame = CrtFrame::new(vec![3, 5, 7], 4).unwrap();
        // 14·4 = 56, so 2·S·|x| + 1 = 113 >= P = 105: unchecked wraparound (N12.2).
        assert!(matches!(
            frame.encode(r(14, 1)),
            Err(UsmkError::CrtWraparound { .. })
        ));
        assert!(!frame.rounds_exactly(r(14, 1)));
        // A denominator that does not divide S is not CRT-representable (N12.3).
        assert!(matches!(
            frame.encode(r(1, 3)),
            Err(UsmkError::CrtScale { .. })
        ));
        // Just inside the guard still round-trips (12·4 = 48, 2·48 + 1 = 97 < 105).
        assert!(frame.roundtrips(r(12, 1)).unwrap());
        // 13·4 = 52 gives 2·52 + 1 = 105 = P, so it is refused too.
        assert!(!frame.roundtrips(r(13, 1)).unwrap());
        // Moduli must be coprime and at least 2.
        assert!(matches!(
            CrtFrame::new(vec![4, 6], 2),
            Err(UsmkError::CrtDomain { .. })
        ));
        assert!(matches!(
            CrtFrame::new(vec![6, 9], 2),
            Err(UsmkError::CrtDomain { .. })
        ));
        assert!(matches!(
            CrtFrame::new(vec![1, 5], 2),
            Err(UsmkError::CrtDomain { .. })
        ));
        assert!(matches!(
            CrtFrame::new(vec![3, 5], 0),
            Err(UsmkError::CrtDomain { .. })
        ));
    }

    #[test]
    fn crt_matrix_quantization_is_bounded_by_the_rank() {
        let frame = CrtFrame::new(vec![3, 5, 7], 4).unwrap();
        let b = vec![vec![r(7, 4), r(1, 8)], vec![r(1, 8), r(3, 2)]];
        let q = frame.quantize_matrix(&b).unwrap();
        for (row_b, row_q) in b.iter().zip(&q) {
            for (&x, &y) in row_b.iter().zip(row_q) {
                let err = x.sub(y).unwrap().abs();
                assert!(err <= r(1, 4), "entry error {err} exceeds 1/S");
            }
        }
        // ‖B - Q‖_F <= m/S for this 2×2, which is the entrywise sum.
        let frob: Rat = b
            .iter()
            .flatten()
            .zip(q.iter().flatten())
            .map(|(&x, &y)| x.sub(y).unwrap().pow(2).unwrap())
            .try_fold(Rat::ZERO, |acc, e| acc.add(e))
            .unwrap();
        assert!(frob <= r(1, 1));
        // m <= F₀·S is the fixed-scale budget (N12.1).
        assert!(frame.matrix_budget_holds(8, 2).unwrap());
        assert!(!frame.matrix_budget_holds(9, 2).unwrap());
        assert!(frame.matrix_budget_holds(4, 1).unwrap());
        assert!(frame.quantize_matrix(&[vec![r(1, 1), r(0, 1)]]).is_err());
    }

    #[test]
    fn dyadic_schedule_scales_with_the_horizon() {
        // S_q = m_q · M_q aligns m_q / S_q = 1 / M_q.
        assert_eq!(dyadic_crt_scale(3, 4).unwrap(), 12);
        assert!(dyadic_crt_scale(0, 4).is_err());
        assert!(dyadic_crt_scale(1, CARRIER_BOUND).is_err());
        // m_q <= S_q / 4^q at q = 0, 1; refused once the remainder stops
        // shrinking (`fixed_crt_scale_not_summable`).
        assert!(crt_schedule_holds(8, 8, 0).unwrap());
        assert!(crt_schedule_holds(2, 8, 1).unwrap());
        assert!(!crt_schedule_holds(3, 8, 1).unwrap());
        assert!(!crt_schedule_holds(1, 8, 2).unwrap());
    }

    #[test]
    fn mixed_basins_and_test_split_are_refused() {
        let a = BasinId::from_hex(&"aa".repeat(32)).unwrap();
        let b = BasinId::from_hex(&"bb".repeat(32)).unwrap();
        let one = SwaCheckpoint {
            basin: a,
            params: vec![Rat::ONE],
        };
        let two = SwaCheckpoint {
            basin: b,
            params: vec![Rat::TWO],
        };
        assert!(swa_mean(std::slice::from_ref(&one)).is_ok());
        assert!(matches!(
            swa_mean(&[one, two]),
            Err(UsmkError::MixedBasins { .. })
        ));
        assert!(TransferPool::admit(vec![SupportTag::Train], true).is_ok());
        assert!(matches!(
            TransferPool::admit(vec![SupportTag::Train, SupportTag::TestSplit], true),
            Err(UsmkError::TestSplitLeak)
        ));
        assert!(matches!(
            TransferPool::admit(vec![SupportTag::Train], false),
            Err(UsmkError::AdaptationUnfrozen)
        ));
    }
}
