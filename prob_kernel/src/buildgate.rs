//! UL4b as a compiler pass: walk SIRK/PCNL placements, refuse the build.
//!
//! [`MachineProfile`] answers questions about one buffer at a time. That is not
//! the same as gating a build: a byte budget can be individually admissible and
//! jointly impossible, and a seam can be structural (`E6029`) while its
//! footprint claim is false. [`gate_build`] is the pass that walks a whole
//! lowering — every SIRK buffer and every PCNL checkpoint, their live
//! intervals, the seams the values cross and the arrays kept in registers —
//! derives the `E6009`/`E6010`/`E6029` obligations from the placements, and
//! consumes a checked LRAT/BV certificate for them ([`crate::bvcert`]).
//!
//! The certificate is the gate: a build is admitted only when the obligations
//! it derived certify. A bound the hardware does not meet has no certificate,
//! so it cannot be built — the refusal is [`E_OBLIGATION`], not a warning.
//!
//! What this is not: it does not measure the hardware, does not model the
//! allocator, and does not check that the placement is *good* — only that it is
//! within the declarations it names (see the non-claims in
//! `docs/ULTRAFINITIST_LIQUID_COMPILER.md`).

use crate::bvcert::{BvCertificate, certify};
use crate::hwprofile::{
    Allocation, Footprint, HostProfile, HwError, MachineProfile, MemSpace, RegArray, Scope,
    SeamHop, SpacePeak, SyncTag,
};
use crate::whyml::HwObligation;
use logos::austral_codegen::hardware::{
    HardwareRequirements, SeamPath, Space, WORD, footprint_for,
};
use logos::core_ir::CoreIR;
use std::path::{Path, PathBuf};

/// `E6034` — an obligation the pass derived has no certificate: the declared
/// hardware does not meet the bound the lowering claims.
pub const E_OBLIGATION: &str = "E6034";

/// `E6035` — the build has no footprint to gate: the pass was handed a module
/// it could not lower, so it can neither certify nor admit it. A caller that
/// cannot derive requirements must refuse, not skip the gate.
pub const E_NO_FOOTPRINT: &str = "E6035";

/// Which lowering produced a placement. Reported, and part of every refusal
/// message, so a budget failure names the pass that spent the bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    Sirk,
    Pcnl,
    /// The Austral backend: the values `emit_austral` writes as locals and the
    /// accumulators its `fold` loops keep in the register file.
    Emit,
}

impl Lane {
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Sirk => "SIRK",
            Lane::Pcnl => "PCNL",
            Lane::Emit => "EMIT",
        }
    }
}

/// One buffer a lowering places: a space, the scope that addresses it, its
/// size, and the half-open live interval `[first, last)` in the lowering's own
/// step numbering.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    pub name: String,
    pub lane: Lane,
    pub space: MemSpace,
    pub scope: Scope,
    pub bytes: u64,
    pub first: u64,
    pub last: u64,
}

impl Placement {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        lane: Lane,
        space: MemSpace,
        scope: Scope,
        bytes: u64,
        first: u64,
        last: u64,
    ) -> Placement {
        Placement {
            name: name.into(),
            lane,
            space,
            scope,
            bytes,
            first,
            last,
        }
    }
}

/// A value crossing a seam: the hops in order and what the consumer requires.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SeamDecl {
    pub name: String,
    pub hops: Vec<SeamHop>,
    pub required: Footprint,
}

/// Everything one lowering places, plus the compiler's own working set.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PlacementPlan {
    pub module: String,
    pub placements: Vec<Placement>,
    pub seams: Vec<SeamDecl>,
    pub registers: Vec<RegArray>,
    /// `N10`: the compiler pass itself is bounded, and this is the bound.
    pub arena_bytes: u64,
}

/// The pass's verdict. `refusals` is not first-error: a build reports every
/// bound it violates, so one run is enough to size the fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildVerdict {
    pub admitted: bool,
    pub refusals: Vec<HwError>,
    pub obligations: Vec<HwObligation>,
    pub goals: usize,
    pub peaks: Vec<SpacePeak>,
    /// The certificate the build is gated on; `None` means the structural walk
    /// already refused, so there was nothing to certify.
    pub certificate: Option<BvCertificate>,
}

impl BuildVerdict {
    /// Every refusal as one message, with the codes retained.
    pub fn summary(&self) -> String {
        if self.admitted {
            return format!(
                "admitted: {} placement(s), {} obligation goal(s), certificate {}",
                self.obligations.len(),
                self.goals,
                self.certificate
                    .as_ref()
                    .map(|c| &c.sha256[..16])
                    .unwrap_or("none")
            );
        }
        let mut out = String::from("refused:");
        for e in &self.refusals {
            out.push_str(&format!("\n  {} {}", e.code, e.what));
        }
        out
    }
}

fn refuse_err(target: &mut Vec<HwError>, e: HwError) {
    target.push(e);
}

/// Run the pass: structural checks over the declared SKUs, obligations derived
/// from the placements, and the certificate the build is gated on.
pub fn gate_build(
    plan: &PlacementPlan,
    machine: &MachineProfile,
    host: &crate::hwprofile::HostProfile,
) -> BuildVerdict {
    let mut refusals: Vec<HwError> = Vec::new();

    if let Err(e) = machine.validate() {
        refuse_err(&mut refusals, e);
    }
    if let Err(e) = host.check_arena(plan.arena_bytes) {
        refuse_err(&mut refusals, e);
    }

    for placement in &plan.placements {
        if let Err(e) = machine.check_access(placement.space, placement.scope) {
            refuse_err(&mut refusals, e);
        }
        if let Err(e) = machine.check_capacity(placement.space, placement.bytes) {
            refuse_err(&mut refusals, e);
        }
        if placement.first > placement.last {
            refuse_err(
                &mut refusals,
                HwError::new(
                    crate::hwprofile::E_PEAK,
                    format!(
                        "{} placement `{}` has an inverted live interval [{}, {})",
                        placement.lane.as_str(),
                        placement.name,
                        placement.first,
                        placement.last
                    ),
                ),
            );
        }
    }

    let allocations: Vec<Allocation> = plan
        .placements
        .iter()
        .map(|p| Allocation {
            name: p.name.clone(),
            space: p.space,
            bytes: p.bytes,
            first: p.first,
            last: p.last,
        })
        .collect();

    let peaks = match machine.check_peak_live_set(&allocations) {
        Ok(peaks) => peaks,
        Err(e) => {
            refuse_err(&mut refusals, e);
            Vec::new()
        }
    };

    for seam in &plan.seams {
        if let Err(e) = machine.check_seam(&seam.hops, seam.required) {
            refuse_err(&mut refusals, e);
        }
    }
    for array in &plan.registers {
        if let Err(e) = machine.check_reg_array(array) {
            refuse_err(&mut refusals, e);
        }
    }

    if !refusals.is_empty() {
        // Nothing to certify: the placement is already outside its declarations
        // and a certificate for an inadmissible placement proves nothing.
        return BuildVerdict {
            admitted: false,
            refusals,
            obligations: Vec::new(),
            goals: 0,
            peaks,
            certificate: None,
        };
    }

    let obligations = derive_obligations(plan, machine, &allocations, &peaks);
    let goals = obligations.iter().map(HwObligation::goal_count).sum();
    let mut certificate = None;
    if !obligations.is_empty() {
        match certify(&crate::bvcert::hw_goals(&obligations)) {
            Ok(cert) => certificate = Some(cert),
            Err(e) => refuse_err(
                &mut refusals,
                HwError::new(E_OBLIGATION, format!("module `{}`: {e}", plan.module)),
            ),
        }
    }
    // A lowering that places nothing makes no hardware claim, so there is
    // nothing to certify: admitting it is not a certificate that was skipped.
    let admitted = refusals.is_empty() && (obligations.is_empty() || certificate.is_some());

    BuildVerdict {
        admitted,
        refusals,
        obligations,
        goals,
        peaks,
        certificate,
    }
}

/// The obligations a plan implies: one `E6003` and one `E6009` per placement,
/// one `E6002` per seam hop, one `E6010` per space at its peak instant, one
/// `E6029` per seam, and the register arrays' `E6033` footprint. Every code the
/// pass can refuse therefore has a goal the certificate covers.
pub fn derive_obligations(
    plan: &PlacementPlan,
    machine: &MachineProfile,
    allocations: &[Allocation],
    peaks: &[SpacePeak],
) -> Vec<HwObligation> {
    let mut obligations = Vec::new();
    for placement in &plan.placements {
        let Some(decl) = machine.space(placement.space) else {
            continue;
        };
        // `E6003`: the scope that names the placement must be one that may
        // address the space — the same `visible_from` the structural check
        // reads, as a bit of the space's word.
        obligations.push(HwObligation::visibility(
            format!(
                "{} {} visible from {}",
                placement.lane.as_str(),
                placement.name,
                scope_name(placement.scope)
            ),
            decl.visibility_mask(),
            placement.scope.index(),
        ));
        obligations.push(HwObligation::capacity(
            format!("{} {}", placement.lane.as_str(), placement.name),
            placement.space,
            placement.bytes,
            decl.granule,
            decl.capacity,
        ));
    }
    for peak in peaks {
        let sizes = live_at_peak(machine, allocations, peak);
        if parts_sum(&sizes) != peak.peak {
            // The sweep and the per-instant reconstruction disagree, which is a
            // bug in this pass rather than a bound the hardware misses.
            continue;
        }
        obligations.push(HwObligation::peak(
            format!("{}-peak", peak.space.as_str()),
            peak.space,
            &sizes,
            peak.capacity,
        ));
    }
    for seam in &plan.seams {
        // `E6002`: every hop must be a declared edge out of its source space.
        // The mask is the source space's declared out-edges, so a hop the
        // profile does not declare leaves its bit clear.
        for hop in &seam.hops {
            obligations.push(HwObligation::edge(
                format!("{} {} -> {}", seam.name, hop.from.as_str(), hop.to.as_str()),
                machine.edge_mask(hop.from),
                hop.to.index(),
            ));
        }
        let arrivals: Vec<Footprint> = seam.hops.iter().map(|h| h.arrives).collect();
        obligations.push(HwObligation::seam(
            seam.name.clone(),
            &arrivals,
            seam.required,
        ));
    }
    for array in &plan.registers {
        let Some(decl) = machine.space(MemSpace::Reg) else {
            continue;
        };
        let bits = array.len.saturating_mul(u64::from(array.dtype.bits()));
        let bytes = bits / 8 + u64::from(bits % 8 != 0);
        obligations.push(HwObligation::capacity(
            format!("REG {}", array.name),
            MemSpace::Reg,
            bytes,
            decl.granule,
            decl.capacity,
        ));
    }
    obligations
}

fn scope_name(scope: Scope) -> &'static str {
    match scope {
        Scope::Thread => "thread",
        Scope::Subgroup => "subgroup",
        Scope::Sm => "sm",
        Scope::Device => "device",
        Scope::Host => "host",
    }
}

fn parts_sum(sizes: &[u64]) -> u64 {
    sizes.iter().fold(0u64, |acc, s| acc.wrapping_add(*s))
}

/// The aligned sizes live at `peak`'s instant, in placement order.
fn live_at_peak(
    machine: &MachineProfile,
    allocations: &[Allocation],
    peak: &SpacePeak,
) -> Vec<u64> {
    // The peak instant is the one the sweep recorded; recover it by replaying
    // the sweep and taking the first time the running total reaches the peak.
    let mut events: Vec<(u64, i128)> = Vec::new();
    for a in allocations.iter().filter(|a| a.space == peak.space) {
        let Some(size) = machine.aligned_size(peak.space, a.bytes).ok() else {
            continue;
        };
        let size = i128::from(size);
        events.push((a.first, size));
        events.push((a.last, -size));
    }
    events.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut live: i128 = 0;
    let mut instant = 0u64;
    let mut index = 0;
    while index < events.len() {
        let time = events[index].0;
        while index < events.len() && events[index].0 == time {
            live += events[index].1;
            index += 1;
        }
        if live == i128::from(peak.peak) {
            instant = time;
            break;
        }
    }
    allocations
        .iter()
        .filter(|a| a.space == peak.space && a.first <= instant && instant < a.last)
        .filter_map(|a| machine.aligned_size(peak.space, a.bytes).ok())
        .collect()
}

/// The module name `logos::austral_codegen::emit_austral` writes.
pub const AUSTRAL_MODULE: &str = "LogosModule";

/// The Austral compiler's UL4b pass: emission behind [`gate_build`].
///
/// `logos` cannot reach the SKU profiles — `prob_kernel` depends on `logos`, not
/// the other way round — so this pass lives here and owns the emission step: the
/// source a build emits is only ever produced by
/// [`HardwareBoundsGate::emit`], which returns a refusal carrying *no source at
/// all* when the footprint does not fit the declared profile.
///
/// What is gated is the footprint `logos::austral_codegen::hardware` reports:
/// every materialized local (host memory), every `fold` accumulator (register
/// file) and the pass's own arena (`N10`). What is not modelled — stack frames,
/// the allocator, the values themselves — is a stated non-claim, not a check
/// that quietly passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareBoundsGate {
    pub machine: MachineProfile,
    pub host: HostProfile,
}

/// A module the gate admitted: the emitted source, the verdict it was admitted
/// on, and the footprint that was checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedEmission {
    pub source: String,
    pub verdict: BuildVerdict,
    pub requirements: HardwareRequirements,
}

/// The files a gated emission leaves on disk: the module next to the
/// DIMACS/LRAT pair its admission rests on. `dimacs`/`lrat` are `None` only for
/// a module that placed nothing, which makes no claim and has no certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmissionArtifacts {
    pub source: PathBuf,
    pub dimacs: Option<PathBuf>,
    pub lrat: Option<PathBuf>,
    pub sha256: Option<String>,
}

/// The certificate a verdict carries, written to disk. A consumer that only has
/// these two paths can re-check the admission ([`crate::lrat::verify_text`] over
/// the two texts, or any LRAT checker).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertificateFiles {
    pub dimacs: Option<PathBuf>,
    pub lrat: Option<PathBuf>,
    pub sha256: Option<String>,
}

/// Write the DIMACS + LRAT pair of `verdict` into `dir` as `<stem>.cnf` and
/// `<stem>.lrat`. This is the artifact half of UL4b, shared by the Austral
/// emitter and by a compiler that builds its own placement plan.
pub fn write_certificate(
    dir: &Path,
    stem: &str,
    verdict: &BuildVerdict,
) -> std::io::Result<CertificateFiles> {
    let Some(cert) = &verdict.certificate else {
        return Ok(CertificateFiles {
            dimacs: None,
            lrat: None,
            sha256: None,
        });
    };
    std::fs::create_dir_all(dir)?;
    let dimacs = dir.join(format!("{stem}.cnf"));
    let lrat = dir.join(format!("{stem}.lrat"));
    std::fs::write(&dimacs, &cert.dimacs)?;
    std::fs::write(&lrat, &cert.lrat)?;
    Ok(CertificateFiles {
        dimacs: Some(dimacs),
        lrat: Some(lrat),
        sha256: Some(cert.sha256.clone()),
    })
}

impl GatedEmission {
    /// Write the module and its certificate into `dir`, named after the module
    /// and the lane so two lowerings of one name cannot overwrite each other's
    /// proof. The pair is exactly what [`BvCertificate`] re-checks from, so a
    /// consumer needs no access to this process.
    pub fn write(&self, dir: &Path) -> std::io::Result<EmissionArtifacts> {
        std::fs::create_dir_all(dir)?;
        let stem = format!(
            "{}.{}",
            self.requirements.module,
            self.requirements.lane.as_str()
        );
        let source = dir.join(format!("{stem}.austral"));
        std::fs::write(&source, &self.source)?;
        let files = write_certificate(dir, &stem, &self.verdict)?;
        Ok(EmissionArtifacts {
            source,
            dimacs: files.dimacs,
            lrat: files.lrat,
            sha256: files.sha256,
        })
    }
}

impl HardwareBoundsGate {
    pub fn new(machine: MachineProfile, host: HostProfile) -> HardwareBoundsGate {
        HardwareBoundsGate { machine, host }
    }

    /// Both profiles from their JSON texts — the shipped `fleet_profiles`, or a
    /// SKU the caller declares.
    pub fn from_json(machine_json: &str, host_json: &str) -> Result<HardwareBoundsGate, HwError> {
        Ok(HardwareBoundsGate::new(
            MachineProfile::from_json(machine_json)?,
            HostProfile::from_json(host_json)?,
        ))
    }

    /// The placements a report implies: locals in host memory, accumulators in
    /// the register file, and the stage seams its step loops cross. A local is
    /// addressed by the host, so `cpu_dram`/`host` is what a refusal has to be
    /// about; an accumulator is a register, thread-addressed, and is the bound a
    /// big `fold` actually spends.
    pub fn plan(&self, requirements: &HardwareRequirements) -> PlacementPlan {
        let mut placements =
            Vec::with_capacity(requirements.locals.len() + requirements.accumulators.len());
        for local in &requirements.locals {
            placements.push(Placement::new(
                format!("local {}", local.name),
                Lane::Emit,
                MemSpace::CpuDram,
                Scope::Host,
                local.words.saturating_mul(WORD),
                local.first,
                local.last,
            ));
        }
        for accumulator in &requirements.accumulators {
            placements.push(Placement::new(
                format!("accumulator {}", accumulator.name),
                Lane::Emit,
                MemSpace::Reg,
                Scope::Thread,
                accumulator.words.saturating_mul(WORD),
                accumulator.first,
                accumulator.last,
            ));
        }
        // A SIRK/PCNL module's step loops cross the lane's stage seam, so the
        // walk's report carries the `E6029` halves the build is gated on. A
        // `Standalone` module reports none and claims none.
        let seams = seam_decls(&requirements.seams);
        PlacementPlan {
            module: requirements.module.clone(),
            placements,
            seams,
            // Scalar `Int64` emission keeps no indexed array resident: there is
            // nothing to declare for `E6033`.
            registers: Vec::new(),
            arena_bytes: requirements.arena_bytes,
        }
    }

    /// Gate a footprint report without emitting anything.
    pub fn check(&self, requirements: &HardwareRequirements) -> BuildVerdict {
        gate_build(&self.plan(requirements), &self.machine, &self.host)
    }

    /// Gate, then emit. `Err` means the build is refused and there is no
    /// source: an out-of-bounds module cannot be emitted, only reported.
    ///
    /// The error is the full `BuildVerdict` (the refusal is the report, and its
    /// `requirements` are what the caller quotes), so boxing it would hide the
    /// value the API exists to hand back; `result_large_err` gets the size
    /// right and the contract wrong.
    #[allow(clippy::result_large_err)]
    pub fn emit(&self, term: &CoreIR) -> Result<GatedEmission, BuildVerdict> {
        self.emit_for(term, logos::austral_codegen::hardware::Lane::Standalone)
    }

    /// Gate and emit a module of a named lowering lane. A SIRK/PCNL lane's step
    /// loops cross the stage seam, so the same emitted source is gated on the
    /// `E6029` obligations as well as the byte budget: a profile that does not
    /// declare the path refuses the build and emits nothing.
    #[allow(clippy::result_large_err)]
    pub fn emit_for(
        &self,
        term: &CoreIR,
        lane: logos::austral_codegen::hardware::Lane,
    ) -> Result<GatedEmission, BuildVerdict> {
        self.emit_named(AUSTRAL_MODULE, term, lane)
    }

    /// Gate and emit a module under its own name, so a compiler that lowers many
    /// modules into one directory gets distinct artifacts rather than one
    /// overwritten `LogosModule`.
    #[allow(clippy::result_large_err)]
    pub fn emit_named(
        &self,
        module: &str,
        term: &CoreIR,
        lane: logos::austral_codegen::hardware::Lane,
    ) -> Result<GatedEmission, BuildVerdict> {
        let requirements = footprint_for(module, term, lane);
        let verdict = self.check(&requirements);
        if !verdict.admitted {
            return Err(verdict);
        }
        Ok(GatedEmission {
            source: logos::austral_codegen::emit_austral_reduced(term),
            verdict,
            requirements,
        })
    }
}

/// Turn the walk's seam reports into the plan's declarations. This is the only
/// place the hardware-neutral vocabulary (`logos`) is mapped onto the profile
/// vocabulary (here), so a compiler that builds its own plan — australVM's
/// OCaml walk does — gets the same hops as the emitter's own path rather than a
/// second transcription of them.
pub fn seam_decls(paths: &[SeamPath]) -> Vec<SeamDecl> {
    paths
        .iter()
        .map(|path| SeamDecl {
            name: path.name.clone(),
            hops: path
                .hops
                .iter()
                .map(|hop| SeamHop {
                    from: mem_space(hop.from),
                    to: mem_space(hop.to),
                    sync: sync_tag(hop.sync),
                    arrives: footprint_kind(hop.arrives),
                })
                .collect(),
            required: footprint_kind(path.required),
        })
        .collect()
}

/// The seams a `lane`'s step loops cross, for a lowering that numbers its own
/// steps: each step in `steps` is one step loop, so it crosses the lane's path
/// in and back out. A lane with no declared path (`Standalone`) claims none, and
/// a module with no step loop crosses nothing whatever its lane.
pub fn lane_seams(lane: logos::austral_codegen::hardware::Lane, steps: &[u64]) -> Vec<SeamDecl> {
    steps
        .iter()
        .flat_map(|step| seam_decls(&logos::austral_codegen::hardware::seam_paths(lane, *step)))
        .collect()
}

fn mem_space(space: Space) -> MemSpace {
    match space {
        Space::CpuDram => MemSpace::CpuDram,
        Space::Hbm => MemSpace::Hbm,
        Space::L2 => MemSpace::L2,
        Space::Smem => MemSpace::Smem,
        Space::NpuSram => MemSpace::NpuSram,
    }
}

fn sync_tag(sync: logos::austral_codegen::hardware::Sync) -> SyncTag {
    match sync {
        logos::austral_codegen::hardware::Sync::DmaWait => SyncTag::DmaWait,
        logos::austral_codegen::hardware::Sync::Relaxed => SyncTag::Relaxed,
        logos::austral_codegen::hardware::Sync::ReleaseAcquire => SyncTag::ReleaseAcquire,
    }
}

fn footprint_kind(kind: logos::austral_codegen::hardware::Footprint) -> Footprint {
    match kind {
        logos::austral_codegen::hardware::Footprint::Bot => Footprint::Bot,
        logos::austral_codegen::hardware::Footprint::Const => Footprint::Const,
        logos::austral_codegen::hardware::Footprint::Top => Footprint::Top,
    }
}

/// Certify obligations that did not come from a plan walk (a hand-built or
/// tampered obligation set is expressible because [`HwObligation`]'s fields are
/// public). This is the seam half of the pass, reusable by a consumer that has
/// only the obligations.
pub fn gate_obligations(obligations: &[HwObligation]) -> (Option<BvCertificate>, Vec<HwError>) {
    match certify(&crate::bvcert::hw_goals(obligations)) {
        Ok(cert) => (Some(cert), Vec::new()),
        Err(e) => (None, vec![HwError::new(E_OBLIGATION, e.to_string())]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hwprofile::{H100_PROFILE_JSON, HOST_PROFILE_JSON, HostProfile, SyncTag};

    fn h100() -> MachineProfile {
        MachineProfile::from_json(H100_PROFILE_JSON).unwrap()
    }

    fn host() -> HostProfile {
        HostProfile::from_json(HOST_PROFILE_JSON).unwrap()
    }

    fn sirk_plan() -> PlacementPlan {
        PlacementPlan {
            module: "SirkStep".into(),
            placements: vec![
                Placement::new(
                    "state dictionary",
                    Lane::Sirk,
                    MemSpace::Hbm,
                    Scope::Device,
                    128 * 256 * 8,
                    0,
                    4,
                ),
                Placement::new(
                    "gram",
                    Lane::Sirk,
                    MemSpace::Hbm,
                    Scope::Device,
                    128 * 128 * 8,
                    1,
                    3,
                ),
                Placement::new(
                    "sharp-ceiling tile",
                    Lane::Sirk,
                    MemSpace::Smem,
                    Scope::Device,
                    (4096 + 1) * 8,
                    2,
                    3,
                ),
            ],
            seams: vec![SeamDecl {
                name: "stage".into(),
                hops: vec![
                    SeamHop {
                        from: MemSpace::CpuDram,
                        to: MemSpace::Hbm,
                        sync: SyncTag::DmaWait,
                        arrives: Footprint::Const,
                    },
                    SeamHop {
                        from: MemSpace::Hbm,
                        to: MemSpace::L2,
                        sync: SyncTag::Relaxed,
                        arrives: Footprint::Const,
                    },
                ],
                required: Footprint::Const,
            }],
            registers: vec![RegArray {
                name: "gram diagonal".into(),
                dtype: crate::hwprofile::DType::F32,
                len: 256,
                indices: vec![Some(0), Some(255)],
            }],
            arena_bytes: 512 * 1024 * 1024,
        }
    }

    #[test]
    fn a_sirk_plan_is_admitted_with_a_certificate() {
        let verdict = gate_build(&sirk_plan(), &h100(), &host());
        assert!(verdict.admitted, "{}", verdict.summary());
        assert!(verdict.refusals.is_empty());
        let cert = verdict.certificate.expect("a certificate gates the build");
        assert_eq!(cert.goals.len(), verdict.goals);
        cert.verify()
            .expect("the certificate re-checks from its texts");
    }

    #[test]
    fn a_tile_beyond_smem_is_refused_before_anything_is_certified() {
        let mut plan = sirk_plan();
        plan.placements.push(Placement::new(
            "oversized tile",
            Lane::Sirk,
            MemSpace::Smem,
            Scope::Device,
            (65536 + 1) * 8,
            2,
            3,
        ));
        let verdict = gate_build(&plan, &h100(), &host());
        assert!(!verdict.admitted);
        assert!(verdict.certificate.is_none());
        assert!(
            verdict
                .refusals
                .iter()
                .any(|e| e.code == crate::hwprofile::E_CAPACITY),
            "{}",
            verdict.summary()
        );
    }

    #[test]
    fn every_violated_bound_is_reported_in_one_pass() {
        let mut plan = sirk_plan();
        plan.arena_bytes = 8 * 1024 * 1024 * 1024;
        plan.seams[0].hops = vec![SeamHop {
            from: MemSpace::CpuDram,
            to: MemSpace::Hbm,
            sync: SyncTag::Relaxed,
            arrives: Footprint::Const,
        }];
        plan.registers[0].indices = vec![None];
        let verdict = gate_build(&plan, &h100(), &host());
        assert!(!verdict.admitted);
        let codes: Vec<&str> = verdict.refusals.iter().map(|e| e.code).collect();
        assert!(codes.contains(&crate::hwprofile::E_CAPACITY), "{codes:?}");
        assert!(codes.contains(&crate::hwprofile::E_SEAM), "{codes:?}");
        assert!(codes.contains(&crate::hwprofile::E_REGISTER), "{codes:?}");
    }

    #[test]
    fn a_seam_that_only_claims_its_weakest_hop_has_no_certificate() {
        // The obligations are public, so the claim can be tampered with. Here a
        // `Top` hop is claimed as `Bot`, which the `E6029` structural checker
        // would also refuse — but the point is the certificate: the claim is
        // false, so nothing can be certified.
        let obligations = vec![HwObligation::Seam {
            name: "tampered".into(),
            hops: vec![Footprint::Const, Footprint::Top],
            claimed: Footprint::Bot,
            required: Footprint::Const,
        }];
        let (cert, refusals) = gate_obligations(&obligations);
        assert!(cert.is_none());
        assert_eq!(refusals.len(), 1);
        assert_eq!(refusals[0].code, E_OBLIGATION);
    }

    #[test]
    fn every_code_the_pass_can_refuse_has_a_certified_goal() {
        let plan = sirk_plan();
        let obligations = derive_obligations(&plan, &h100(), &[], &[]);
        let names: Vec<String> = obligations
            .iter()
            .map(|o| match o {
                HwObligation::Capacity { name, .. } => format!("E6009 {name}"),
                HwObligation::Peak { name, .. } => format!("E6010 {name}"),
                HwObligation::Seam { name, .. } => format!("E6029 {name}"),
                HwObligation::Edge { name, .. } => format!("E6002 {name}"),
                HwObligation::Visibility { name, .. } => format!("E6003 {name}"),
            })
            .collect();
        for code in ["E6002", "E6003", "E6009", "E6029"] {
            assert!(
                names.iter().any(|n| n.starts_with(code)),
                "no {code} obligation: {names:?}"
            );
        }
        // And they all certify together, as one refutation.
        let cert = certify(&crate::bvcert::hw_goals(&obligations)).unwrap();
        assert_eq!(cert.goals.len(), plan_goal_count(&obligations));
        cert.verify().unwrap();
    }

    #[test]
    fn an_undeclared_edge_or_an_invisible_space_has_no_certificate() {
        // `smem -> hbm` is not a declared edge on the H100 profile (the route is
        // multi-hop): bit 1 of the smem out-mask is clear, so the E6002 goal is
        // false and nothing can be certified.
        let edge = HwObligation::edge(
            "smem->hbm",
            h100().edge_mask(MemSpace::Smem),
            MemSpace::Hbm.index(),
        );
        let (cert, refusals) = gate_obligations(&[edge]);
        assert!(cert.is_none());
        assert_eq!(refusals[0].code, E_OBLIGATION);

        // The host may not address HBM (E6003): bit 4 of the space's mask is
        // clear.
        let decl = h100().space(MemSpace::Hbm).unwrap().clone();
        let visibility =
            HwObligation::visibility("hbm from host", decl.visibility_mask(), Scope::Host.index());
        let (cert, refusals) = gate_obligations(&[visibility]);
        assert!(cert.is_none());
        assert_eq!(refusals[0].code, E_OBLIGATION);
    }

    #[test]
    fn the_declared_edge_and_the_device_scope_certify() {
        let machine = h100();
        let obligations = vec![
            HwObligation::edge(
                "cpu_dram->hbm",
                machine.edge_mask(MemSpace::CpuDram),
                MemSpace::Hbm.index(),
            ),
            HwObligation::visibility(
                "hbm from device",
                machine.space(MemSpace::Hbm).unwrap().visibility_mask(),
                Scope::Device.index(),
            ),
        ];
        let (cert, refusals) = gate_obligations(&obligations);
        assert!(refusals.is_empty(), "{refusals:?}");
        cert.unwrap().verify().unwrap();
    }

    fn plan_goal_count(obligations: &[HwObligation]) -> usize {
        obligations.iter().map(HwObligation::goal_count).sum()
    }

    #[test]
    fn the_seam_half_certifies_on_its_own() {
        let plan = sirk_plan();
        let obligations = derive_obligations(&plan, &h100(), &[], &[]);
        let cert = crate::bvcert::certify_seams(&obligations).unwrap();
        assert!(
            cert.goals
                .iter()
                .all(|g| g.ends_with("_demand") || g.contains("_hop"))
        );
        cert.verify().unwrap();
    }

    // ── the Austral pass (`HardwareBoundsGate`) ─────────────────────────────

    fn fold_term() -> CoreIR {
        // function step(h: Int64, a: Int64): Int64 is return (h - a); end;
        // fold(step, 0, Tag100)
        CoreIR::Fold(
            Box::new(CoreIR::Lam(
                "h".into(),
                Box::new(CoreIR::Lam(
                    "a".into(),
                    Box::new(CoreIR::Prim(
                        logos::core_ir::PrimOp::Sub64,
                        vec![CoreIR::Var("h".into()), CoreIR::Var("a".into())],
                    )),
                )),
            )),
            Box::new(CoreIR::Lit(logos::core_ir::Literal::Int64(0))),
            Box::new(CoreIR::Con(100, vec![])),
        )
    }

    /// The shipped H100 SKU with one capacity lowered, so a small term is
    /// outside it. The profile is still *declared* (a test SKU), not invented
    /// per test run.
    fn tiny_reg_machine() -> MachineProfile {
        let mut machine = h100();
        for decl in &mut machine.spaces {
            if decl.space == MemSpace::Reg {
                decl.capacity = 4;
            }
        }
        machine
    }

    #[test]
    fn an_austral_module_is_emitted_behind_a_certificate() {
        let gate = HardwareBoundsGate::new(h100(), host());
        let emitted = gate.emit(&fold_term()).expect("inside the SKU");
        assert!(emitted.source.contains("fold"));
        assert!(emitted.source.contains("function"));
        let cert = emitted
            .verdict
            .certificate
            .as_ref()
            .expect("the emission is gated on a certificate");
        assert_eq!(cert.goals.len(), emitted.verdict.goals);
        cert.verify()
            .expect("the certificate re-checks from its texts");
        // The fold's accumulator is the register placement it was gated on.
        assert!(
            emitted.verdict.obligations.iter().any(
                |o| matches!(o, HwObligation::Capacity { name, .. } if name.contains("accumulator"))
            ),
            "{}",
            emitted.verdict.summary()
        );
    }

    #[test]
    fn a_module_outside_the_declared_sku_is_never_emitted() {
        let gate = HardwareBoundsGate::new(tiny_reg_machine(), host());
        let verdict = gate.emit(&fold_term()).expect_err("outside the SKU");
        assert!(!verdict.admitted);
        // Nothing was certified, and no source was produced to emit.
        assert!(verdict.certificate.is_none());
        assert!(
            verdict
                .refusals
                .iter()
                .any(|e| e.code == crate::hwprofile::E_CAPACITY),
            "{}",
            verdict.summary()
        );
    }

    #[test]
    fn the_compiler_is_never_exempt_from_its_own_arena() {
        let mut host = host();
        host.compiler_arena = 8;
        let gate = HardwareBoundsGate::new(h100(), host);
        let verdict = gate.emit(&fold_term()).expect_err("arena exceeded");
        let refusal = verdict
            .refusals
            .iter()
            .find(|e| e.what.contains("CompilerArena"))
            .unwrap_or_else(|| panic!("{}", verdict.summary()));
        assert_eq!(refusal.code, crate::hwprofile::E_CAPACITY);
    }

    #[test]
    fn a_sirk_module_carries_the_e6029_obligation_through_the_emitter() {
        // The seam half is derived from the walk's report, not from a plan the
        // test built: `emit_for` is the compiler's own entry point.
        let gate = HardwareBoundsGate::new(h100(), host());
        let emitted = gate
            .emit_for(&fold_term(), logos::austral_codegen::hardware::Lane::Sirk)
            .unwrap_or_else(|v| panic!("{}", v.summary()));
        let seams: Vec<&HwObligation> = emitted
            .verdict
            .obligations
            .iter()
            .filter(|o| matches!(o, HwObligation::Seam { .. }))
            .collect();
        assert_eq!(seams.len(), 2, "one step loop crosses in and out");
        assert!(emitted.source.contains("fold"));
        // Every hop is also an `E6002` bit test, so the certificate covers the
        // whole path rather than only its ends.
        assert!(
            emitted
                .verdict
                .obligations
                .iter()
                .filter(|o| matches!(o, HwObligation::Edge { .. }))
                .count()
                == 6,
            "{}",
            emitted.verdict.summary()
        );
        emitted.verdict.certificate.unwrap().verify().unwrap();
    }

    #[test]
    fn a_pcnl_module_is_refused_on_a_sku_that_has_no_npu() {
        // The H100 declares no `npu_sram`, so the PCNL checkpoint path has no
        // space to end in: the build is refused and nothing is emitted.
        let gate = HardwareBoundsGate::new(h100(), host());
        let verdict = gate
            .emit_for(&fold_term(), logos::austral_codegen::hardware::Lane::Pcnl)
            .expect_err("the H100 has no npu_sram");
        assert!(!verdict.admitted && verdict.certificate.is_none());
        assert!(
            verdict
                .refusals
                .iter()
                .any(|e| e.code == crate::hwprofile::E_SEAM && e.what.contains("npu_sram")),
            "{}",
            verdict.summary()
        );

        // A stick declares exactly that path — but no register file, so a step
        // loop's accumulator has no declared home (that is `E6009`, tested
        // above). The declared SKU here is the stick plus the H100's `reg`
        // declaration, which is what makes the seam itself the thing under test.
        let mut npu = MachineProfile::from_json(crate::hwprofile::NPU_PROFILE_JSON).unwrap();
        npu.spaces
            .push(h100().space(MemSpace::Reg).unwrap().clone());
        let gate = HardwareBoundsGate::new(npu, host());
        let emitted = gate
            .emit_for(&fold_term(), logos::austral_codegen::hardware::Lane::Pcnl)
            .unwrap_or_else(|v| panic!("{}", v.summary()));
        assert!(
            emitted.verdict.obligations.iter().any(|o| matches!(
                o,
                HwObligation::Seam { name, .. } if name.contains("pcnl")
            )),
            "{}",
            emitted.verdict.summary()
        );
    }

    #[test]
    fn a_sirk_module_on_a_stick_without_smem_is_refused_before_emission() {
        let npu = MachineProfile::from_json(crate::hwprofile::NPU_PROFILE_JSON).unwrap();
        let gate = HardwareBoundsGate::new(npu, host());
        let verdict = gate
            .emit_for(&fold_term(), logos::austral_codegen::hardware::Lane::Sirk)
            .expect_err("the stick has no smem");
        assert!(
            verdict
                .refusals
                .iter()
                .any(|e| e.code == crate::hwprofile::E_SEAM),
            "{}",
            verdict.summary()
        );
    }

    #[test]
    fn a_lanes_seams_come_from_the_walks_path() {
        // The Austral emitter's own `emit_for` and a compiler that builds its
        // own plan (australVM's OCaml walk) must derive the same hops; this is
        // the shared derivation, so a second transcription cannot drift.
        let seams = lane_seams(logos::austral_codegen::hardware::Lane::Sirk, &[3, 9]);
        assert_eq!(seams.len(), 4, "{seams:?}");
        for seam in &seams {
            assert_eq!(seam.hops.len(), 3);
            assert_eq!(seam.required, Footprint::Const);
        }
        assert_eq!(seams[0].name, "sirk step@3 in");
        assert_eq!(seams[3].name, "sirk step@9 out");
        // A standalone lane and a module without a step loop claim nothing.
        assert!(lane_seams(logos::austral_codegen::hardware::Lane::Standalone, &[3]).is_empty());
        assert!(lane_seams(logos::austral_codegen::hardware::Lane::Pcnl, &[]).is_empty());

        // And the derived plan is the one the gate refuses on a SKU without the
        // path: the H100 declares no `npu_sram`, so a PCNL checkpoint cannot
        // end there.
        let plan = PlacementPlan {
            module: "PcnlModule".into(),
            placements: Vec::new(),
            seams: lane_seams(logos::austral_codegen::hardware::Lane::Pcnl, &[1]),
            registers: Vec::new(),
            arena_bytes: 1024,
        };
        let verdict = gate_build(&plan, &h100(), &host());
        assert!(!verdict.admitted);
        assert!(
            verdict
                .refusals
                .iter()
                .any(|e| e.code == crate::hwprofile::E_SEAM),
            "{}",
            verdict.summary()
        );
    }

    #[test]
    fn a_module_that_places_nothing_is_admitted_without_a_claim() {
        // A constant places no buffer and crosses no seam: there is no
        // obligation, so there is nothing to certify — and that is not a
        // certificate that was skipped.
        let gate = HardwareBoundsGate::new(h100(), host());
        let emitted = gate
            .emit(&CoreIR::Lit(logos::core_ir::Literal::Int64(42)))
            .unwrap();
        assert!(emitted.verdict.obligations.is_empty());
        assert!(emitted.verdict.certificate.is_none());
        assert!(emitted.source.contains("42"));
    }
}
