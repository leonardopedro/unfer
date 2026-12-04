//! UL4b — declarative `MachineProfile` / `HostProfile` and the hardware-bound
//! checks (`E6002`, `E6003`, `E6009`, `E6010`, `E6029`, `E6033`).
//!
//! The ultrafinitist compiler plan
//! ([PLAN_ULTRAFINITIST_LIQUID_COMPILER](PLAN_ULTRAFINITIST_LIQUID_COMPILER.md)
//! §3.4.1, A6) refuses to treat any memory space as implicitly infinite or
//! ambient: every `Horizon[D, M, R, B]` is anchored to a finite, declarative
//! SKU profile. This module is the schema and the checks — the Rust half of
//! `HardwareBoundsGate`.
//!
//! Five rules from the plan are load-bearing here:
//!
//! 1. **No fabricated spaces (N9).** A profile declares a space only if the
//!    hardware has it; asking for an undeclared space is `E6009`, never a
//!    default capacity. The shipped `fleet_profiles/` are honest SKUs (the NPU
//!    stick genuinely has no `SMEM`, so placing scratch there is refused).
//! 2. **Every hardware number carries provenance (N9).** `provenance` is a
//!    required field, so a profile that omits its `spec:`/`measured:`/
//!    `unverified` tag fails to parse at all.
//! 3. **Transfers are explicit and linear (E6002).** Moving bytes between
//!    spaces requires a declared, directional edge — a `uma: true` zero-cost
//!    boundary still has to be declared, so unified addressing never becomes an
//!    implicit copy.
//!
//! 4. **Every hop is a seam (`E6029`).** A seam is a chain of hops whose bit
//!    footprint is carried in the `Bot`/`Const`/`Top` abstraction; the profile
//!    decides which sync tag each hop may use (a relaxed hop must stay inside
//!    one scope, and arriving in host memory needs the DMA wait, not a fence),
//!    and a chain is only as strong as its weakest hop.
//! 5. **`REG` placement is static (`E6033`).** A register-resident array admits
//!    only compile-time-constant, in-range indices and only dtypes the
//!    topology declares; when it does not fit `cap(REG)` the program is refused
//!    rather than spilled into unverified local memory.
//!
//! The byte arithmetic is `u64` with checked rounding: `aligned_size` rounds up
//! to the space's granule, and the peak-live-set sweep applies removals before
//! additions at equal times so half-open intervals `[first, last)` are counted
//! exactly once.

use serde::{Deserialize, Serialize};

/// Schema / hierarchy violation (the plan's table starts at `E6002`; this is
/// the gate's own integrity code for a profile that cannot be trusted at all).
pub const E_SCHEMA: &str = "E6001";
/// Linear transfer without a declared hardware edge.
pub const E_TRANSFER: &str = "E6002";
/// Address-space visibility / pointer-domain violation.
pub const E_VISIBILITY: &str = "E6003";
/// Single-allocation capacity admission.
pub const E_CAPACITY: &str = "E6009";
/// Peak live working-set capacity admission.
pub const E_PEAK: &str = "E6010";
/// Per-hop seam discipline: sync tag and abstract footprint at a hop.
pub const E_SEAM: &str = "E6029";
/// Register placement: constant indices, in-range, native `dtypes`.
pub const E_REGISTER: &str = "E6033";

/// A structured hardware-bound refusal: the diagnostic code plus what was
/// refused, so a compiler pass can report it without guessing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwError {
    pub code: &'static str,
    pub what: String,
}

impl HwError {
    pub fn new(code: &'static str, what: impl Into<String>) -> HwError {
        HwError {
            code,
            what: what.into(),
        }
    }
}

impl std::fmt::Display for HwError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.what)
    }
}

impl std::error::Error for HwError {}

/// The shared memory-space vocabulary. A profile declares only the spaces its
/// hardware physically possesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemSpace {
    CpuDram,
    Hbm,
    L2,
    Smem,
    Reg,
    NpuSram,
}

impl MemSpace {
    pub fn as_str(self) -> &'static str {
        match self {
            MemSpace::CpuDram => "cpu_dram",
            MemSpace::Hbm => "hbm",
            MemSpace::L2 => "l2",
            MemSpace::Smem => "smem",
            MemSpace::Reg => "reg",
            MemSpace::NpuSram => "npu_sram",
        }
    }

    /// The bit this space occupies in a declared-edge mask. `E6002` is a bit
    /// test (`mask & (1 << index) != 0`), so the index is part of the
    /// obligation's vocabulary and must stay stable: it is the value the
    /// certificate is derived over.
    pub fn index(self) -> u32 {
        match self {
            MemSpace::CpuDram => 0,
            MemSpace::Hbm => 1,
            MemSpace::L2 => 2,
            MemSpace::Smem => 3,
            MemSpace::Reg => 4,
            MemSpace::NpuSram => 5,
        }
    }
}

/// Execution scopes, ordered from the narrowest to the widest device domain.
/// `Host` is deliberately outside the device lattice: it is a different
/// pointer domain, not a wider one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    Thread,
    Subgroup,
    Sm,
    Device,
    Host,
}

impl Scope {
    /// The bit this scope occupies in a space's `visible_from` mask. `E6003` is
    /// a bit test, so the index is part of the obligation's vocabulary.
    pub fn index(self) -> u32 {
        match self {
            Scope::Thread => 0,
            Scope::Subgroup => 1,
            Scope::Sm => 2,
            Scope::Device => 3,
            Scope::Host => 4,
        }
    }
}

/// Natively supported element types (`Topology.dtypes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    F16,
    Bf16,
    F32,
    F64,
    I8,
    I4,
    Fp4,
}

impl DType {
    pub fn as_str(self) -> &'static str {
        match self {
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::I8 => "i8",
            DType::I4 => "i4",
            DType::Fp4 => "fp4",
        }
    }

    /// Bits per element. `i4`/`fp4` are packed, so the array footprint is
    /// computed in bits and rounded up once, not per element.
    pub fn bits(self) -> u32 {
        match self {
            DType::F16 | DType::Bf16 => 16,
            DType::F32 => 32,
            DType::F64 => 64,
            DType::I8 => 8,
            DType::I4 | DType::Fp4 => 4,
        }
    }
}

/// Where a hardware number came from. Required on every space, edge and host
/// ceiling: an untagged number is a fabricated one (N9).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Provenance {
    /// A vendor/`../Vx/fleet`-style specification figure.
    Spec { source: String },
    /// A locally measured figure.
    Measured { source: String },
    /// Not yet confirmed against the hardware; usable, but visibly untrusted.
    Unverified,
}

/// One declared memory space of a machine profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemSpaceDecl {
    pub space: MemSpace,
    /// Bytes.
    pub capacity: u64,
    pub alignment: u64,
    pub granule: u64,
    pub replicas: u64,
    /// The space's own sharing domain.
    pub scope: Scope,
    /// Every scope that may address the space directly. Anything else must go
    /// through an explicit `transfer` (E6003).
    pub visible_from: Vec<Scope>,
    /// The containing space, if this one physically nests inside another.
    /// `None` means the space is a root of the profile's hierarchy.
    pub within: Option<MemSpace>,
    pub provenance: Provenance,
}

impl MemSpaceDecl {
    /// `E6003` as a word: bit `scope.index()` is set for every scope that may
    /// address this space directly. The structural check reads the vector; this
    /// is the same fact in the form the bit-blasted certificate consumes.
    pub fn visibility_mask(&self) -> u64 {
        self.visible_from
            .iter()
            .fold(0u64, |mask, scope| mask | (1u64 << scope.index()))
    }
}

/// The hardware thread hierarchy (`blocks(max_lanes)`, `subgroups(lanes)`,
/// `lanes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LevelKind {
    Blocks,
    Subgroups,
    Lanes,
}

/// One level of the thread hierarchy with its hard limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Level {
    pub kind: LevelKind,
    pub max: u64,
}

/// The declared thread hierarchy and native data types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    pub levels: Vec<Level>,
    pub dtypes: Vec<DType>,
}

/// A declared directional interconnect edge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransferEdge {
    pub from: MemSpace,
    pub to: MemSpace,
    /// Roofline figure, integer picoseconds per byte (plan §3.4.1: integer
    /// `DerivedCost`, never a float).
    pub ps_per_byte: Option<u64>,
    /// A zero-cost/unified boundary still has to be declared, so it can never
    /// become an implicit copy.
    pub uma: bool,
    pub provenance: Provenance,
}

/// A declarative machine (device) profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineProfile {
    pub name: String,
    pub topology: Topology,
    pub spaces: Vec<MemSpaceDecl>,
    pub transfers: Vec<TransferEdge>,
}

/// A declarative host profile: the ceilings under which the compiler itself and
/// a SafestOS cell run (N10 — never exempt the compiler from its own bounds).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostProfile {
    pub name: String,
    /// Peak compiler-pass working set.
    pub compiler_arena: u64,
    /// Statically guaranteed call-stack depth, in bytes.
    pub stack_max: u64,
    /// Solver/proof-checker work budget.
    pub step_max: u64,
    pub provenance: Provenance,
}

/// One live allocation, over the half-open interval `[first, last)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allocation {
    pub name: String,
    pub space: MemSpace,
    pub bytes: u64,
    pub first: u64,
    pub last: u64,
}

/// A per-space peak of the live working set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpacePeak {
    pub space: MemSpace,
    pub peak: u64,
    pub capacity: u64,
}

/// The bit-packed abstract footprint of a value crossing a seam. `Bot` means no
/// value is delivered on this path, `Const` means the arriving bits are fully
/// known, `Top` means the consumer must not rely on them (a racy or unawaited
/// arrival). The variants are declared in information order (`Bot` strongest,
/// `Top` weakest), so a chain's footprint is the maximum over its hops and a
/// demand `required` is met when `footprint <= required`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Footprint {
    Bot,
    Const,
    Top,
}

impl Footprint {
    /// Whether this footprint is at least as strong as `required`.
    pub fn satisfies(self, required: Footprint) -> bool {
        self <= required
    }
}

/// The synchronization a hop carries. A relaxed hop may not cross a scope
/// boundary, and an arrival in host memory needs the DMA wait — a
/// release/acquire fence does not flush a copy engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncTag {
    Relaxed,
    ReleaseAcquire,
    DmaWait,
}

impl SyncTag {
    pub fn as_str(self) -> &'static str {
        match self {
            SyncTag::Relaxed => "relaxed",
            SyncTag::ReleaseAcquire => "release-acquire",
            SyncTag::DmaWait => "dma-wait",
        }
    }
}

/// One hop of a seam: a declared edge plus the sync tag the program emits and
/// the footprint the producer claims on arrival.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeamHop {
    pub from: MemSpace,
    pub to: MemSpace,
    pub sync: SyncTag,
    pub arrives: Footprint,
}

/// A register-resident array: a native dtype, a static length, and the indices
/// the program actually uses on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegArray {
    pub name: String,
    pub dtype: DType,
    pub len: u64,
    /// `None` is a dynamic index, which `REG` placement does not admit.
    pub indices: Vec<Option<u64>>,
}

impl MachineProfile {
    /// Parse and structurally validate a profile (JSON).
    pub fn from_json(text: &str) -> Result<MachineProfile, HwError> {
        let profile: MachineProfile = serde_json::from_str(text)
            .map_err(|e| HwError::new(E_SCHEMA, format!("unparseable machine profile: {e}")))?;
        profile.validate()?;
        Ok(profile)
    }

    /// The declaration of `space`, if the hardware has it.
    pub fn space(&self, space: MemSpace) -> Option<&MemSpaceDecl> {
        self.spaces.iter().find(|s| s.space == space)
    }

    /// Structural laws: unique spaces, positive numbers, an acyclic `within:`
    /// hierarchy with `cap(child) <= cap(parent)`, declared transfer
    /// endpoints, and a non-empty topology.
    pub fn validate(&self) -> Result<(), HwError> {
        if self.name.trim().is_empty() {
            return Err(HwError::new(E_SCHEMA, "machine profile has no name"));
        }
        if self.spaces.is_empty() {
            return Err(HwError::new(E_SCHEMA, "machine profile declares no spaces"));
        }
        for (i, s) in self.spaces.iter().enumerate() {
            if self.spaces[..i].iter().any(|t| t.space == s.space) {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!("space `{}` is declared twice", s.space.as_str()),
                ));
            }
            if s.capacity == 0 || s.alignment == 0 || s.granule == 0 {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!(
                        "space `{}` has a non-positive capacity/alignment/granule",
                        s.space.as_str()
                    ),
                ));
            }
            if s.granule % s.alignment != 0 {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!(
                        "space `{}` granule {} is not a multiple of alignment {}",
                        s.space.as_str(),
                        s.granule,
                        s.alignment
                    ),
                ));
            }
            if s.replicas == 0 {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!("space `{}` declares zero replicas", s.space.as_str()),
                ));
            }
            if s.visible_from.is_empty() {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!(
                        "space `{}` declares no visible_from scope, so nothing may address it",
                        s.space.as_str()
                    ),
                ));
            }
            if !s.visible_from.contains(&s.scope) {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!(
                        "space `{}` is not visible from its own scope {:?}",
                        s.space.as_str(),
                        s.scope
                    ),
                ));
            }
        }
        // `within:` must name declared spaces and terminate at a root without
        // revisiting a space. The acyclicity pass runs first so a malformed
        // hierarchy is always reported as a cycle/undeclared-space error rather
        // than incidentally as a capacity error on the way round the loop.
        for s in &self.spaces {
            let mut seen = vec![s.space];
            let mut cursor = s.within;
            while let Some(parent) = cursor {
                if seen.contains(&parent) {
                    return Err(HwError::new(
                        E_SCHEMA,
                        format!(
                            "space `{}` has a cyclic `within:` hierarchy",
                            s.space.as_str()
                        ),
                    ));
                }
                let decl = self.space(parent).ok_or_else(|| {
                    HwError::new(
                        E_SCHEMA,
                        format!(
                            "space `{}` is `within:` undeclared space `{}`",
                            s.space.as_str(),
                            parent.as_str()
                        ),
                    )
                })?;
                seen.push(parent);
                cursor = decl.within;
            }
        }
        // Every child must fit inside its immediate container.
        for s in &self.spaces {
            if let Some(parent) = s.within {
                let decl = self.space(parent).expect("declared by the pass above");
                if s.capacity > decl.capacity {
                    return Err(HwError::new(
                        E_SCHEMA,
                        format!(
                            "space `{}` capacity {} exceeds its container `{}` capacity {}",
                            s.space.as_str(),
                            s.capacity,
                            parent.as_str(),
                            decl.capacity
                        ),
                    ));
                }
            }
        }
        for edge in &self.transfers {
            if edge.from == edge.to {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!(
                        "transfer edge `{}` -> `{}` is a self-edge",
                        edge.from.as_str(),
                        edge.to.as_str()
                    ),
                ));
            }
            for end in [edge.from, edge.to] {
                if self.space(end).is_none() {
                    return Err(HwError::new(
                        E_SCHEMA,
                        format!("transfer edge names undeclared space `{}`", end.as_str()),
                    ));
                }
            }
        }
        if self.topology.levels.is_empty() {
            return Err(HwError::new(E_SCHEMA, "topology declares no levels"));
        }
        for (i, l) in self.topology.levels.iter().enumerate() {
            if l.max == 0 {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!("topology level {:?} has no lanes", l.kind),
                ));
            }
            if self.topology.levels[..i].iter().any(|m| m.kind == l.kind) {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!("topology level {:?} is declared twice", l.kind),
                ));
            }
        }
        if self.topology.dtypes.is_empty() {
            return Err(HwError::new(E_SCHEMA, "topology declares no dtypes"));
        }
        Ok(())
    }

    /// `aligned_size(bytes)`: the granule-rounded footprint of one allocation.
    /// Never invents slack beyond the declared granule, and refuses an
    /// undeclared space (N9).
    pub fn aligned_size(&self, space: MemSpace, bytes: u64) -> Result<u64, HwError> {
        let decl = self.space(space).ok_or_else(|| {
            HwError::new(
                E_CAPACITY,
                format!(
                    "space `{}` is not declared on machine profile `{}`; a space is never fabricated (N9)",
                    space.as_str(),
                    self.name
                ),
            )
        })?;
        align_up(bytes, decl.granule).ok_or_else(|| {
            HwError::new(
                E_CAPACITY,
                format!("aligned size of {bytes} bytes overflows"),
            )
        })
    }

    /// `E6009` — single-allocation capacity admission.
    pub fn check_capacity(&self, space: MemSpace, bytes: u64) -> Result<u64, HwError> {
        let decl = self.space(space).ok_or_else(|| {
            HwError::new(
                E_CAPACITY,
                format!(
                    "space `{}` is not declared on machine profile `{}`; a space is never fabricated (N9)",
                    space.as_str(),
                    self.name
                ),
            )
        })?;
        let aligned = self.aligned_size(space, bytes)?;
        if aligned > decl.capacity {
            return Err(HwError::new(
                E_CAPACITY,
                format!(
                    "allocation of {bytes} bytes (aligned {aligned}) exceeds `{}` capacity {}",
                    space.as_str(),
                    decl.capacity
                ),
            ));
        }
        Ok(aligned)
    }

    /// `E6002` — a transfer needs a declared, directional edge. A `uma: true`
    /// edge is still an edge.
    pub fn check_transfer(&self, from: MemSpace, to: MemSpace) -> Result<&TransferEdge, HwError> {
        self.transfers
            .iter()
            .find(|e| e.from == from && e.to == to)
            .ok_or_else(|| {
                HwError::new(
                    E_TRANSFER,
                    format!(
                        "no declared transfer edge `{}` -> `{}` on machine profile `{}`{}",
                        from.as_str(),
                        to.as_str(),
                        self.name,
                        if self.reachable(from, to) {
                            " (a multi-hop route exists; each hop must be an explicit transfer)"
                        } else {
                            ""
                        }
                    ),
                )
            })
    }

    /// `E6002` as a word: bit `space.index()` is set for every declared
    /// `from -> to` edge. A multi-hop route is not a bit — each hop must be its
    /// own edge, so the mask only carries direct edges.
    pub fn edge_mask(&self, from: MemSpace) -> u64 {
        self.transfers
            .iter()
            .filter(|e| e.from == from)
            .fold(0u64, |mask, edge| mask | (1u64 << edge.to.index()))
    }

    /// Whether a path of declared edges runs from `from` to `to`. Only used to
    /// make the `E6002` diagnostic say whether the missing hop is the only
    /// obstacle.
    pub fn reachable(&self, from: MemSpace, to: MemSpace) -> bool {
        let mut frontier = vec![from];
        let mut seen = vec![from];
        while let Some(node) = frontier.pop() {
            for edge in self.transfers.iter().filter(|e| e.from == node) {
                if edge.to == to {
                    return true;
                }
                if !seen.contains(&edge.to) {
                    seen.push(edge.to);
                    frontier.push(edge.to);
                }
            }
        }
        false
    }

    /// `E6003` — address-space visibility: only a declared `visible_from`
    /// scope may dereference the space.
    pub fn check_access(&self, space: MemSpace, scope: Scope) -> Result<(), HwError> {
        let decl = self.space(space).ok_or_else(|| {
            HwError::new(
                E_VISIBILITY,
                format!(
                    "space `{}` is not declared on machine profile `{}`",
                    space.as_str(),
                    self.name
                ),
            )
        })?;
        if !decl.visible_from.contains(&scope) {
            return Err(HwError::new(
                E_VISIBILITY,
                format!(
                    "`{}` is not visible from scope {:?} on machine profile `{}`; it must be moved by an explicit transfer",
                    space.as_str(),
                    scope,
                    self.name
                ),
            ));
        }
        Ok(())
    }

    /// `E6003` — pointer domains are segregated: a pointer typed for one space
    /// cannot be projected into another.
    pub fn check_pointer(&self, declared: MemSpace, actual: MemSpace) -> Result<(), HwError> {
        if declared != actual {
            return Err(HwError::new(
                E_VISIBILITY,
                format!(
                    "pointer declared in `{}` projected into `{}` (pointer domains are segregated)",
                    declared.as_str(),
                    actual.as_str()
                ),
            ));
        }
        Ok(())
    }

    /// `E6010` — peak live working set. Every allocation is first admitted
    /// individually (`E6009`), then the half-open intervals are swept per space
    /// (removals before additions at equal times) and the peak compared to the
    /// space's capacity.
    pub fn check_peak_live_set(
        &self,
        allocations: &[Allocation],
    ) -> Result<Vec<SpacePeak>, HwError> {
        for a in allocations {
            if a.first > a.last {
                return Err(HwError::new(
                    E_PEAK,
                    format!(
                        "allocation `{}` has an inverted live interval [{}, {})",
                        a.name, a.first, a.last
                    ),
                ));
            }
            self.check_capacity(a.space, a.bytes)?;
        }

        let mut peaks: Vec<SpacePeak> = Vec::new();
        let mut spaces: Vec<MemSpace> = Vec::new();
        for a in allocations {
            if !spaces.contains(&a.space) {
                spaces.push(a.space);
            }
        }

        for space in spaces {
            let decl = self
                .space(space)
                .ok_or_else(|| HwError::new(E_PEAK, "space vanished mid-check"))?;
            let mut events: Vec<(u64, i128)> = Vec::new();
            for a in allocations.iter().filter(|a| a.space == space) {
                let size = i128::from(self.aligned_size(space, a.bytes)?);
                events.push((a.first, size));
                events.push((a.last, -size));
            }
            // Ends first at equal times: `[first, last)` is empty at `last`.
            events.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.cmp(&y.1)));

            let mut live: i128 = 0;
            let mut peak: i128 = 0;
            for (_, delta) in events {
                live += delta;
                peak = peak.max(live);
            }
            let peak = u64::try_from(peak).unwrap_or(u64::MAX);
            if peak > decl.capacity {
                return Err(HwError::new(
                    E_PEAK,
                    format!(
                        "peak live working set {peak} bytes exceeds `{}` capacity {}",
                        space.as_str(),
                        decl.capacity
                    ),
                ));
            }
            peaks.push(SpacePeak {
                space,
                peak,
                capacity: decl.capacity,
            });
        }
        Ok(peaks)
    }

    /// `E6029` — per-hop seam discipline. Every hop must be a declared edge,
    /// its sync tag must be admissible for the two endpoints' scopes, and the
    /// seam's footprint (the minimum over its hops) must satisfy `required`.
    /// Returns the seam's footprint so a caller can chain further.
    pub fn check_seam(&self, hops: &[SeamHop], required: Footprint) -> Result<Footprint, HwError> {
        if hops.is_empty() {
            return Err(HwError::new(
                E_SEAM,
                "a seam with no hops moves nothing, so it certifies nothing",
            ));
        }
        // The seam is as strong as its weakest hop, and `Top` is the weakest
        // (least known), so the chain accumulates with `max`.
        let mut footprint = Footprint::Bot;
        for (i, hop) in hops.iter().enumerate() {
            let from = self.space(hop.from).ok_or_else(|| {
                HwError::new(
                    E_SEAM,
                    format!(
                        "seam hop {i} starts in `{}`, which machine profile `{}` does not declare",
                        hop.from.as_str(),
                        self.name
                    ),
                )
            })?;
            let to = self.space(hop.to).ok_or_else(|| {
                HwError::new(
                    E_SEAM,
                    format!(
                        "seam hop {i} ends in `{}`, which machine profile `{}` does not declare",
                        hop.to.as_str(),
                        self.name
                    ),
                )
            })?;
            if self
                .transfers
                .iter()
                .all(|e| !(e.from == hop.from && e.to == hop.to))
            {
                return Err(HwError::new(
                    E_SEAM,
                    format!(
                        "seam hop {i} (`{}` -> `{}`) has no declared transfer edge; every hop must be an explicit transfer",
                        hop.from.as_str(),
                        hop.to.as_str()
                    ),
                ));
            }
            if to.scope == Scope::Host && from.scope != Scope::Host && hop.sync != SyncTag::DmaWait
            {
                return Err(HwError::new(
                    E_SEAM,
                    format!(
                        "seam hop {i} (`{}` -> `{}`) arrives in host memory with `{}`; the copy engine must be awaited (dma-wait), not merely fenced",
                        hop.from.as_str(),
                        hop.to.as_str(),
                        hop.sync.as_str()
                    ),
                ));
            }
            if from.scope != to.scope && hop.sync == SyncTag::Relaxed {
                return Err(HwError::new(
                    E_SEAM,
                    format!(
                        "seam hop {i} (`{}` -> `{}`) is relaxed across the {:?} -> {:?} scope boundary",
                        hop.from.as_str(),
                        hop.to.as_str(),
                        from.scope,
                        to.scope
                    ),
                ));
            }
            footprint = footprint.max(hop.arrives);
        }
        if !footprint.satisfies(required) {
            return Err(HwError::new(
                E_SEAM,
                format!(
                    "the seam's weakest hop arrives with a {footprint:?} footprint but the consumer requires {required:?}"
                ),
            ));
        }
        Ok(footprint)
    }

    /// `E6033` — `REG` placement. Only dtypes the topology declares, only
    /// compile-time-constant in-range indices, and the whole array must fit
    /// `cap(REG)` (E6009): a register array that does not fit is refused, never
    /// spilled into unverified local memory. Returns the aligned footprint.
    pub fn check_reg_array(&self, array: &RegArray) -> Result<u64, HwError> {
        if !self.topology.dtypes.contains(&array.dtype) {
            return Err(HwError::new(
                E_REGISTER,
                format!(
                    "`{}` uses `{}`, which machine profile `{}` does not declare natively (native dtypes: {})",
                    array.name,
                    array.dtype.as_str(),
                    self.name,
                    self.topology
                        .dtypes
                        .iter()
                        .map(|d| d.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }
        if array.len == 0 {
            return Err(HwError::new(
                E_REGISTER,
                format!("`{}` is a register array with no elements", array.name),
            ));
        }
        for (pos, index) in array.indices.iter().enumerate() {
            match *index {
                None => {
                    return Err(HwError::new(
                        E_REGISTER,
                        format!(
                            "access #{pos} of `{}` is a dynamic index; a `REG`-placed array requires a compile-time-constant index (register spilling into unverified local memory is not an option)",
                            array.name
                        ),
                    ));
                }
                Some(i) if i >= array.len => {
                    return Err(HwError::new(
                        E_REGISTER,
                        format!(
                            "access #{pos} of `{}` indexes {i}, outside its declared length {}",
                            array.name, array.len
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        let bits = array
            .len
            .checked_mul(u64::from(array.dtype.bits()))
            .ok_or_else(|| {
                HwError::new(
                    E_REGISTER,
                    format!("`{}` footprint in bits overflows", array.name),
                )
            })?;
        let bytes = bits / 8 + u64::from(bits % 8 != 0);
        self.check_capacity(MemSpace::Reg, bytes)
    }
}

impl HostProfile {
    /// Parse and structurally validate a host profile (JSON).
    pub fn from_json(text: &str) -> Result<HostProfile, HwError> {
        let profile: HostProfile = serde_json::from_str(text)
            .map_err(|e| HwError::new(E_SCHEMA, format!("unparseable host profile: {e}")))?;
        profile.validate()?;
        Ok(profile)
    }

    /// Positive ceilings and a provenance tag.
    pub fn validate(&self) -> Result<(), HwError> {
        if self.name.trim().is_empty() {
            return Err(HwError::new(E_SCHEMA, "host profile has no name"));
        }
        for (label, value) in [
            ("compiler_arena", self.compiler_arena),
            ("stack_max", self.stack_max),
            ("step_max", self.step_max),
        ] {
            if value == 0 {
                return Err(HwError::new(
                    E_SCHEMA,
                    format!("host profile `{label}` must be positive"),
                ));
            }
        }
        Ok(())
    }

    /// `E6009` — the compiler's own working set (`CompilerArena`) is a capacity
    /// admission like any other (N10: no unbounded compiler passes).
    pub fn check_arena(&self, bytes: u64) -> Result<u64, HwError> {
        if bytes > self.compiler_arena {
            return Err(HwError::new(
                E_CAPACITY,
                format!(
                    "compiler working set {bytes} bytes exceeds `CompilerArena` {} on host profile `{}`",
                    self.compiler_arena, self.name
                ),
            ));
        }
        Ok(bytes)
    }
}

fn align_up(bytes: u64, granule: u64) -> Option<u64> {
    if granule == 0 {
        return None;
    }
    if bytes == 0 {
        return Some(0);
    }
    let rem = bytes % granule;
    if rem == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(granule - rem)
    }
}

/// The shipped profiles (`fleet_profiles/`), embedded so a check cannot pass by
/// reading a file that is not there.
pub const H100_PROFILE_JSON: &str = include_str!("../fleet_profiles/x86_64_h100_sxm.json");
pub const NPU_PROFILE_JSON: &str = include_str!("../fleet_profiles/x86_64_npu_stick.json");
pub const HOST_PROFILE_JSON: &str = include_str!("../fleet_profiles/x86_64_host.json");

#[cfg(test)]
mod tests {
    use super::*;

    fn h100() -> MachineProfile {
        MachineProfile::from_json(H100_PROFILE_JSON).unwrap()
    }

    fn npu() -> MachineProfile {
        MachineProfile::from_json(NPU_PROFILE_JSON).unwrap()
    }

    fn host() -> HostProfile {
        HostProfile::from_json(HOST_PROFILE_JSON).unwrap()
    }

    #[test]
    fn shipped_profiles_parse_and_validate() {
        assert!(h100().validate().is_ok());
        assert!(npu().validate().is_ok());
        assert!(host().validate().is_ok());
    }

    #[test]
    fn capacity_admission_accepts_inside_and_refuses_outside() {
        let m = h100();
        let cap = m.space(MemSpace::Hbm).unwrap().capacity;
        assert_eq!(m.check_capacity(MemSpace::Hbm, cap).unwrap(), cap);
        let err = m.check_capacity(MemSpace::Hbm, cap + 1).unwrap_err();
        assert_eq!(err.code, E_CAPACITY, "{err}");
    }

    #[test]
    fn aligned_size_rounds_up_to_the_granule() {
        let m = h100();
        let granule = m.space(MemSpace::Smem).unwrap().granule;
        assert_eq!(m.aligned_size(MemSpace::Smem, 1).unwrap(), granule);
        assert_eq!(
            m.aligned_size(MemSpace::Smem, granule + 1).unwrap(),
            2 * granule
        );
        assert_eq!(m.aligned_size(MemSpace::Smem, 0).unwrap(), 0);
    }

    #[test]
    fn undeclared_space_is_never_fabricated() {
        // The NPU stick has no shared memory; placing scratch there is E6009
        // rather than an invented capacity (N9).
        let err = npu().check_capacity(MemSpace::Smem, 1024).unwrap_err();
        assert_eq!(err.code, E_CAPACITY, "{err}");
        assert!(err.what.contains("never fabricated"), "{err}");
    }

    #[test]
    fn transfer_needs_a_declared_edge() {
        let m = h100();
        assert!(m.check_transfer(MemSpace::CpuDram, MemSpace::Hbm).is_ok());
        let err = m.check_transfer(MemSpace::Smem, MemSpace::Hbm).unwrap_err();
        assert_eq!(err.code, E_TRANSFER, "{err}");
        assert!(err.what.contains("multi-hop"), "{err}");
    }

    #[test]
    fn host_may_not_dereference_device_memory() {
        let m = h100();
        assert!(m.check_access(MemSpace::CpuDram, Scope::Host).is_ok());
        let err = m.check_access(MemSpace::Hbm, Scope::Host).unwrap_err();
        assert_eq!(err.code, E_VISIBILITY, "{err}");
        assert!(m.check_access(MemSpace::Hbm, Scope::Device).is_ok());
    }

    #[test]
    fn pointer_domains_are_segregated() {
        let m = h100();
        assert!(m.check_pointer(MemSpace::Smem, MemSpace::Smem).is_ok());
        let err = m.check_pointer(MemSpace::Smem, MemSpace::Hbm).unwrap_err();
        assert_eq!(err.code, E_VISIBILITY, "{err}");
    }

    #[test]
    fn peak_live_set_counts_overlap_not_total() {
        let m = npu();
        let cap = m.space(MemSpace::NpuSram).unwrap().capacity;
        let half = cap / 2;
        // Sequential reuse of the same SRAM fits: the intervals do not overlap.
        let sequential = vec![
            Allocation {
                name: "rollout a".into(),
                space: MemSpace::NpuSram,
                bytes: half,
                first: 0,
                last: 10,
            },
            Allocation {
                name: "rollout b".into(),
                space: MemSpace::NpuSram,
                bytes: half,
                first: 10,
                last: 20,
            },
        ];
        let peaks = m.check_peak_live_set(&sequential).unwrap();
        assert_eq!(peaks.len(), 1);
        assert!(peaks[0].peak <= cap, "{peaks:?}");

        // Concurrent batches do not: each fits alone, the pair does not.
        let batch = half + 256;
        let overlapping = vec![
            Allocation {
                name: "batch a".into(),
                space: MemSpace::NpuSram,
                bytes: batch,
                first: 0,
                last: 20,
            },
            Allocation {
                name: "batch b".into(),
                space: MemSpace::NpuSram,
                bytes: batch,
                first: 10,
                last: 20,
            },
        ];
        assert!(m.check_capacity(MemSpace::NpuSram, batch).is_ok());
        let err = m.check_peak_live_set(&overlapping).unwrap_err();
        assert_eq!(err.code, E_PEAK, "{err}");
    }

    #[test]
    fn peak_sweep_does_not_double_count_a_boundary() {
        let m = npu();
        let cap = m.space(MemSpace::NpuSram).unwrap().capacity;
        // Two back-to-back allocations ending/starting at the same tick: the
        // half-open intervals mean only one is live at that time.
        let allocs = vec![
            Allocation {
                name: "leaving".into(),
                space: MemSpace::NpuSram,
                bytes: cap,
                first: 0,
                last: 5,
            },
            Allocation {
                name: "entering".into(),
                space: MemSpace::NpuSram,
                bytes: cap,
                first: 5,
                last: 9,
            },
        ];
        let peaks = m.check_peak_live_set(&allocs).unwrap();
        assert_eq!(peaks[0].peak, cap);
    }

    #[test]
    fn compiler_arena_is_a_capacity_ceiling() {
        let h = host();
        let arena = h.compiler_arena;
        assert_eq!(h.check_arena(arena).unwrap(), arena);
        let err = h.check_arena(arena + 1).unwrap_err();
        assert_eq!(err.code, E_CAPACITY, "{err}");
        assert!(err.what.contains("CompilerArena"), "{err}");
    }

    #[test]
    fn provenance_is_required() {
        // Stripping the tag must not silently produce an untagged limit (N9):
        // `deny_unknown_fields` turns the untagged number into a parse error,
        // so there is no way to read a profile whose limits have no source.
        let broken = H100_PROFILE_JSON.replace("\"provenance\"", "\"unused_provenance\"");
        assert_ne!(broken, H100_PROFILE_JSON);
        let err = MachineProfile::from_json(&broken).unwrap_err();
        assert_eq!(err.code, E_SCHEMA, "{err}");
    }

    #[test]
    fn cyclic_within_hierarchy_is_refused() {
        let mut m = h100();
        let l2 = m
            .spaces
            .iter_mut()
            .find(|s| s.space == MemSpace::L2)
            .unwrap();
        l2.within = Some(MemSpace::Smem);
        let smem = m
            .spaces
            .iter_mut()
            .find(|s| s.space == MemSpace::Smem)
            .unwrap();
        smem.within = Some(MemSpace::L2);
        let err = m.validate().unwrap_err();
        assert_eq!(err.code, E_SCHEMA, "{err}");
        assert!(err.what.contains("cyclic"), "{err}");
    }

    #[test]
    fn child_capacity_may_not_exceed_its_container() {
        let mut m = h100();
        let parent_cap = m.space(MemSpace::Reg).unwrap().capacity;
        let smem = m
            .spaces
            .iter_mut()
            .find(|s| s.space == MemSpace::Smem)
            .unwrap();
        smem.within = Some(MemSpace::Reg);
        smem.capacity = parent_cap + 1;
        let err = m.validate().unwrap_err();
        assert_eq!(err.code, E_SCHEMA, "{err}");
        assert!(err.what.contains("exceeds its container"), "{err}");
    }

    fn hop(from: MemSpace, to: MemSpace, sync: SyncTag, arrives: Footprint) -> SeamHop {
        SeamHop {
            from,
            to,
            sync,
            arrives,
        }
    }

    #[test]
    fn relaxed_hop_is_admitted_inside_one_scope() {
        // HBM3 fill into L2 is a device-scope hop, so the relaxed tag is
        // honest there and the footprint survives.
        let m = h100();
        let seam = [hop(
            MemSpace::Hbm,
            MemSpace::L2,
            SyncTag::Relaxed,
            Footprint::Const,
        )];
        assert_eq!(
            m.check_seam(&seam, Footprint::Const).unwrap(),
            Footprint::Const
        );
    }

    #[test]
    fn relaxed_hop_across_a_scope_boundary_is_refused() {
        // L2 is device scope, SMEM is SM scope: a relaxed load is a race.
        let m = h100();
        let seam = [hop(
            MemSpace::L2,
            MemSpace::Smem,
            SyncTag::Relaxed,
            Footprint::Const,
        )];
        let err = m.check_seam(&seam, Footprint::Const).unwrap_err();
        assert_eq!(err.code, E_SEAM, "{err}");
        assert!(err.what.contains("relaxed across"), "{err}");

        // A release-acquire hop is the same move done correctly.
        let fenced = [hop(
            MemSpace::L2,
            MemSpace::Smem,
            SyncTag::ReleaseAcquire,
            Footprint::Const,
        )];
        assert_eq!(
            m.check_seam(&fenced, Footprint::Const).unwrap(),
            Footprint::Const
        );
    }

    #[test]
    fn arrival_in_host_memory_needs_the_dma_wait() {
        let m = h100();
        let fenced = [hop(
            MemSpace::Hbm,
            MemSpace::CpuDram,
            SyncTag::ReleaseAcquire,
            Footprint::Const,
        )];
        let err = m.check_seam(&fenced, Footprint::Const).unwrap_err();
        assert_eq!(err.code, E_SEAM, "{err}");
        assert!(err.what.contains("dma-wait"), "{err}");

        // The same hop with the copy engine awaited is admitted.
        let awaited = [hop(
            MemSpace::NpuSram,
            MemSpace::CpuDram,
            SyncTag::DmaWait,
            Footprint::Const,
        )];
        let npu = npu();
        assert_eq!(
            npu.check_seam(&awaited, Footprint::Const).unwrap(),
            Footprint::Const
        );
        // ... and so is the H100 host staging path.
        let h100_awaited = [hop(
            MemSpace::Hbm,
            MemSpace::CpuDram,
            SyncTag::DmaWait,
            Footprint::Const,
        )];
        assert_eq!(
            m.check_seam(&h100_awaited, Footprint::Const).unwrap(),
            Footprint::Const
        );
    }

    #[test]
    fn a_seam_hop_must_be_a_declared_edge() {
        let m = h100();
        // SMEM -> HBM is not an edge; the bytes have to go through L2.
        let seam = [hop(
            MemSpace::Smem,
            MemSpace::Hbm,
            SyncTag::ReleaseAcquire,
            Footprint::Const,
        )];
        let err = m.check_seam(&seam, Footprint::Const).unwrap_err();
        assert_eq!(err.code, E_SEAM, "{err}");
        assert!(err.what.contains("explicit transfer"), "{err}");
    }

    #[test]
    fn an_empty_seam_certifies_nothing() {
        let err = h100().check_seam(&[], Footprint::Bot).unwrap_err();
        assert_eq!(err.code, E_SEAM, "{err}");
    }

    #[test]
    fn a_seam_is_as_strong_as_its_weakest_hop() {
        // HBM -> L2 is fine; the L2 -> SMEM hop arrives unknown, so the tile a
        // kernel indexes from SMEM is not `Const` and a const demand fails.
        let m = h100();
        let seam = [
            hop(
                MemSpace::Hbm,
                MemSpace::L2,
                SyncTag::Relaxed,
                Footprint::Const,
            ),
            hop(
                MemSpace::L2,
                MemSpace::Smem,
                SyncTag::ReleaseAcquire,
                Footprint::Top,
            ),
        ];
        let err = m.check_seam(&seam, Footprint::Const).unwrap_err();
        assert_eq!(err.code, E_SEAM, "{err}");
        assert!(err.what.contains("weakest hop"), "{err}");
        assert_eq!(m.check_seam(&seam, Footprint::Top).unwrap(), Footprint::Top);
    }

    #[test]
    fn reg_array_with_constant_indices_fits() {
        let m = h100();
        let array = RegArray {
            name: "gram diagonal tile".into(),
            dtype: DType::F32,
            len: 1024,
            indices: vec![Some(0), Some(512), Some(1023)],
        };
        assert_eq!(m.check_reg_array(&array).unwrap(), 4096);
    }

    #[test]
    fn dynamic_register_index_is_refused() {
        let m = h100();
        let array = RegArray {
            name: "dynamic tile".into(),
            dtype: DType::F32,
            len: 64,
            indices: vec![Some(0), None],
        };
        let err = m.check_reg_array(&array).unwrap_err();
        assert_eq!(err.code, E_REGISTER, "{err}");
        assert!(err.what.contains("dynamic index"), "{err}");
    }

    #[test]
    fn out_of_range_register_index_is_refused() {
        let m = h100();
        let array = RegArray {
            name: "overrun tile".into(),
            dtype: DType::F16,
            len: 8,
            indices: vec![Some(8)],
        };
        let err = m.check_reg_array(&array).unwrap_err();
        assert_eq!(err.code, E_REGISTER, "{err}");
        assert!(err.what.contains("outside its declared length"), "{err}");
    }

    #[test]
    fn undeclared_dtype_is_refused() {
        // H100 declares f16/bf16/f32/f64/i8; an `fp4` tensor op there is not a
        // native precision and is refused rather than emulated.
        let m = h100();
        let array = RegArray {
            name: "fp4 tile".into(),
            dtype: DType::Fp4,
            len: 64,
            indices: vec![Some(0)],
        };
        let err = m.check_reg_array(&array).unwrap_err();
        assert_eq!(err.code, E_REGISTER, "{err}");
        assert!(err.what.contains("does not declare natively"), "{err}");
    }

    #[test]
    fn register_overflow_is_refused_rather_than_spilled() {
        let m = h100();
        let cap = m.space(MemSpace::Reg).unwrap().capacity;
        // 64 KiB registers of 4 bytes = 65536 elements; one more overflows.
        let fits = RegArray {
            name: "whole file".into(),
            dtype: DType::F32,
            len: cap / 4,
            indices: vec![Some(0)],
        };
        assert_eq!(m.check_reg_array(&fits).unwrap(), cap);

        let over = RegArray {
            name: "whole file + 1".into(),
            dtype: DType::F32,
            len: cap / 4 + 1,
            indices: vec![Some(0)],
        };
        let err = m.check_reg_array(&over).unwrap_err();
        assert_eq!(err.code, E_CAPACITY, "{err}");
    }

    #[test]
    fn a_sku_without_registers_refuses_a_register_array() {
        // N9 again: the NPU stick has no register file in its profile, so a
        // REG placement is E6009 rather than an invented capacity.
        let array = RegArray {
            name: "npu accumulator".into(),
            dtype: DType::F16,
            len: 16,
            indices: vec![Some(0)],
        };
        let err = npu().check_reg_array(&array).unwrap_err();
        assert_eq!(err.code, E_CAPACITY, "{err}");
        assert!(err.what.contains("never fabricated"), "{err}");
    }

    #[test]
    fn packed_dtypes_round_up_once() {
        // H100 declares no `i4`, so add it here to exercise the bit path.
        let mut m = h100();
        m.topology.dtypes.push(DType::I4);
        let array = RegArray {
            name: "nibble tile".into(),
            dtype: DType::I4,
            len: 33,
            indices: vec![Some(32)],
        };
        // 33 * 4 = 132 bits = 16.5 bytes -> 17 bytes -> 20 after the 4-byte grant.
        assert_eq!(m.check_reg_array(&array).unwrap(), 20);
    }
}
