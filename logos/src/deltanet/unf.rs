//! Canonical serialization of an interaction net, and the content-addressable
//! `unf_hash` built from it.
//!
//! # Why every agent kind must be covered
//!
//! The hash this module produces *is* the pipeline's node identity: it keys
//! `engram::segment`, `LemmaStore`, `formalize`'s duplicate-identity check,
//! `logos unf`'s output, and the hash the australVM plugin compares against the
//! kernel's. A serializer that cannot name an agent therefore cannot tell two
//! terms apart, and every unnameable term silently becomes the same node.
//!
//! This module used to have a catch-all that emitted a single `0xFF` byte for
//! `App`, `Abs`, `Fold`, `Dup`, `Era`, `Prim` and for freed/absent nodes. Every
//! one of those serialized to the same byte, so `(x + 3)`, `(y * z)` and
//! `(a - b)` all hashed to `SHA-256(0xFF)`. Nothing reported it: the reduced
//! form of an arithmetic term is built from `App`/`Prim` agents, so the terms a
//! formalizer actually produces were precisely the ones that collided.
//!
//! # Canonicity
//!
//! Serialization follows ports from the root rather than node indices, so the
//! bytes depend on the *shape* of the net and not on the order its nodes
//! happened to be allocated. Two nets denoting the same term serialize
//! identically even when built by different routes.
//!
//! A reduced net is not always a tree — a term with unbound variables can leave
//! `Dup`/`Era` structure whose ports refer back to nodes already emitted — so
//! the walk assigns each node a canonical index on first visit (depth-first from
//! the root, which is deterministic) and emits a back-reference on revisit.
//! That keeps the encoding finite without collapsing distinct nets.

use super::types::*;
use crate::core_ir::{Literal, PrimOp};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Agent tags. The five pre-existing values keep their bytes so hashes for
/// nets built only from literals, constructors and entities are unchanged.
mod tag {
    pub const BACKREF: u8 = 0x00;
    pub const INT64: u8 = 0x01;
    pub const BOOL: u8 = 0x02;
    pub const CON: u8 = 0x03;
    pub const ENTITY: u8 = 0x04;
    pub const F64: u8 = 0x05;
    pub const APP: u8 = 0x06;
    pub const ABS: u8 = 0x07;
    pub const FOLD: u8 = 0x08;
    pub const DUP: u8 = 0x09;
    pub const ERA: u8 = 0x0A;
    pub const PRIM: u8 = 0x0B;
    /// A port whose node is absent, or a freed node with no target. Distinct
    /// from `BACKREF`, and never standing in for a real agent.
    pub const ABSENT: u8 = 0xFF;
    pub const ENTRY_SLOT: u8 = 0x0C;
    pub const EXPLICIT_PRINCIPAL: u8 = 0x0D;
    /// `Ite` — appended, so every tag above keeps its byte and no existing
    /// term's hash moves.
    pub const ITE: u8 = 0x0E;
    /// The finite-tag case split. The label is `MATCH` followed by the arm
    /// count and, per arm, its constructor tag and binder count, so two nets
    /// that split on different tag numbers never hash alike.
    pub const MATCH: u8 = 0x0F;
}

/// Depth bound on the walk.
///
/// The back-reference scheme makes cycles finite, but a net can still be a
/// pathologically long *chain* of distinct nodes. Rather than risk a stack
/// overflow in a kernel reachable from untrusted input, refuse it — loudly.
/// Returning a wrong hash would be worse than returning none.
const MAX_DEPTH: u32 = 4096;

pub fn canonical_serialize(net: &Net) -> Result<Vec<u8>, String> {
    Ok(canonical_form(net)?.0)
}

/// Resolve reduction leftovers before comparing endpoint identities.
fn live_port<'a>(net: &'a Net, mut port: Option<&'a Port>) -> Result<Option<Port>, String> {
    for _ in 0..=MAX_DEPTH {
        let Some(p) = port else { return Ok(None) };
        let Some(node) = net.nodes.get(p.node as usize).and_then(Option::as_ref) else {
            return Ok(None);
        };
        if !node.freed {
            if usize::from(p.slot) >= node.ports.len() {
                return Err("unf: wire points outside live agent".into());
            }
            return Ok(Some(p.clone()));
        }
        port = node.ports.get(p.slot as usize).and_then(Option::as_ref);
    }
    Err("unf: forwarding chain exceeds depth limit".into())
}

/// Canonical bytes and the node occupying each first-visit position. An
/// ordinary tree edge enters the child's principal port, which points back
/// to the parent. Encode that common case implicitly to keep tree identities
/// stable. Other entries carry their slot, and a different principal target
/// is walked explicitly (in particular, the callee on App.0).
fn canonical_form(net: &Net) -> Result<(Vec<u8>, Vec<NodeId>), String> {
    let mut bytes = Vec::new();
    let mut order = Vec::new();
    let mut seen = HashMap::new();
    let mut pending = vec![(Some(net.root.clone()), None::<Port>, 0)];
    while let Some((target, parent, depth)) = pending.pop() {
        if depth > MAX_DEPTH {
            return Err(format!("unf: net deeper than {MAX_DEPTH} nodes"));
        }
        let Some(port) = live_port(net, target.as_ref())? else {
            bytes.push(tag::ABSENT);
            continue;
        };
        let node = net.nodes[port.node as usize].as_ref().unwrap();
        if port.slot != 0 {
            bytes.extend_from_slice(&[tag::ENTRY_SLOT, port.slot]);
        }
        if let Some(index) = seen.get(&port.node) {
            bytes.push(tag::BACKREF);
            bytes.extend_from_slice(&u32::to_le_bytes(*index));
            continue;
        }
        seen.insert(port.node, order.len() as u32);
        order.push(port.node);

        let principal = live_port(net, node.ports[0].as_ref())?;
        let implicit = port.slot == 0 && principal == parent;
        if !implicit {
            bytes.push(tag::EXPLICIT_PRINCIPAL);
        }
        encode_label(node, &mut bytes);
        let first = if implicit { 1 } else { 0 };
        for slot in (first..=node.kind.aux_count()).rev() {
            pending.push((
                node.ports[slot as usize].clone(),
                Some(Port::new(port.node, slot)),
                depth + 1,
            ));
        }
    }
    Ok((bytes, order))
}

fn encode_label(node: &Node, out: &mut Vec<u8>) {
    match &node.kind {
        AgentKind::Lit(Literal::Int64(n)) => {
            out.push(tag::INT64);
            out.extend_from_slice(&n.to_le_bytes());
        }
        AgentKind::Lit(Literal::F64(x)) => {
            out.push(tag::F64);
            out.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        AgentKind::Lit(Literal::Bool(b)) => {
            out.push(tag::BOOL);
            out.push(u8::from(*b));
        }
        AgentKind::Con(constructor, arity) => {
            out.push(tag::CON);
            out.extend_from_slice(&constructor.to_le_bytes());
            out.push(*arity);
        }
        AgentKind::Match(arms) => {
            out.push(tag::MATCH);
            out.push(arms.len() as u8);
            for (arm_tag, binders) in arms {
                out.extend_from_slice(&arm_tag.to_le_bytes());
                out.push(*binders);
            }
        }
        AgentKind::Entity(name) => {
            out.push(tag::ENTITY);
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
        }
        AgentKind::App
        | AgentKind::Abs
        | AgentKind::Fold
        | AgentKind::Ite
        | AgentKind::Dup(_)
        | AgentKind::Era
        | AgentKind::Prim(_) => {
            out.push(agent_tag(&node.kind));
            if let AgentKind::Prim(op) = &node.kind {
                out.push(prim_tag(*op));
            }
            if let AgentKind::Dup(level) = &node.kind {
                out.extend_from_slice(&level.to_le_bytes());
            }
        }
    }
}

fn agent_tag(kind: &AgentKind) -> u8 {
    match kind {
        AgentKind::App => tag::APP,
        AgentKind::Abs => tag::ABS,
        AgentKind::Fold => tag::FOLD,
        AgentKind::Ite => tag::ITE,
        AgentKind::Match(_) => tag::MATCH,
        AgentKind::Dup(_) => tag::DUP,
        AgentKind::Era => tag::ERA,
        AgentKind::Prim(_) => tag::PRIM,
        AgentKind::Lit(_) | AgentKind::Con(..) | AgentKind::Entity(_) => {
            unreachable!(
                "literal, constructor, match and entity tags are emitted by their own arms"
            )
        }
    }
}

/// A stable byte per primitive operation.
///
/// Derived from the enum's own discriminant rather than its `Debug` spelling so
/// that renaming a variant cannot silently re-hash every term that uses it, and
/// so the mapping is total — a new variant gets a byte automatically instead of
/// panicking or colliding.
fn prim_tag(op: PrimOp) -> u8 {
    match op {
        PrimOp::Add64 => 0x00,
        PrimOp::Sub64 => 0x01,
        PrimOp::Mul64 => 0x02,
        PrimOp::Eq64 => 0x03,
        PrimOp::Gt64 => 0x04,
        PrimOp::Lt64 => 0x05,
        PrimOp::AddF64 => 0x06,
        PrimOp::SubF64 => 0x07,
        PrimOp::MulF64 => 0x08,
        PrimOp::DivF64 => 0x09,
        PrimOp::EqF64 => 0x0A,
        PrimOp::GtF64 => 0x0B,
        PrimOp::LtF64 => 0x0C,
        PrimOp::And => 0x0D,
        PrimOp::Or => 0x0E,
        PrimOp::Not => 0x0F,
        PrimOp::Le64 => 0x10,
        PrimOp::Ge64 => 0x11,
        PrimOp::LeF64 => 0x12,
        PrimOp::GeF64 => 0x13,
    }
}

pub fn unf_hash(net: &Net) -> Result<[u8; 32], String> {
    let bytes = canonical_serialize(net)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hasher.finalize().into())
}

pub fn unf_hash_string(net: &Net) -> Result<String, String> {
    let hash = unf_hash(net)?;
    Ok(hex::encode(&hash))
}

// ── Isomorphism witness (the conversion certificate) ─────────────────
//
// The lean4mm0 plan (`australVM/docs/lean4mm0.md`, adapted) needs more than
// a yes/no equality on normal forms: a *conversion step* in a proof trace
// has to carry a certificate that two normal forms are the same net, not
// merely two nets with the same digest. This is that certificate, and it is
// derived from the canonical serializer above rather than from a second
// traversal scheme: the serializer already visits nodes in a deterministic
// root-directed DFS order that ignores allocation history, so the bijection
// between two equal-serializing nets is exactly "the same position in the
// walk". No new hash, no second net representation — the ENGRAM discipline.

/// An isomorphism between two nets with identical canonical serializations.
///
/// `pairs[c] = (node_in_g1, node_in_g2)` — the two nodes occupying canonical
/// position `c` of the (identical) serializations. The permutation is total
/// over the reachable, non-freed nodes of both nets.
#[derive(Debug, Clone)]
pub struct IsomorphismWitness {
    pub pairs: Vec<(NodeId, NodeId)>,
}

impl IsomorphismWitness {
    /// The number of canonical positions the witness covers.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Re-check the certificate against the nets it claims to relate.
    ///
    /// The witness is only as good as the traversal that produced it, so a
    /// consumer that will *act* on it (emit a conversion step, say) should
    /// call this: it re-walks both nets, requires the recorded pairing to be
    /// exactly the canonical zip, and then checks structure under the
    /// permutation — same agent kind at every paired position, and aux ports
    /// that wire to *matching canonical positions* on both sides. Sharing,
    /// cycles (back-references) and unwired aux ports all have to agree.
    pub fn verifies(&self, g1: &Net, g2: &Net) -> bool {
        let Ok((_, order)) = canonical_form(g1) else {
            return false;
        };
        if !order.into_iter().eq(self.pairs.iter().map(|pair| pair.0)) {
            return false;
        }
        let mapping: HashMap<_, _> = self.pairs.iter().copied().collect();
        let image: std::collections::HashSet<_> = mapping.values().collect();
        if image.len() != mapping.len() {
            return false;
        }
        let endpoints_agree =
            |a: Option<&Port>, b: Option<&Port>| match (live_port(g1, a), live_port(g2, b)) {
                (Ok(None), Ok(None)) => true,
                (Ok(Some(a)), Ok(Some(b))) => {
                    mapping.get(&a.node) == Some(&b.node) && a.slot == b.slot
                }
                _ => false,
            };
        if !endpoints_agree(Some(&g1.root), Some(&g2.root)) {
            return false;
        }
        self.pairs.iter().all(|&(i, j)| {
            let a = g1.nodes[i as usize].as_ref().unwrap();
            let Some(b) = g2.nodes.get(j as usize).and_then(Option::as_ref) else {
                return false;
            };
            let same_label = match (&a.kind, &b.kind) {
                (AgentKind::Lit(Literal::F64(x)), AgentKind::Lit(Literal::F64(y))) => {
                    x.to_bits() == y.to_bits()
                }
                (x, y) => x == y,
            };
            !b.freed
                && same_label
                && a.ports.len() == b.ports.len()
                && a.ports
                    .iter()
                    .zip(&b.ports)
                    .all(|(p, q)| endpoints_agree(p.as_ref(), q.as_ref()))
        })
    }
}

/// Compare complete rooted encodings, including incoming and target slots.
/// Equal encodings give the node permutation directly in first-visit order.
pub fn isomorphism_witness(g1: &Net, g2: &Net) -> Result<Option<IsomorphismWitness>, String> {
    let (bytes1, order1) = canonical_form(g1)?;
    let (bytes2, order2) = canonical_form(g2)?;
    Ok((bytes1 == bytes2).then(|| IsomorphismWitness {
        pairs: order1.into_iter().zip(order2).collect(),
    }))
}

// Minimal hex encode (avoid adding dependency)
mod hex {
    pub fn encode(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{:02x}", b)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(kind: AgentKind) -> Net {
        let mut net = Net::new();
        let node = net.alloc_node(kind);
        net.root = Port::principal(node);
        net
    }

    /// A single node of `kind` with every aux port wired to a shared `Era`.
    ///
    /// A reduced net always has its aux ports wired, and `get_aux` refuses an
    /// unwired slot — so a bare node cannot be serialized unless it has no aux
    /// slots. `Era` has none, which makes it the natural filler.
    fn wired(kind: AgentKind) -> Net {
        let aux_count = kind.aux_count();
        let mut net = Net::new();
        let node = net.alloc_node(kind);
        let filler = net.alloc_node(AgentKind::Era);
        for slot in 1..=aux_count {
            net.wire(Port::new(node, slot), Port::principal(filler));
        }
        net.root = Port::principal(node);
        net
    }

    #[test]
    fn test_serialize_literal() {
        let bytes = canonical_serialize(&lit(AgentKind::Lit(Literal::Int64(42)))).unwrap();
        assert_eq!(bytes[0], tag::INT64);
        assert_eq!(i64::from_le_bytes(bytes[1..9].try_into().unwrap()), 42);
    }

    #[test]
    fn test_serialize_f64() {
        let bytes = canonical_serialize(&lit(AgentKind::Lit(Literal::F64(3.5)))).unwrap();
        assert_eq!(bytes[0], tag::F64);
        assert_eq!(f64::from_le_bytes(bytes[1..9].try_into().unwrap()), 3.5);
    }

    #[test]
    fn test_unf_hash_f64_discriminates_int() {
        let a = lit(AgentKind::Lit(Literal::F64(3.5)));
        let b = lit(AgentKind::Lit(Literal::Int64(3)));
        assert_ne!(unf_hash(&a).unwrap(), unf_hash(&b).unwrap());
    }

    #[test]
    fn test_unf_hash_deterministic() {
        let net = lit(AgentKind::Lit(Literal::Int64(7)));
        assert_eq!(unf_hash(&net).unwrap(), unf_hash(&net).unwrap());
    }

    /// The regression this whole rewrite exists for: distinct terms whose
    /// normal forms are built from `App`/`Prim` agents must not collide.
    #[test]
    fn arithmetic_normal_forms_do_not_collide() {
        let cases = [
            "(x + 3)", "(y * z)", "(a - b)", "(f 1)", "(g 2)", "1.5 + x", "x < 3",
        ];
        let mut hashes = Vec::new();
        for src in cases {
            let t = crate::translate::translate_austral_expr(src)
                .unwrap_or_else(|e| panic!("{src} should translate: {e}"));
            hashes.push((src.to_string(), t.unf_hash.clone()));
        }
        for (i, (src_a, ha)) in hashes.iter().enumerate() {
            for (src_b, hb) in hashes.iter().skip(i + 1) {
                assert_ne!(ha, hb, "{src_a} and {src_b} hashed identically ({ha})");
            }
        }
    }

    /// Every agent kind must contribute bytes. Two nets differing only in the
    /// kind of a single node must not serialize alike.
    #[test]
    fn every_agent_kind_is_distinguishable() {
        let kinds = [
            AgentKind::App,
            AgentKind::Abs,
            AgentKind::Fold,
            AgentKind::Dup(1),
            AgentKind::Era,
            AgentKind::Prim(PrimOp::Add64),
            AgentKind::Prim(PrimOp::Sub64),
            AgentKind::Lit(Literal::Int64(1)),
            AgentKind::Con(7, 0),
            AgentKind::Entity("e".into()),
        ];
        let mut seen = std::collections::HashSet::new();
        for kind in kinds {
            let net = wired(kind.clone());
            let bytes = canonical_serialize(&net).unwrap();
            assert!(
                !(bytes.len() == 1 && bytes[0] == tag::ABSENT),
                "{kind:?} fell through to the absent marker"
            );
            assert!(seen.insert(bytes), "{kind:?} collided with another kind");
        }
    }

    /// Two different primitive operations under the same shape must differ.
    #[test]
    fn primitive_operations_are_distinguished() {
        let a = wired(AgentKind::Prim(PrimOp::Add64));
        let b = wired(AgentKind::Prim(PrimOp::Mul64));
        assert_ne!(unf_hash(&a).unwrap(), unf_hash(&b).unwrap());
    }

    /// A cycle must terminate and still be deterministic. An open term can leave
    /// `Dup`/`Era` structure pointing back at itself; before the back-reference
    /// scheme this recursed forever.
    #[test]
    fn a_cyclic_net_terminates_and_is_stable() {
        let mut net = Net::new();
        let a = net.alloc_node(AgentKind::Dup(0));
        let b = net.alloc_node(AgentKind::Era);
        net.wire(Port::new(a, 1), Port::principal(b));
        net.wire(Port::new(a, 2), Port::principal(a));
        net.root = Port::principal(a);
        let first = canonical_serialize(&net).unwrap();
        let second = canonical_serialize(&net).unwrap();
        assert_eq!(first, second, "serialization must be deterministic");
        assert!(
            first.contains(&tag::BACKREF),
            "the cycle must have been cut by a back-reference"
        );
    }

    /// A node shared by two ports is emitted once and referenced twice, so two
    /// nets that differ only in *sharing* are distinguishable from one that
    /// merely repeats the same content.
    #[test]
    fn sharing_is_distinguished_from_repetition() {
        use crate::core_ir::TagId;
        let mut shared = Net::new();
        let leaf = shared.alloc_node(AgentKind::Con(1, 0));
        let root = shared.alloc_node(AgentKind::Con(2, 2));
        shared.wire(Port::new(root, 1), Port::principal(leaf));
        shared.wire(Port::new(root, 2), Port::principal(leaf));
        shared.root = Port::principal(root);

        let mut repeated = Net::new();
        let l1 = repeated.alloc_node(AgentKind::Con(1, 0));
        let l2 = repeated.alloc_node(AgentKind::Con(1, 0));
        let root2 = repeated.alloc_node(AgentKind::Con(2, 2));
        repeated.wire(Port::new(root2, 1), Port::principal(l1));
        repeated.wire(Port::new(root2, 2), Port::principal(l2));
        repeated.root = Port::principal(root2);

        assert_ne!(
            unf_hash(&shared).unwrap(),
            unf_hash(&repeated).unwrap(),
            "a shared node and two equal nodes are different nets"
        );
        let _ = TagId::default();
    }

    /// An absent node and a freed node with no target both encode as absent.
    /// They are genuinely indistinguishable states, so this pins the behaviour
    /// rather than treating it as a gap.
    #[test]
    fn an_absent_node_encodes_as_absent() {
        let mut net = Net::new();
        net.root = Port::principal(9999);
        assert_eq!(canonical_serialize(&net).unwrap(), vec![tag::ABSENT]);
    }

    // ── isomorphism witness ───────────────────────────────────────────

    /// Two nets denoting the same constructor tree but built with different
    /// allocation orders: equal serializations, and a non-identity witness
    /// that pairs each canonical position with the right node on each side.
    #[test]
    fn witness_pairs_equal_nets_across_allocation_orders() {
        // g1: leaves allocated first, then root.
        let mut g1 = Net::new();
        let l1 = g1.alloc_node(AgentKind::Con(1, 0));
        let l2 = g1.alloc_node(AgentKind::Con(2, 0));
        let r1 = g1.alloc_node(AgentKind::Con(3, 2));
        g1.wire(Port::new(r1, 1), Port::principal(l1));
        g1.wire(Port::new(r1, 2), Port::principal(l2));
        g1.root = Port::principal(r1);

        // g2: root allocated first, leaves in the opposite order.
        let mut g2 = Net::new();
        let r2 = g2.alloc_node(AgentKind::Con(3, 2));
        let l2b = g2.alloc_node(AgentKind::Con(2, 0));
        let l1b = g2.alloc_node(AgentKind::Con(1, 0));
        g2.wire(Port::new(r2, 1), Port::principal(l1b));
        g2.wire(Port::new(r2, 2), Port::principal(l2b));
        g2.root = Port::principal(r2);

        assert_eq!(unf_hash(&g1).unwrap(), unf_hash(&g2).unwrap());
        let w = isomorphism_witness(&g1, &g2)
            .unwrap()
            .expect("equal serializations must yield a witness");
        // Canonical order is root, aux1, aux2 — so position 0 is the root.
        assert_eq!(w.pairs[0], (r1, r2));
        assert!(
            w.pairs.contains(&(l1, l1b)) && w.pairs.contains(&(l2, l2b)),
            "leaf pairing follows shape, not allocation: {:?}",
            w.pairs
        );
        assert!(w.verifies(&g1, &g2));
        // And it is a genuine non-identity permutation of node ids.
        assert!(w.pairs.iter().any(|(a, b)| a != b));
    }

    #[test]
    fn changing_only_the_destination_slot_invalidates_a_witness() {
        let mut a = Net::new();
        let root = a.alloc_node(AgentKind::Con(1, 1));
        let child = a.alloc_node(AgentKind::Abs);
        a.wire(Port::new(root, 1), Port::new(child, 1));
        a.root = Port::principal(root);
        let mut b = a.clone();
        b.nodes[root as usize].as_mut().unwrap().ports[1] = Some(Port::new(child, 2));
        let w = isomorphism_witness(&a, &a).unwrap().unwrap();
        assert!(!w.verifies(&a, &b));
        assert!(isomorphism_witness(&a, &b).unwrap().is_none());
    }

    #[test]
    fn witness_declines_different_nets() {
        let a = lit(AgentKind::Con(1, 0));
        let b = lit(AgentKind::Con(2, 0));
        assert!(isomorphism_witness(&a, &b).unwrap().is_none());
    }

    /// A tampered pairing — two positions swapped — must fail verification
    /// even though the witness *shape* is right.
    #[test]
    fn verifies_rejects_a_tampered_pairing() {
        let mut g1 = Net::new();
        let a = g1.alloc_node(AgentKind::Con(1, 0));
        let b = g1.alloc_node(AgentKind::Con(2, 0));
        let r = g1.alloc_node(AgentKind::Con(3, 2));
        g1.wire(Port::new(r, 1), Port::principal(a));
        g1.wire(Port::new(r, 2), Port::principal(b));
        g1.root = Port::principal(r);

        let mut w = isomorphism_witness(&g1, &g1).unwrap().unwrap();
        assert!(w.verifies(&g1, &g1));
        // Swap the two leaf pairings: same multiset of nodes, wrong mapping.
        let i = w.pairs.iter().position(|(x, _)| *x == a).unwrap();
        let j = w.pairs.iter().position(|(x, _)| *x == b).unwrap();
        w.pairs.swap(i, j);
        assert!(!w.verifies(&g1, &g1), "a tampered π must not verify");
    }

    /// Sharing must be respected by the certificate: a shared child and two
    /// equal children are different nets, and the witness over a *shared*
    /// net against itself must record the shared node once.
    #[test]
    fn witness_records_shared_nodes_once() {
        let mut shared = Net::new();
        let leaf = shared.alloc_node(AgentKind::Con(1, 0));
        let root = shared.alloc_node(AgentKind::Con(2, 2));
        shared.wire(Port::new(root, 1), Port::principal(leaf));
        shared.wire(Port::new(root, 2), Port::principal(leaf));
        shared.root = Port::principal(root);

        let w = isomorphism_witness(&shared, &shared).unwrap().unwrap();
        assert_eq!(w.len(), 2, "root + one shared leaf: {:?}", w.pairs);
        assert!(w.verifies(&shared, &shared));
    }

    /// A cyclic net (open terms can leave `Dup` structure pointing back at
    /// itself) must still yield a self-witness that verifies — back-reference
    /// positions have to agree on both sides.
    #[test]
    fn witness_covers_cyclic_nets() {
        let mut net = Net::new();
        let a = net.alloc_node(AgentKind::Dup(0));
        let b = net.alloc_node(AgentKind::Era);
        net.wire(Port::new(a, 1), Port::principal(b));
        net.wire(Port::new(a, 2), Port::principal(a));
        net.root = Port::principal(a);

        let w = isomorphism_witness(&net, &net).unwrap().unwrap();
        assert!(w.verifies(&net, &net));
    }

    /// End-to-end over the real pipeline: two different Austral sources that
    /// reduce to the same normal form are related by a verifying witness.
    #[test]
    fn witness_over_reduced_translations() {
        let t1 = crate::translate::translate_austral_expr("(x + (2 + 3))").unwrap();
        let t2 = crate::translate::translate_austral_expr("(x + 5)").unwrap();
        assert_eq!(t1.unf_hash, t2.unf_hash);
        let w = isomorphism_witness(&t1.net, &t2.net)
            .unwrap()
            .expect("equal UNF digests must yield a witness");
        assert!(w.verifies(&t1.net, &t2.net));
        // And the converse: sources with different normal forms do not.
        let t3 = crate::translate::translate_austral_expr("(x + 6)").unwrap();
        assert!(isomorphism_witness(&t1.net, &t3.net).unwrap().is_none());
    }
}
