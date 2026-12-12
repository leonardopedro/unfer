use crate::core_ir::{Literal, PrimOp, TagId};
use std::fmt;

pub type NodeId = u32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Port {
    pub node: NodeId,
    pub slot: u8,
}

impl Port {
    pub fn new(node: NodeId, slot: u8) -> Self {
        Self { node, slot }
    }

    pub fn principal(node: NodeId) -> Self {
        Self { node, slot: 0 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum AgentKind {
    App,
    Abs,
    Con(TagId, u8),
    /// A finite-tag case split. Aux 1 is the scrutinee, aux 2..=m+1 are the
    /// arm bodies in source order, and the remaining slots are each arm's
    /// binders (in arm order, in pattern order). The vector records
    /// `(constructor tag, binder count)` per arm, because the payload arity
    /// is what the scrutinee's constructor has to agree with. Principal = the
    /// result, the same polarity as `Fold` and `Ite`.
    Match(Vec<(TagId, u8)>),
    Fold,
    /// `if`: principal = the `Bool` condition, aux 1 = then, aux 2 = else.
    Ite,
    Dup(u16),
    Era,
    Prim(PrimOp),
    Lit(Literal),
    Entity(String),
}

impl AgentKind {
    pub fn aux_count(&self) -> u8 {
        match self {
            AgentKind::App => 2,
            AgentKind::Abs => 2,
            AgentKind::Con(_, arity) => *arity,
            AgentKind::Match(arms) => {
                1 + arms.len() as u8 + arms.iter().map(|(_, n)| *n).sum::<u8>()
            }
            AgentKind::Fold => 3,
            AgentKind::Ite => 3,
            AgentKind::Dup(_) => 2,
            AgentKind::Era => 0,
            AgentKind::Prim(_) => 2,
            AgentKind::Lit(_) => 0,
            AgentKind::Entity(_) => 0,
        }
    }
}

impl fmt::Display for AgentKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AgentKind::App => write!(f, "App"),
            AgentKind::Abs => write!(f, "Abs"),
            AgentKind::Con(tag, _) => write!(f, "Con({})", tag),
            AgentKind::Match(arms) => {
                let arms: Vec<String> = arms
                    .iter()
                    .map(|(tag, n)| format!("{tag}/{n}"))
                    .collect();
                write!(f, "Match[{}]", arms.join(","))
            }
            AgentKind::Fold => write!(f, "Fold"),
            AgentKind::Ite => write!(f, "Ite"),
            AgentKind::Dup(level) => write!(f, "Dup({})", level),
            AgentKind::Era => write!(f, "Era"),
            AgentKind::Prim(op) => write!(f, "{:?}", op),
            AgentKind::Lit(lit) => write!(f, "{}", lit),
            AgentKind::Entity(name) => write!(f, "Entity({})", name),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Node {
    pub kind: AgentKind,
    pub ports: Vec<Option<Port>>,
    pub freed: bool,
}

impl Node {
    pub fn new(kind: AgentKind) -> Self {
        let aux_count = kind.aux_count() as usize;
        let mut ports = Vec::with_capacity(aux_count + 1);
        ports.push(None); // principal port
        for _ in 0..aux_count {
            ports.push(None);
        }
        Self {
            kind,
            ports,
            freed: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Net {
    pub nodes: Vec<Option<Node>>,
    pub free_list: Vec<NodeId>,
    pub active_pairs: Vec<(NodeId, NodeId)>,
    pub root: Port,
    pub var_bindings: std::collections::HashMap<String, Port>,
}

impl Default for Net {
    fn default() -> Self {
        Self::new()
    }
}

impl Net {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            active_pairs: Vec::new(),
            root: Port::new(0, 0),
            var_bindings: std::collections::HashMap::new(),
        }
    }

    pub fn alloc_node(&mut self, kind: AgentKind) -> NodeId {
        // Deliberately never reuse a freed id — `free_list` still records
        // frees, but nothing pops it.
        //
        // A freed node is a *forwarding stub* by design: `net.root`, the
        // body wire beta leaves on `App.2`, and every un-redirected partner
        // keep pointing at `(id, slot)`, and `resolve_port`, readback and
        // hashing all follow those pointers through freed nodes. Recycling
        // the id replaced the stub with an unrelated fresh node, so a walk
        // either indexed past the new node's port vector ("index out of
        // bounds") or — when the stale slot happened to be in range —
        // followed the *new* node's port: reading another term's wire and
        // publishing a value that was never computed. In-place reuse needs
        // a real allocator that knows the stub is unreachable; none of the
        // interaction rules can promise that.
        let id = self.nodes.len() as NodeId;
        self.nodes.push(Some(Node::new(kind)));
        id
    }

    pub fn free_node(&mut self, id: NodeId) {
        if let Some(node) = self.nodes[id as usize].as_mut() {
            node.freed = true;
        }
        self.free_list.push(id);
    }

    pub fn is_freed(&self, id: NodeId) -> bool {
        self.nodes[id as usize]
            .as_ref()
            .map(|n| n.freed)
            .unwrap_or(true)
    }

    pub fn wire(&mut self, a: Port, b: Port) {
        // Bounds-guarded: a `Lit`/`Entity` has exactly one port (its
        // principal), so wiring an out-of-range slot is a no-op rather than a
        // panic. Every caller that legitimately means "this port" uses the
        // principal slot.
        if let Some(node) = self.nodes.get_mut(a.node as usize).and_then(|n| n.as_mut())
            && let Some(slot) = node.ports.get_mut(a.slot as usize)
        {
            *slot = Some(b.clone());
        }
        if let Some(node) = self.nodes.get_mut(b.node as usize).and_then(|n| n.as_mut())
            && let Some(slot) = node.ports.get_mut(b.slot as usize)
        {
            *slot = Some(a);
        }
    }

    pub fn get_aux(&self, node: NodeId, slot: u8) -> Result<Port, String> {
        let node_ref = self
            .nodes
            .get(node as usize)
            .and_then(|n| n.as_ref())
            .ok_or_else(|| format!("no such node {node}"))?;
        node_ref
            .ports
            .get(slot as usize)
            .and_then(|p| p.clone())
            .ok_or_else(|| {
                format!(
                    "no port at node {} slot {} ({} has {} port(s))",
                    node,
                    slot,
                    node_ref.kind,
                    node_ref.ports.len()
                )
            })
    }

    pub fn get_principal(&self, node: NodeId) -> Result<Port, String> {
        self.get_aux(node, 0)
    }

    pub fn get_connected_lit(&self, node: NodeId, slot: u8) -> Option<Literal> {
        let port = self.get_aux(node, slot).ok()?;
        let other = &self.nodes[port.node as usize];
        if let Some(other_node) = other
            && let AgentKind::Lit(lit) = &other_node.kind
        {
            return Some(lit.clone());
        }
        None
    }

    pub fn collect_active_pairs(&mut self) {
        for i in 0..self.nodes.len() {
            if self.is_freed(i as NodeId) {
                continue;
            }
            if let Some(node) = &self.nodes[i]
                && let Some(principal) = &node.ports[0]
            {
                let resolved = self.resolve_port(principal);
                // An `Entity` is an unbound name — an unknown function or
                // value — not an agent with an interaction rule. A pair with one
                // is *suspended*, not a redex: the enclosing application waits
                // for the name to be bound. `interact` has no `Entity` arm and
                // falls through to a catch-all that does nothing, so forming
                // the pair here made `add(41)` spin until the iteration cap
                // with the node count unchanged. No rule can be broken by this,
                // because no rule involves `Entity`.
                if resolved.node != i as NodeId
                    && let Some(other_node) = &self.nodes[resolved.node as usize]
                    && !other_node.freed
                    && !matches!(other_node.kind, AgentKind::Entity(_))
                    && !matches!(node.kind, AgentKind::Entity(_))
                    && let Some(other_principal) = &other_node.ports[0]
                {
                    let other_resolved = self.resolve_port(other_principal);
                    if other_resolved.node == i as NodeId {
                        let a = i as NodeId;
                        let b = resolved.node;
                        if a <= b {
                            self.active_pairs.push((a, b));
                        }
                    }
                }
            }
        }
    }

    pub fn resolve_port(&self, port: &Port) -> Port {
        let mut current = port.clone();
        let mut depth = 0;
        loop {
            if depth > 1000 {
                return current;
            }
            match self.nodes.get(current.node as usize) {
                Some(Some(node)) if node.freed => {
                    // Bounds-guarded: a freed `Lit`/`Entity` has one port
                    // (its principal); resolving a higher slot has nothing to
                    // hop to and is already terminal.
                    if let Some(Some(t)) = node.ports.get(current.slot as usize) {
                        current = t.clone();
                        depth += 1;
                    } else {
                        return current;
                    }
                }
                _ => return current,
            }
        }
    }

    pub fn collect_new_active_pairs(&mut self) {
        self.collect_active_pairs();
    }

    pub fn bind_var(&mut self, name: &str, port: Port) {
        self.var_bindings.insert(name.to_string(), port);
    }

    /// Bind `name` and hand back what it was bound to before, so a binder can
    /// shadow an enclosing one **inside its scope only**. Without this, a
    /// nested binder of the same name left its own port in place after the
    /// scope ended, and every later use of the outer name read the inner wire
    /// (measured: the inlined `authorize_gate` step's accumulator pointed back
    /// into the nested fold, so the readback printed `<cycle>`).
    pub fn replace_var(&mut self, name: &str, port: Port) -> Option<Port> {
        self.var_bindings.insert(name.to_string(), port)
    }

    /// Undo a [`Net::replace_var`] once the binder's scope is over.
    pub fn restore_var(&mut self, name: &str, previous: Option<Port>) {
        match previous {
            Some(port) => {
                self.var_bindings.insert(name.to_string(), port);
            }
            None => {
                self.var_bindings.remove(name);
            }
        }
    }

    pub fn lookup_var_port(&self, name: &str) -> Result<Port, String> {
        self.var_bindings
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unbound variable: {}", name))
    }
}
