//! Symbol tables for dimensions, indices, tensors, and scalar symbols.
//!
//! Bound indices are represented by stable `IndexId`s rather than bare strings,
//! so nested reductions that reuse the same source name remain distinct.

use std::fmt;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::diagnostics::SourceLocation;
use crate::types::ScalarType;

/// Stable identifier for a symbolic dimension (e.g. `B`, `L`, `D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DimId(pub u32);

/// Stable identifier for a bound or global index variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IndexId(pub u32);

/// Stable identifier for a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u32);

/// Stable identifier for a free scalar symbol (e.g. `x`, `y`, `k` in expressions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SymbolId(pub u32);

impl fmt::Display for DimId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dim#{}", self.0)
    }
}

impl fmt::Display for IndexId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "idx#{}", self.0)
    }
}

impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tensor#{}", self.0)
    }
}

impl fmt::Display for SymbolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sym#{}", self.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimInfo {
    pub id: DimId,
    pub name: String,
    pub location: SourceLocation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexInfo {
    pub id: IndexId,
    /// Source name (may be shadowed by nested binders).
    pub name: String,
    /// Optional global range start/end as source text markers; resolved later.
    pub is_global: bool,
    pub location: SourceLocation,
}

/// Tensor axis: symbolic dimension or compile-time constant extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    Dim(DimId),
    Const(u64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub id: TensorId,
    pub name: String,
    pub shape: Vec<Axis>,
    pub dtype: ScalarType,
    pub location: SourceLocation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolInfo {
    pub id: SymbolId,
    pub name: String,
    pub location: SourceLocation,
}

/// Global symbol tables for a program.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SymbolTable {
    dims: IndexMap<String, DimId>,
    dim_infos: Vec<DimInfo>,
    indices: IndexMap<String, IndexId>,
    index_infos: Vec<IndexInfo>,
    tensors: IndexMap<String, TensorId>,
    tensor_infos: Vec<TensorInfo>,
    symbols: IndexMap<String, SymbolId>,
    symbol_infos: Vec<SymbolInfo>,
}

impl SymbolTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn declare_dim(&mut self, name: String, location: SourceLocation) -> Result<DimId, String> {
        if self.dims.contains_key(&name) {
            return Err(format!("duplicate dimension declaration: {name}"));
        }
        let id = DimId(self.dim_infos.len() as u32);
        self.dims.insert(name.clone(), id);
        self.dim_infos.push(DimInfo { id, name, location });
        Ok(id)
    }

    pub fn declare_global_index(
        &mut self,
        name: String,
        location: SourceLocation,
    ) -> Result<IndexId, String> {
        if self.indices.contains_key(&name) {
            return Err(format!("duplicate index declaration: {name}"));
        }
        let id = IndexId(self.index_infos.len() as u32);
        self.indices.insert(name.clone(), id);
        self.index_infos.push(IndexInfo {
            id,
            name,
            is_global: true,
            location,
        });
        Ok(id)
    }

    /// Allocate a fresh binder id (for reductions), optionally reusing a source name.
    /// Nested binders with the same source name get distinct ids.
    pub fn fresh_binder(&mut self, name: String, location: SourceLocation) -> IndexId {
        let id = IndexId(self.index_infos.len() as u32);
        self.index_infos.push(IndexInfo {
            id,
            name,
            is_global: false,
            location,
        });
        id
    }

    pub fn declare_tensor(
        &mut self,
        name: String,
        shape: Vec<Axis>,
        dtype: ScalarType,
        location: SourceLocation,
    ) -> Result<TensorId, String> {
        if self.tensors.contains_key(&name) {
            return Err(format!("duplicate tensor declaration: {name}"));
        }
        let id = TensorId(self.tensor_infos.len() as u32);
        self.tensors.insert(name.clone(), id);
        self.tensor_infos.push(TensorInfo {
            id,
            name,
            shape,
            dtype,
            location,
        });
        Ok(id)
    }

    /// Get or create a free scalar symbol.
    pub fn intern_symbol(&mut self, name: &str, location: SourceLocation) -> SymbolId {
        if let Some(&id) = self.symbols.get(name) {
            return id;
        }
        let id = SymbolId(self.symbol_infos.len() as u32);
        self.symbols.insert(name.to_string(), id);
        self.symbol_infos.push(SymbolInfo {
            id,
            name: name.to_string(),
            location,
        });
        id
    }

    pub fn lookup_dim(&self, name: &str) -> Option<DimId> {
        self.dims.get(name).copied()
    }

    pub fn lookup_index(&self, name: &str) -> Option<IndexId> {
        self.indices.get(name).copied()
    }

    pub fn lookup_tensor(&self, name: &str) -> Option<TensorId> {
        self.tensors.get(name).copied()
    }

    pub fn lookup_symbol(&self, name: &str) -> Option<SymbolId> {
        self.symbols.get(name).copied()
    }

    pub fn dim_info(&self, id: DimId) -> &DimInfo {
        &self.dim_infos[id.0 as usize]
    }

    pub fn index_info(&self, id: IndexId) -> &IndexInfo {
        &self.index_infos[id.0 as usize]
    }

    pub fn tensor_info(&self, id: TensorId) -> &TensorInfo {
        &self.tensor_infos[id.0 as usize]
    }

    pub fn symbol_info(&self, id: SymbolId) -> &SymbolInfo {
        &self.symbol_infos[id.0 as usize]
    }

    pub fn dim_name(&self, id: DimId) -> &str {
        &self.dim_info(id).name
    }

    pub fn index_name(&self, id: IndexId) -> &str {
        &self.index_info(id).name
    }

    pub fn tensor_name(&self, id: TensorId) -> &str {
        &self.tensor_info(id).name
    }

    pub fn symbol_name(&self, id: SymbolId) -> &str {
        &self.symbol_info(id).name
    }

    pub fn dims(&self) -> &[DimInfo] {
        &self.dim_infos
    }

    pub fn indices(&self) -> &[IndexInfo] {
        &self.index_infos
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensor_infos
    }

    pub fn symbols(&self) -> &[SymbolInfo] {
        &self.symbol_infos
    }
}
