//! Instructions that are executed on the results of a query.
//!
//! This allows us to execute the "right-hand-side" of a rule. The
//! implementation here is optimized to execute on a batch of rows at a time.
use std::{
    any::Any,
    hash::Hasher,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    free_join::{get_column_index_from_tableinfo, invoke_batch, invoke_batch_assign},
    numeric_id::{DenseIdMap, NumericId},
};
use egglog_concurrency::NotificationList;
use hashbrown::HashTable;
use rustc_hash::FxHasher;
use smallvec::SmallVec;

use crate::{
    BaseValues, ContainerValues, ExternalFunctionId, Offset, WrappedTable,
    common::Value,
    free_join::{
        CounterId, CounterReservation, Counters, ExternalFunctions, TableId, TableInfo, Variable,
    },
    offsets::Subset,
    pool::{Clear, Pooled, with_pool_set},
    row_buffer::TaggedRowBuffer,
    table_spec::{ColumnId, Constraint, MutationBuffer},
};

use self::mask::{Mask, MaskIter, ValueSource};

#[macro_use]
pub(crate) mod mask;

#[cfg(test)]
mod tests;

/// Built-in unboxed scalar operations for common `i64`/`bool` primitives.
///
/// In scalar execution, these operate directly on unboxed 63-bit signed `i64`
/// and `bool` `Value`s without virtual dispatch. Whenever an operand is boxed
/// (bit 63 set), an arithmetic/shift operation overflows or leaves the unboxed
/// 63-bit range, or an operation fails, execution falls back transparently to
/// `func` (and `on_fail` if present) for exact semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinPrimOp {
    AddI64,
    SubI64,
    MulI64,
    DivI64,
    RemI64,
    BitAndI64,
    BitOrI64,
    BitXorI64,
    ShlI64,
    ShrI64,
    NotI64,
    EqI64,
    LtI64,
    GtI64,
    LeI64,
    GeI64,
    NotBool,
    AndBool,
    OrBool,
    XorBool,
    IfI64,
    IfBool,
}

impl BuiltinPrimOp {
    /// Expected number of arguments for this built-in operation.
    pub const fn arity(self) -> usize {
        match self {
            BuiltinPrimOp::NotI64 | BuiltinPrimOp::NotBool => 1,
            BuiltinPrimOp::AddI64
            | BuiltinPrimOp::SubI64
            | BuiltinPrimOp::MulI64
            | BuiltinPrimOp::DivI64
            | BuiltinPrimOp::RemI64
            | BuiltinPrimOp::BitAndI64
            | BuiltinPrimOp::BitOrI64
            | BuiltinPrimOp::BitXorI64
            | BuiltinPrimOp::ShlI64
            | BuiltinPrimOp::ShrI64
            | BuiltinPrimOp::EqI64
            | BuiltinPrimOp::LtI64
            | BuiltinPrimOp::GtI64
            | BuiltinPrimOp::LeI64
            | BuiltinPrimOp::GeI64
            | BuiltinPrimOp::AndBool
            | BuiltinPrimOp::OrBool
            | BuiltinPrimOp::XorBool => 2,
            BuiltinPrimOp::IfI64 | BuiltinPrimOp::IfBool => 3,
        }
    }
}

#[inline(always)]
fn try_unbox_i64_fast(val: Value) -> Option<i64> {
    let rep = val.rep();
    if (rep >> 63) == 0 {
        Some(((rep << 1) as i64) >> 1)
    } else {
        None
    }
}

#[inline(always)]
fn try_box_i64_fast(v: i64) -> Option<Value> {
    if ((v << 1) >> 1) == v {
        Some(Value::new((v as u64) & ((1u64 << 63) - 1)))
    } else {
        None
    }
}

#[inline(always)]
fn resolve_switch_arm(
    sval: Value,
    min_key: i64,
    jump_table: &[Option<u32>],
    sparse_cases: &[(Value, u32)],
) -> Option<u32> {
    if !jump_table.is_empty() {
        try_unbox_i64_fast(sval)
            .and_then(|k| k.checked_sub(min_key))
            .and_then(|d| usize::try_from(d).ok())
            .and_then(|idx| jump_table.get(idx).copied().flatten())
    } else {
        sparse_cases
            .iter()
            .find(|(k, _)| *k == sval)
            .map(|(_, idx)| *idx)
    }
}

#[inline(always)]
fn eval_builtin_prim_scalar(op: BuiltinPrimOp, a: Value, b: Value, c: Value) -> Option<Value> {
    match op {
        BuiltinPrimOp::AddI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x.checked_add(y)?)
        }
        BuiltinPrimOp::SubI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x.checked_sub(y)?)
        }
        BuiltinPrimOp::MulI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x.checked_mul(y)?)
        }
        BuiltinPrimOp::DivI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x.checked_div(y)?)
        }
        BuiltinPrimOp::RemI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x.checked_rem(y)?)
        }
        BuiltinPrimOp::BitAndI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x & y)
        }
        BuiltinPrimOp::BitOrI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x | y)
        }
        BuiltinPrimOp::BitXorI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            try_box_i64_fast(x ^ y)
        }
        BuiltinPrimOp::ShlI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            let s = u32::try_from(y).ok()?;
            try_box_i64_fast(x.checked_shl(s)?)
        }
        BuiltinPrimOp::ShrI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            let s = u32::try_from(y).ok()?;
            try_box_i64_fast(x.checked_shr(s)?)
        }
        BuiltinPrimOp::NotI64 => try_box_i64_fast(!try_unbox_i64_fast(a)?),
        BuiltinPrimOp::EqI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            Some(Value::new(u64::from(x == y)))
        }
        BuiltinPrimOp::LtI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            Some(Value::new(u64::from(x < y)))
        }
        BuiltinPrimOp::GtI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            Some(Value::new(u64::from(x > y)))
        }
        BuiltinPrimOp::LeI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            Some(Value::new(u64::from(x <= y)))
        }
        BuiltinPrimOp::GeI64 => {
            let (x, y) = (try_unbox_i64_fast(a)?, try_unbox_i64_fast(b)?);
            Some(Value::new(u64::from(x >= y)))
        }
        BuiltinPrimOp::NotBool => Some(Value::new(u64::from(a.rep() == 0))),
        BuiltinPrimOp::AndBool => Some(Value::new(u64::from(a.rep() != 0 && b.rep() != 0))),
        BuiltinPrimOp::OrBool => Some(Value::new(u64::from(a.rep() != 0 || b.rep() != 0))),
        BuiltinPrimOp::XorBool => Some(Value::new(u64::from((a.rep() != 0) ^ (b.rep() != 0)))),
        BuiltinPrimOp::IfI64 | BuiltinPrimOp::IfBool => Some(if a.rep() != 0 { b } else { c }),
    }
}

/// A representation of a value within a query or rule.
///
/// A QueryEntry is either a variable bound in a join, or an untyped constant.
#[derive(Copy, Clone, Debug)]
pub enum QueryEntry {
    Var(Variable),
    Const(Value),
}

impl From<Variable> for QueryEntry {
    fn from(var: Variable) -> Self {
        QueryEntry::Var(var)
    }
}

impl From<Value> for QueryEntry {
    fn from(val: Value) -> Self {
        QueryEntry::Const(val)
    }
}

/// A value that can be written to a table in an action.
#[derive(Debug, Clone, Copy)]
pub enum WriteVal {
    /// A variable or a constant.
    QueryEntry(QueryEntry),
    /// A fresh value from the given counter.
    IncCounter(CounterId),
    /// The value of the current row index.
    CurrentVal(usize),
}

impl<T> From<T> for WriteVal
where
    T: Into<QueryEntry>,
{
    fn from(val: T) -> Self {
        WriteVal::QueryEntry(val.into())
    }
}

impl From<CounterId> for WriteVal {
    fn from(ctr: CounterId) -> Self {
        WriteVal::IncCounter(ctr)
    }
}

/// A value that can be written to the database during a merge action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MergeVal {
    /// A fresh value from the given counter.
    Counter(CounterId),
    /// A standard constant value.
    Constant(Value),
}

impl From<CounterId> for MergeVal {
    fn from(ctr: CounterId) -> Self {
        MergeVal::Counter(ctr)
    }
}

impl From<Value> for MergeVal {
    fn from(val: Value) -> Self {
        MergeVal::Constant(val)
    }
}

/// Reusable scratch register file for the scalar action VM (`matches <= 32`).
///
/// Retained in the thread-local pool without shrinking `len` in release builds
/// so rules with many branch-local variables never re-zero or reallocate the
/// register file between firings. Every variable read in `run_instrs_scalar`
/// is written either by the query bindings or by an earlier instruction in the
/// same execution; debug builds still poison slots with `Value::stale()` on
/// return to catch any violation.
#[derive(Default)]
pub(crate) struct ScalarVars(pub(crate) Vec<Value>);

impl Clear for ScalarVars {
    fn reuse(&self) -> bool {
        self.0.capacity() > 0
    }
    fn clear(&mut self) {
        #[cfg(debug_assertions)]
        self.0.fill(Value::stale());
    }
    fn bytes(&self) -> usize {
        self.0.capacity() * std::mem::size_of::<Value>()
    }
}

/// Bindings store a sequence of values for a given set of variables.
///
/// The intent of bindings is to store a sequence of mappings from [`Variable`] to [`Value`], in a
/// struct-of-arrays style that is better laid out for processing bindings in batches.
pub(crate) struct Bindings {
    matches: usize,
    /// The maximum number of calls to `push` that we can receive before we clear the
    /// [`Bindings`].
    // This is used to preallocate chunks of the flat `data` vector.
    max_batch_size: usize,
    data: Pooled<Vec<Value>>,
    /// Points into `data`. `data[vars[var].. vars[var]+matches]` contains the values for `data`.
    var_offsets: DenseIdMap<Variable, usize>,
}

impl std::ops::Index<Variable> for Bindings {
    type Output = [Value];
    fn index(&self, var: Variable) -> &[Value] {
        self.get(var).unwrap()
    }
}

impl std::fmt::Debug for Bindings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut table = f.debug_map();
        for (var, start) in self.var_offsets.iter() {
            table.entry(&var, &&self.data[*start..*start + self.matches]);
        }
        table.finish()
    }
}

impl Bindings {
    pub(crate) fn new(max_batch_size: usize) -> Self {
        Bindings {
            matches: 0,
            max_batch_size,
            data: Default::default(),
            var_offsets: DenseIdMap::new(),
        }
    }
    fn assert_invariant(&self) {
        #[cfg(debug_assertions)]
        {
            assert!(self.matches <= self.max_batch_size);
            for (var, start) in self.var_offsets.iter() {
                assert!(
                    start + self.matches <= self.data.len(),
                    "Variable {:?} starts at {}, but data only has {} elements",
                    var,
                    start,
                    self.data.len()
                );
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.matches == 0
    }

    pub(crate) fn clear(&mut self) {
        self.matches = 0;
        self.var_offsets.clear();
        self.data.clear();
        self.assert_invariant();
    }

    fn get(&self, var: Variable) -> Option<&[Value]> {
        let start = self.var_offsets.get(var)?;
        Some(&self.data[*start..*start + self.matches])
    }

    fn add_mapping(&mut self, var: Variable, vals: &[Value]) {
        let start = self.data.len();
        self.data.extend_from_slice(vals);
        // We have a flat representation of the data, meaning that writing more than
        // `max_batch_size` values to `var` could overwrite values for a different variable, which
        // would produce some mysterious results that are hard to debug.
        debug_assert!(vals.len() <= self.max_batch_size);
        if vals.len() < self.max_batch_size {
            let target_len = self.data.len() + self.max_batch_size - vals.len();
            self.data.resize(target_len, Value::stale());
        }
        self.var_offsets.insert(var, start);
    }

    pub(crate) fn insert(&mut self, var: Variable, vals: &[Value]) {
        if self.var_offsets.n_ids() == 0 {
            self.matches = vals.len();
        } else {
            assert_eq!(self.matches, vals.len());
        }
        self.add_mapping(var, vals);
        self.assert_invariant();
    }

    /// Push a new set of bindings for the given variables.
    ///
    /// # Safety:
    /// This method assumes that all calls to `push`:
    /// * Have a mapping for every member of `used_vars`.
    /// * Are passed the same `used_vars`.
    ///
    /// It is unsafe to avoid bounds-checking. This method is called extremely frequently and the
    /// overhead of boundschecking is noticeable.
    pub(crate) unsafe fn push(
        &mut self,
        map: &DenseIdMap<Variable, Value>,
        used_vars: &[Variable],
    ) {
        if self.matches != 0 {
            assert!(self.matches < self.max_batch_size);
            #[cfg(debug_assertions)]
            {
                for var in used_vars {
                    assert!(
                        self.var_offsets.get(*var).is_some(),
                        "Variable {:?} not found in bindings {:?}",
                        var,
                        self.var_offsets
                    );
                }
            }
            for var in used_vars {
                let var = var.index();
                // Safe version: this degrades some benchmarks by ~6%
                // let start = self.var_offsets.raw()[var].unwrap();
                // self.data[start + self.matches] = map.raw()[var].unwrap();
                unsafe {
                    let start = self.var_offsets.raw().get_unchecked(var).unwrap_unchecked();
                    *self.data.get_unchecked_mut(start + self.matches) =
                        map.raw().get_unchecked(var).unwrap_unchecked();
                }
            }
        } else {
            for (var, val) in map.iter() {
                self.add_mapping(var, &[*val]);
            }
        }

        self.matches += 1;
        self.assert_invariant();
    }

    /// A method that removes the bindings for the given variable and allows for its values to be
    /// used independently from the [`Bindings`] struct. This is helpful when an operation needs to
    /// mutably borrow the values for one value while reading the values for another.
    ///
    /// To add the values back, use [`Bindings::replace`].
    pub(crate) fn take(&mut self, var: Variable) -> Option<ExtractedBinding> {
        let mut vals: Pooled<Vec<Value>> = with_pool_set(|ps| ps.get());
        vals.extend_from_slice(self.get(var)?);
        let start = self.var_offsets.take(var)?;
        Some(ExtractedBinding {
            var,
            offset: start,
            vals,
        })
    }

    /// Replace a binding extracted with [`Bindings::take`].
    ///
    /// # Panics
    /// This method will panic if the length of the values in `bdg` does not match the current
    /// number of matches in `Bindings`. It may panic if `bdg` was extracted from a different
    /// [`Bindings`] than the one it is being replaced in.
    pub(crate) fn replace(&mut self, bdg: ExtractedBinding) {
        // Replace the binding with the new values.
        let ExtractedBinding {
            var,
            offset,
            mut vals,
        } = bdg;
        assert_eq!(vals.len(), self.matches);
        self.data
            .splice(offset..offset + self.matches, vals.drain(..));
        self.var_offsets.insert(var, offset);
    }
}

/// A binding that has been extracted from a [`Bindings`] struct via the [`Bindings::take`] method.
///
/// This allows for a variable's contents to be read while the [`Bindings`] struct has been
/// borrowed mutably. The contents will not be readable until [`Bindings::replace`] is called.
pub(crate) struct ExtractedBinding {
    var: Variable,
    offset: usize,
    pub(crate) vals: Pooled<Vec<Value>>,
}

#[derive(Clone, Copy)]
struct PredictedEntry {
    hash: u64,
    index: usize,
    table: TableId,
    key_arity: u32,
}

#[derive(Default)]
pub(crate) struct PredictedVals {
    index: HashTable<PredictedEntry>,
    values: Vec<Value>,
}

impl Clear for PredictedVals {
    fn reuse(&self) -> bool {
        self.index.capacity() > 0 || self.values.capacity() > 0
    }
    fn clear(&mut self) {
        self.index.clear();
        self.values.clear();
    }
    fn bytes(&self) -> usize {
        self.index.capacity() * std::mem::size_of::<PredictedEntry>()
            + self.values.capacity() * std::mem::size_of::<Value>()
    }
}

impl PredictedVals {
    fn hash(table: TableId, key: &[Value]) -> u64 {
        let mut hasher = FxHasher::default();
        hasher.write_u32(table.rep());
        hasher.write_usize(key.len());
        for value in key {
            hasher.write_u64(value.rep());
        }
        hasher.finish()
    }

    fn row(&self, entry: PredictedEntry, row_arity: usize) -> &[Value] {
        &self.values[entry.index..entry.index + row_arity]
    }

    fn matches(&self, entry: &PredictedEntry, hash: u64, table: TableId, key: &[Value]) -> bool {
        if entry.hash != hash || entry.table != table || entry.key_arity as usize != key.len() {
            return false;
        }
        self.values[entry.index..entry.index + key.len()] == *key
    }

    pub(crate) fn get_or_insert_with(
        &mut self,
        table: TableId,
        key: &[Value],
        row_arity: usize,
        default: impl FnOnce(&mut Vec<Value>, usize),
    ) -> (&[Value], bool) {
        let hash = Self::hash(table, key);
        if let Some(entry) = self
            .index
            .find(hash, |entry| self.matches(entry, hash, table, key))
            .copied()
        {
            return (self.row(entry, row_arity), false);
        }

        let entry = PredictedEntry {
            hash,
            index: self.values.len(),
            table,
            key_arity: u32::try_from(key.len()).expect("predicted key arity must fit in u32"),
        };
        self.values.reserve(row_arity);
        let row_start = self.values.len();
        self.values.extend_from_slice(key);
        default(&mut self.values, row_start);
        assert_eq!(
            self.values.len() - row_start,
            row_arity,
            "predicted row builder produced the wrong arity"
        );
        self.index.insert_unique(hash, entry, |entry| entry.hash);
        (self.row(entry, row_arity), true)
    }
}

#[derive(Copy, Clone)]
pub(crate) struct DbView<'a> {
    pub(crate) external_context: ExternalContext<'a>,
    pub(crate) table_info: &'a DenseIdMap<TableId, TableInfo>,
    pub(crate) counters: &'a Counters,
    pub(crate) external_funcs: &'a ExternalFunctions,
    pub(crate) bases: &'a BaseValues,
    pub(crate) containers: &'a ContainerValues,
    pub(crate) notification_list: &'a NotificationList<TableId>,
}

/// A borrowed value an embedder can make visible to every [`ExecutionState`]
/// created for one operation, for its [`ExternalFunction`]s to read back with
/// [`ExecutionState::external_context`].
///
/// It is borrowed for exactly the operation that supplied it, so an embedder
/// cannot mutate the state it shared while that operation runs.
///
/// [`ExternalFunction`]: crate::ExternalFunction
pub type ExternalContext<'a> = Option<&'a (dyn Any + Send + Sync)>;

/// A handle on a database that may be in the process of running a rule.
///
/// An ExecutionState grants immutable access to the (much of) the database, and also provides a
/// limited API to mutate database contents.
///
/// A few important notes:
///
/// ## Some tables may be missing
/// Callers external to this crate cannot construct an `ExecutionState` directly. Depending on the
/// context, some tables may not be available. In particular, when running [`crate::Table::merge`]
/// operations, only a table's read-side dependencies are available for reading (sim. for writing).
/// This allows tables that do not need access to one another to be merged in parallel.
///
/// When executing a rule, ExecutionState has access to all tables.
///
/// ## Limited Mutability
/// Callers can only stage insertsions and deletions to tables. These changes are not applied until
/// the next call to `merge` on the underlying table.
///
/// ## Predicted Values
/// ExecutionStates provide a means of synchronizing the results of a pending write across
/// different executions of a rule. This is particularly important in the case where the result of
/// an operation (such as "lookup or insert new id" operatiosn) is a fresh id. A common
/// ExecutionState ensures that future lookups will see the same id (even across calls to
/// [`ExecutionState::clone`]).
pub struct ExecutionState<'a> {
    pub(crate) predicted: PredictedVals,
    pub(crate) db: DbView<'a>,
    counter_reservations: CounterReservations,
    buffers: MutationBuffers<'a>,
    /// Whether any mutations have been staged via this ExecutionState.
    pub(crate) changed: bool,
    /// Atomic flag for early stopping of rule execution.
    /// This flag is shared across all handles (clones) of this ExecutionState.
    stop_match: Arc<AtomicBool>,
}

#[derive(Default)]
struct CounterReservations {
    ranges: DenseIdMap<CounterId, CounterReservation>,
}

impl CounterReservations {
    fn next(&mut self, counters: &Counters, ctr: CounterId) -> usize {
        self.ranges
            .get_or_insert(ctr, || counters.take_reservation(ctr))
            .next()
    }
}

/// Copyable query-side view of an [`ExecutionState`]. Join tasks only need
/// immutable database access and the shared early-stop flag; an owned state is
/// materialized lazily when an action batch actually executes.
#[derive(Copy, Clone)]
pub(crate) struct ExecutionStateSeed<'db, 'state> {
    db: DbView<'db>,
    stop_match: &'state Arc<AtomicBool>,
}

impl<'db> ExecutionStateSeed<'db, '_> {
    pub(crate) fn to_execution_state(self) -> ExecutionState<'db> {
        ExecutionState {
            predicted: Default::default(),
            db: self.db,
            counter_reservations: Default::default(),
            buffers: MutationBuffers::new(self.db.notification_list, Default::default()),
            changed: false,
            stop_match: Arc::clone(self.stop_match),
        }
    }

    pub(crate) fn should_stop(self) -> bool {
        self.stop_match.load(Ordering::Acquire)
    }
}

/// A basic wrapper around an map from table id to a mutation buffer for that table that also
/// tracks if a table has been modified.
struct MutationBuffers<'a> {
    notify_list: &'a NotificationList<TableId>,
    buffers: DenseIdMap<TableId, Box<dyn MutationBuffer>>,
}

impl Clone for MutationBuffers<'_> {
    fn clone(&self) -> Self {
        let mut res = MutationBuffers::new(self.notify_list, Default::default());
        for (id, buf) in self.buffers.iter() {
            res.buffers.insert(id, buf.fresh_handle());
        }
        res
    }
}

impl<'a> MutationBuffers<'a> {
    fn new(
        notify_list: &'a NotificationList<TableId>,
        buffers: DenseIdMap<TableId, Box<dyn MutationBuffer>>,
    ) -> MutationBuffers<'a> {
        MutationBuffers {
            notify_list,
            buffers,
        }
    }
    fn lazy_init(&mut self, table_id: TableId, f: impl FnOnce() -> Box<dyn MutationBuffer>) {
        self.buffers.get_or_insert(table_id, f);
    }
    fn stage_insert(&mut self, table_id: TableId, row: &[Value]) {
        self.buffers[table_id].stage_insert(row);
        self.notify_list.notify(table_id);
    }

    fn stage_remove(&mut self, table_id: TableId, key: &[Value]) {
        self.buffers[table_id].stage_remove(key);
        self.notify_list.notify(table_id);
    }
}

impl Clone for ExecutionState<'_> {
    fn clone(&self) -> Self {
        ExecutionState {
            predicted: Default::default(),
            db: self.db,
            counter_reservations: Default::default(),
            buffers: self.buffers.clone(),
            changed: false,
            stop_match: Arc::clone(&self.stop_match),
        }
    }
}

impl<'a> ExecutionState<'a> {
    pub(crate) fn new(
        db: DbView<'a>,
        buffers: DenseIdMap<TableId, Box<dyn MutationBuffer>>,
    ) -> Self {
        Self::new_with_stop_match(db, buffers, Arc::new(AtomicBool::new(false)))
    }

    pub(crate) fn new_with_stop_match(
        db: DbView<'a>,
        buffers: DenseIdMap<TableId, Box<dyn MutationBuffer>>,
        stop_match: Arc<AtomicBool>,
    ) -> Self {
        ExecutionState {
            predicted: Default::default(),
            db,
            counter_reservations: Default::default(),
            buffers: MutationBuffers::new(db.notification_list, buffers),
            changed: false,
            stop_match,
        }
    }

    /// Borrow the immutable seed used by rule-search tasks. Rule execution
    /// starts from an empty mutation-buffer set; action batches create their own
    /// fresh state from this seed only when they are ready to run.
    pub(crate) fn seed(&self) -> ExecutionStateSeed<'a, '_> {
        debug_assert!(self.buffers.buffers.is_empty());
        ExecutionStateSeed {
            db: self.db,
            stop_match: &self.stop_match,
        }
    }

    /// Stage an insertion of the given row into `table`.
    ///
    /// If you are using `egglog`, consider using `egglog_bridge::TableAction`.
    pub fn stage_insert(&mut self, table: TableId, row: &[Value]) {
        self.buffers
            .lazy_init(table, || self.db.table_info[table].table.new_buffer());
        self.buffers.stage_insert(table, row);
        self.changed = true;
    }

    /// Stage a removal of the given row from `table` if it is present.
    ///
    /// If you are using `egglog`, consider using `egglog_bridge::TableAction`.
    pub fn stage_remove(&mut self, table: TableId, key: &[Value]) {
        self.buffers
            .lazy_init(table, || self.db.table_info[table].table.new_buffer());
        self.buffers.stage_remove(table, key);
        self.changed = true;
    }

    /// Call an external function.
    pub fn call_external_func(
        &mut self,
        func: ExternalFunctionId,
        args: &[Value],
    ) -> Option<Value> {
        self.db.external_funcs[func].invoke(self, args)
    }

    /// The value the caller of this operation supplied as its
    /// [`ExternalContext`], if any.
    pub fn external_context(&self) -> ExternalContext<'a> {
        self.db.external_context
    }

    pub fn inc_counter(&mut self, ctr: CounterId) -> usize {
        self.counter_reservations.next(self.db.counters, ctr)
    }

    pub fn read_counter(&self, ctr: CounterId) -> usize {
        self.db.counters.read(ctr)
    }

    /// Iterate over the identifiers of all tables visible to this execution state.
    pub fn table_ids(&self) -> impl Iterator<Item = TableId> + '_ {
        self.db.table_info.iter().map(|(id, _)| id)
    }

    /// Return the stable identity of `table`, or `None` if it is not visible to
    /// this execution state.
    #[doc(hidden)]
    pub fn table_identity(&self, table: TableId) -> Option<crate::TableIdentity> {
        self.db.table_info.get(table).map(TableInfo::identity)
    }

    /// Get an immutable reference to the table with id `table`.
    /// Dangerous: Reading from a table during action execution may break the semi-naive evaluation
    pub fn get_table(&self, table: TableId) -> &'a WrappedTable {
        &self.db.table_info[table].table
    }

    /// Call `f` on each visible row in `table` whose `col` equals `value`,
    /// with the whole row as a value slice.
    pub fn for_each_matching_col(
        &self,
        table: TableId,
        col: ColumnId,
        value: Value,
        mut f: impl FnMut(&[Value]),
    ) {
        let table_info = &self.db.table_info[table];
        let constraint = Constraint::EqConst { col, val: value };

        // Same order of preference as `Database::process_constraints`, for the
        // one equality this takes: a sort the table already has, else an index
        // on the column if it can be cached, else the constraint applied during
        // the scan.
        let cacheable = !*table_info
            .spec
            .uncacheable_columns
            .get(col)
            .unwrap_or(&false);
        let (subset, slow) = if let Some(subset) = table_info.table.fast_subset(&constraint) {
            (subset, Vec::new())
        } else if cacheable {
            let index = get_column_index_from_tableinfo(table_info, col);
            let subset = match index.get().unwrap().get_subset(&value) {
                Some(subset) => with_pool_set(|ps| subset.to_owned(&ps.get_pool())),
                // No rows hold this key.
                None => Subset::empty(),
            };
            (subset, Vec::new())
        } else {
            (table_info.table.all(), vec![constraint])
        };

        let imp = &table_info.table;
        let cols: SmallVec<[_; 8]> = (0..imp.spec().arity()).map(ColumnId::from_usize).collect();
        let mut cur = Offset::new(0);
        let mut buf = TaggedRowBuffer::new_inline(imp.spec().arity());

        macro_rules! drain_buf {
            ($buf:expr) => {
                for (_, row) in $buf.iter() {
                    f(row);
                }
                $buf.clear();
            };
        }

        while let Some(next) = imp.scan_project(subset.as_ref(), &cols, cur, 1024, &slow, &mut buf)
        {
            drain_buf!(buf);
            cur = next;
        }
        drain_buf!(buf);
    }

    /// Get the human-readable name for a table, if one exists.
    pub fn table_name(&self, table: TableId) -> Option<&'a str> {
        self.db.table_info.get(table).and_then(TableInfo::name)
    }

    pub fn base_values(&self) -> &'a BaseValues {
        self.db.bases
    }

    pub fn container_values(&self) -> &'a ContainerValues {
        self.db.containers
    }

    /// Get the _current_ value for a given key in `table`, or otherwise insert
    /// the unique _next_ value.
    ///
    /// Insertions into tables are not performed immediately, but rules and
    /// merge functions sometimes need to get the result of an insertion. For
    /// such cases, executions keep a cache of "predicted" values for a given
    /// mapping that manage the insertions, etc.
    ///
    /// If you are using `egglog`, consider using `egglog_bridge::TableAction`.
    pub fn predict_val(
        &mut self,
        table: TableId,
        key: &[Value],
        vals: impl ExactSizeIterator<Item = MergeVal>,
    ) -> Pooled<Vec<Value>> {
        if let Some(row) = self.db.table_info[table].table.get_row(key) {
            return row.vals;
        }
        let row_arity = key.len() + vals.len();
        let counters = self.db.counters;
        let counter_reservations = &mut self.counter_reservations;
        let (row, inserted) =
            self.predicted
                .get_or_insert_with(table, key, row_arity, |values, _| {
                    for val in vals {
                        values.push(match val {
                            MergeVal::Counter(ctr) => {
                                Value::from_usize(counter_reservations.next(counters, ctr))
                            }
                            MergeVal::Constant(c) => c,
                        });
                    }
                });
        if inserted {
            self.buffers
                .lazy_init(table, || self.db.table_info[table].table.new_buffer());
            self.buffers.stage_insert(table, row);
            self.changed = true;
        }
        with_pool_set(|ps| {
            let mut result = ps.get::<Vec<Value>>();
            result.extend_from_slice(row);
            result
        })
    }

    /// A variant of [`ExecutionState::predict_val`] that avoids materializing the full row, and
    /// instead only returns the value in the given column.
    pub fn predict_col(
        &mut self,
        table: TableId,
        key: &[Value],
        vals: impl ExactSizeIterator<Item = MergeVal>,
        col: ColumnId,
    ) -> Value {
        if let Some(val) = self.db.table_info[table].table.get_row_column(key, col) {
            return val;
        }
        let row_arity = key.len() + vals.len();
        let counters = self.db.counters;
        let counter_reservations = &mut self.counter_reservations;
        let (row, inserted) =
            self.predicted
                .get_or_insert_with(table, key, row_arity, |values, _| {
                    for val in vals {
                        values.push(match val {
                            MergeVal::Counter(ctr) => {
                                Value::from_usize(counter_reservations.next(counters, ctr))
                            }
                            MergeVal::Constant(c) => c,
                        });
                    }
                });
        if inserted {
            self.buffers
                .lazy_init(table, || self.db.table_info[table].table.new_buffer());
            self.buffers.stage_insert(table, row);
            self.changed = true;
        }
        row[col.index()]
    }

    /// Trigger early stopping by setting the stop_match flag.
    /// This causes rule execution to halt at the next opportunity.
    ///
    /// Uses Release ordering to ensure all prior writes are visible to threads that observe this flag.
    pub fn trigger_early_stop(&self) {
        self.stop_match.store(true, Ordering::Release);
    }

    /// Check if early stopping has been requested.
    ///
    /// Uses Acquire ordering to ensure we see all writes that happened before the flag was set.
    pub fn should_stop(&self) -> bool {
        self.stop_match.load(Ordering::Acquire)
    }
}

impl ExecutionState<'_> {
    /// Returns the number of matches that make it to the end of the instructions
    pub(crate) fn run_instrs(&mut self, instrs: &[Instr], bindings: &mut Bindings) -> usize {
        if bindings.var_offsets.next_id().rep() == 0 {
            // If we have no variables, we want to run the rules once.
            bindings.matches = 1;
        }
        const SCALAR_BATCH_THRESHOLD: usize = 32;
        if bindings.matches <= SCALAR_BATCH_THRESHOLD {
            let n_vars = bindings.var_offsets.next_id().index();
            let mut vars = with_pool_set(|ps| ps.get::<ScalarVars>());
            if vars.0.len() < n_vars {
                vars.0.resize(n_vars, Value::stale());
            }
            let mut total = 0;
            for row in 0..bindings.matches {
                if self.should_stop() {
                    break;
                }
                for (var, &start) in bindings.var_offsets.iter() {
                    vars.0[var.index()] = bindings.data[start + row];
                }
                total += self.run_instrs_scalar(instrs, &mut vars.0);
            }
            return total;
        }

        // Vectorized execution for larger batch sizes
        let mut mask = with_pool_set(|ps| Mask::new(0..bindings.matches, ps));
        for instr in instrs {
            if mask.is_empty() {
                return 0;
            }
            self.run_instr(&mut mask, instr, bindings);
        }
        mask.count_ones()
    }

    /// Execute `instrs` directly against a pre-populated scalar variable slice.
    pub(crate) fn run_instrs_scalar_vars(
        &mut self,
        instrs: &[Instr],
        vars: &mut Vec<Value>,
    ) -> usize {
        self.run_instrs_scalar(instrs, vars)
    }

    /// Zero-allocation scalar action VM for small batches (`matches <= 32`).
    fn run_instrs_scalar(&mut self, instrs: &[Instr], vars: &mut Vec<Value>) -> usize {
        #[inline(always)]
        fn eval_entry(vars: &[Value], entry: QueryEntry) -> Value {
            match entry {
                QueryEntry::Var(v) => vars[v.index()],
                QueryEntry::Const(c) => c,
            }
        }
        #[inline(always)]
        fn set_var(vars: &mut Vec<Value>, dst: Variable, val: Value) {
            let idx = dst.index();
            if idx >= vars.len() {
                vars.resize(idx + 1, Value::stale());
            }
            vars[idx] = val;
        }

        let mut arg_buf: SmallVec<[Value; 8]> = SmallVec::new();
        for inst in instrs {
            match inst {
                Instr::External { func, args, dst } => {
                    arg_buf.clear();
                    for &a in args {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    let Some(res) = self.db.external_funcs[*func].invoke(self, &arg_buf) else {
                        return 0;
                    };
                    set_var(vars, *dst, res);
                }
                Instr::ExternalWithFallback {
                    f1,
                    args1,
                    f2,
                    args2,
                    dst,
                } => {
                    arg_buf.clear();
                    for &a in args1 {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    let res = match self.db.external_funcs[*f1].invoke(self, &arg_buf) {
                        Some(v) => v,
                        None => {
                            arg_buf.clear();
                            for &a in args2 {
                                arg_buf.push(eval_entry(vars, a));
                            }
                            match self.db.external_funcs[*f2].invoke(self, &arg_buf) {
                                Some(v) => v,
                                None => return 0,
                            }
                        }
                    };
                    set_var(vars, *dst, res);
                }
                Instr::Lookup {
                    table,
                    args,
                    dst_col,
                    dst_var,
                } => {
                    arg_buf.clear();
                    for &a in args {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    let Some(val) = self.db.table_info[*table]
                        .table
                        .get_row_column(&arg_buf, *dst_col)
                    else {
                        return 0;
                    };
                    set_var(vars, *dst_var, val);
                }
                Instr::LookupWithDefault {
                    table,
                    args,
                    dst_col,
                    dst_var,
                    default,
                } => {
                    arg_buf.clear();
                    for &a in args {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    let val = self.db.table_info[*table]
                        .table
                        .get_row_column(&arg_buf, *dst_col)
                        .unwrap_or_else(|| eval_entry(vars, *default));
                    set_var(vars, *dst_var, val);
                }
                Instr::LookupWithFallback {
                    table,
                    table_key,
                    func,
                    func_args,
                    dst_col,
                    dst_var,
                } => {
                    arg_buf.clear();
                    for &a in table_key {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    let val = match self.db.table_info[*table]
                        .table
                        .get_row_column(&arg_buf, *dst_col)
                    {
                        Some(v) => v,
                        None => {
                            arg_buf.clear();
                            for &a in func_args {
                                arg_buf.push(eval_entry(vars, a));
                            }
                            match self.db.external_funcs[*func].invoke(self, &arg_buf) {
                                Some(v) => v,
                                None => return 0,
                            }
                        }
                    };
                    set_var(vars, *dst_var, val);
                }
                Instr::LookupOrInsertDefault {
                    table: table_id,
                    args,
                    default,
                    dst_col,
                    dst_var,
                } => {
                    arg_buf.clear();
                    for &a in args {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    if let Some(val) = self.db.table_info[*table_id]
                        .table
                        .get_row_column(&arg_buf, *dst_col)
                    {
                        set_var(vars, *dst_var, val);
                        continue;
                    }
                    self.buffers.lazy_init(*table_id, || {
                        self.db.table_info[*table_id].table.new_buffer()
                    });
                    let buffers = &mut self.buffers;
                    let ctrs = self.db.counters;
                    let counter_reservations = &mut self.counter_reservations;
                    let row_arity = arg_buf.len() + default.len();
                    let (row, inserted) = self.predicted.get_or_insert_with(
                        *table_id,
                        &arg_buf,
                        row_arity,
                        |values, row_start| {
                            for val in default {
                                let val = match *val {
                                    WriteVal::QueryEntry(qe) => eval_entry(vars, qe),
                                    WriteVal::IncCounter(ctr) => {
                                        Value::from_usize(counter_reservations.next(ctrs, ctr))
                                    }
                                    WriteVal::CurrentVal(ix) => values[row_start + ix],
                                };
                                values.push(val);
                            }
                        },
                    );
                    if inserted {
                        buffers.stage_insert(*table_id, row);
                        self.changed = true;
                    }
                    let out_val = row[dst_col.index()];
                    set_var(vars, *dst_var, out_val);
                }
                Instr::Insert { table, vals } => {
                    arg_buf.clear();
                    for &a in vals {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    self.stage_insert(*table, &arg_buf);
                }
                Instr::InsertIfEq { table, l, r, vals } => {
                    if eval_entry(vars, *l) == eval_entry(vars, *r) {
                        arg_buf.clear();
                        for &a in vals {
                            arg_buf.push(eval_entry(vars, a));
                        }
                        self.stage_insert(*table, &arg_buf);
                    }
                }
                Instr::Remove { table, args } => {
                    arg_buf.clear();
                    for &a in args {
                        arg_buf.push(eval_entry(vars, a));
                    }
                    self.stage_remove(*table, &arg_buf);
                }
                Instr::AssertEq(l, r) => {
                    if eval_entry(vars, *l) != eval_entry(vars, *r) {
                        return 0;
                    }
                }
                Instr::AssertNe(l, r) => {
                    if eval_entry(vars, *l) == eval_entry(vars, *r) {
                        return 0;
                    }
                }
                Instr::AssertAnyNe { ops, divider } => {
                    let any_ne = ops[0..*divider]
                        .iter()
                        .zip(&ops[*divider..])
                        .any(|(&l, &r)| eval_entry(vars, l) != eval_entry(vars, r));
                    if !any_ne {
                        return 0;
                    }
                }
                Instr::ReadCounter { counter, dst } => {
                    let ctr_val = Value::from_usize(self.read_counter(*counter));
                    set_var(vars, *dst, ctr_val);
                }
                Instr::Branch {
                    cond,
                    then_instrs,
                    else_instrs,
                } => {
                    let branch_instrs = if eval_entry(vars, *cond).rep() != 0 {
                        then_instrs
                    } else {
                        else_instrs
                    };
                    if !branch_instrs.is_empty()
                        && self.run_instrs_scalar(branch_instrs, vars) == 0
                    {
                        return 0;
                    }
                }
                Instr::Switch {
                    scrutinee,
                    min_key,
                    jump_table,
                    sparse_cases,
                    arms,
                    default_instrs,
                } => {
                    let sval = eval_entry(vars, *scrutinee);
                    let target = resolve_switch_arm(sval, *min_key, jump_table, sparse_cases);
                    let branch_instrs = match target {
                        Some(idx) => &arms[idx as usize],
                        None => default_instrs,
                    };
                    if !branch_instrs.is_empty()
                        && self.run_instrs_scalar(branch_instrs, vars) == 0
                    {
                        return 0;
                    }
                }
                Instr::PrimOp {
                    op,
                    args,
                    arity,
                    dst,
                    func,
                    on_fail,
                } => {
                    let n = *arity as usize;
                    let a = eval_entry(vars, args[0]);
                    let b = if n >= 2 {
                        eval_entry(vars, args[1])
                    } else {
                        Value::stale()
                    };
                    let c = if n >= 3 {
                        eval_entry(vars, args[2])
                    } else {
                        Value::stale()
                    };
                    let res = match eval_builtin_prim_scalar(*op, a, b, c) {
                        Some(v) => v,
                        None => {
                            let evaled = [a, b, c];
                            match self.db.external_funcs[*func].invoke(self, &evaled[..n]) {
                                Some(v) => v,
                                None => match on_fail {
                                    Some(f2) => match self.db.external_funcs[*f2].invoke(self, &[])
                                    {
                                        Some(v) => v,
                                        None => return 0,
                                    },
                                    None => return 0,
                                },
                            }
                        }
                    };
                    set_var(vars, *dst, res);
                }
            }
        }
        1
    }
    fn run_instr(&mut self, mask: &mut Mask, inst: &Instr, bindings: &mut Bindings) {
        fn assert_impl(
            bindings: &mut Bindings,
            mask: &mut Mask,
            l: &QueryEntry,
            r: &QueryEntry,
            op: impl Fn(Value, Value) -> bool,
        ) {
            match (l, r) {
                (QueryEntry::Var(v1), QueryEntry::Var(v2)) => {
                    mask.iter(&bindings[*v1])
                        .zip(&bindings[*v2])
                        .retain(|(v1, v2)| op(*v1, *v2));
                }
                (QueryEntry::Var(v), QueryEntry::Const(c))
                | (QueryEntry::Const(c), QueryEntry::Var(v)) => {
                    mask.iter(&bindings[*v]).retain(|v| op(*v, *c));
                }
                (QueryEntry::Const(c1), QueryEntry::Const(c2)) => {
                    if !op(*c1, *c2) {
                        mask.clear();
                    }
                }
            }
        }

        match inst {
            Instr::LookupOrInsertDefault {
                table: table_id,
                args,
                default,
                dst_col,
                dst_var,
            } => {
                self.buffers.lazy_init(*table_id, || {
                    self.db.table_info[*table_id].table.new_buffer()
                });
                let table = &self.db.table_info[*table_id].table;
                // Do two passes over the current vector. First, do a round of lookups. Then, for
                // any offsets where the lookup failed, insert the default value.
                let mut mask_copy = mask.clone();
                table.lookup_row_vectorized(&mut mask_copy, bindings, args, *dst_col, *dst_var);
                mask_copy.symmetric_difference(mask);
                if mask_copy.is_empty() {
                    return;
                }
                let mut out = bindings.take(*dst_var).unwrap();
                for_each_binding_with_mask!(mask_copy, args.as_slice(), bindings, |iter| {
                    iter.assign_vec(&mut out.vals, |offset, key| {
                        // First, check if the entry is already in the table:
                        // if let Some(row) = table.get_row_column(&key, *dst_col) {
                        //     return row;
                        // }
                        // If not, insert the default value.
                        //
                        // We avoid doing this more than once by using the
                        // `predicted` map.
                        let buffers = &mut self.buffers;
                        // Bind some mutable references because the closure passed
                        // to or_insert_with is `move`.
                        let ctrs = self.db.counters;
                        let counter_reservations = &mut self.counter_reservations;
                        let bindings = &bindings;
                        let row_arity = key.as_slice().len() + default.len();
                        let (row, inserted) = self.predicted.get_or_insert_with(
                            *table_id,
                            key.as_slice(),
                            row_arity,
                            |values, row_start| {
                                // Extend the key with the default values.
                                for val in default {
                                    let val = match val {
                                        WriteVal::QueryEntry(QueryEntry::Const(c)) => *c,
                                        WriteVal::QueryEntry(QueryEntry::Var(v)) => {
                                            bindings[*v][offset]
                                        }
                                        WriteVal::IncCounter(ctr) => {
                                            Value::from_usize(counter_reservations.next(ctrs, *ctr))
                                        }
                                        WriteVal::CurrentVal(ix) => values[row_start + *ix],
                                    };
                                    values.push(val)
                                }
                            },
                        );
                        if inserted {
                            buffers.stage_insert(*table_id, row);
                            self.changed = true;
                        }
                        row[dst_col.index()]
                    });
                });
                bindings.replace(out);
            }
            Instr::LookupWithDefault {
                table,
                args,
                dst_col,
                dst_var,
                default,
            } => {
                let table = &self.db.table_info[*table].table;
                table.lookup_with_default_vectorized(
                    mask, bindings, args, *dst_col, *default, *dst_var,
                );
            }
            Instr::Lookup {
                table,
                args,
                dst_col,
                dst_var,
            } => {
                let table = &self.db.table_info[*table].table;
                table.lookup_row_vectorized(mask, bindings, args, *dst_col, *dst_var);
            }

            Instr::LookupWithFallback {
                table: table_id,
                table_key,
                func,
                func_args,
                dst_col,
                dst_var,
            } => {
                let table = &self.db.table_info[*table_id].table;
                let mut lookup_result = mask.clone();
                table.lookup_row_vectorized(
                    &mut lookup_result,
                    bindings,
                    table_key,
                    *dst_col,
                    *dst_var,
                );
                let mut to_call_func = lookup_result.clone();
                to_call_func.symmetric_difference(mask);
                if to_call_func.is_empty() {
                    return;
                }

                // Call the given external function on all entries where the lookup failed.
                invoke_batch_assign(
                    self.db.external_funcs[*func].as_ref(),
                    self,
                    &mut to_call_func,
                    bindings,
                    func_args,
                    *dst_var,
                );
                // The new mask should be the lanes where the lookup succeeded or where `func`
                // succeeded.
                lookup_result.union(&to_call_func);
                *mask = lookup_result;
            }
            Instr::Insert { table, vals } => {
                for_each_binding_with_mask!(mask, vals.as_slice(), bindings, |iter| {
                    iter.for_each(|vals| {
                        self.stage_insert(*table, vals.as_slice());
                    })
                });
            }
            Instr::InsertIfEq { table, l, r, vals } => match (l, r) {
                (QueryEntry::Var(v1), QueryEntry::Var(v2)) => {
                    for_each_binding_with_mask!(mask, vals.as_slice(), bindings, |iter| {
                        iter.zip(&bindings[*v1])
                            .zip(&bindings[*v2])
                            .for_each(|((vals, v1), v2)| {
                                if v1 == v2 {
                                    self.stage_insert(*table, &vals);
                                }
                            })
                    })
                }
                (QueryEntry::Var(v), QueryEntry::Const(c))
                | (QueryEntry::Const(c), QueryEntry::Var(v)) => {
                    for_each_binding_with_mask!(mask, vals.as_slice(), bindings, |iter| {
                        iter.zip(&bindings[*v]).for_each(|(vals, cond)| {
                            if cond == c {
                                self.stage_insert(*table, &vals);
                            }
                        })
                    })
                }
                (QueryEntry::Const(c1), QueryEntry::Const(c2)) => {
                    if c1 == c2 {
                        for_each_binding_with_mask!(mask, vals.as_slice(), bindings, |iter| iter
                            .for_each(|vals| {
                                self.stage_insert(*table, &vals);
                            }))
                    }
                }
            },
            Instr::Remove { table, args } => {
                for_each_binding_with_mask!(mask, args.as_slice(), bindings, |iter| {
                    iter.for_each(|args| {
                        self.stage_remove(*table, args.as_slice());
                    })
                });
            }
            Instr::External { func, args, dst } => {
                invoke_batch(
                    self.db.external_funcs[*func].as_ref(),
                    self,
                    mask,
                    bindings,
                    args,
                    *dst,
                );
            }
            Instr::ExternalWithFallback {
                f1,
                args1,
                f2,
                args2,
                dst,
            } => {
                let mut f1_result = mask.clone();
                invoke_batch(
                    self.db.external_funcs[*f1].as_ref(),
                    self,
                    &mut f1_result,
                    bindings,
                    args1,
                    *dst,
                );
                let mut to_call_f2 = f1_result.clone();
                to_call_f2.symmetric_difference(mask);
                if to_call_f2.is_empty() {
                    return;
                }
                // Call the given external function on all entries where the first call failed.
                invoke_batch_assign(
                    self.db.external_funcs[*f2].as_ref(),
                    self,
                    &mut to_call_f2,
                    bindings,
                    args2,
                    *dst,
                );
                // The new mask should be the lanes where either `f1` or `f2` succeeded.
                f1_result.union(&to_call_f2);
                *mask = f1_result;
            }
            Instr::AssertAnyNe { ops, divider } => {
                for_each_binding_with_mask!(mask, ops.as_slice(), bindings, |iter| {
                    iter.retain(|vals| {
                        vals[0..*divider]
                            .iter()
                            .zip(&vals[*divider..])
                            .any(|(l, r)| l != r)
                    })
                })
            }
            Instr::AssertEq(l, r) => assert_impl(bindings, mask, l, r, |l, r| l == r),
            Instr::AssertNe(l, r) => assert_impl(bindings, mask, l, r, |l, r| l != r),
            Instr::ReadCounter { counter, dst } => {
                let mut vals = with_pool_set(|ps| ps.get::<Vec<Value>>());
                let ctr_val = Value::from_usize(self.read_counter(*counter));
                vals.resize(bindings.matches, ctr_val);
                bindings.insert(*dst, &vals);
            }
            Instr::Branch {
                cond,
                then_instrs,
                else_instrs,
            } => match cond {
                QueryEntry::Const(c) => {
                    let branch_instrs = if c.rep() != 0 {
                        then_instrs
                    } else {
                        else_instrs
                    };
                    for sub in branch_instrs {
                        if mask.is_empty() {
                            break;
                        }
                        self.run_instr(mask, sub, bindings);
                    }
                }
                QueryEntry::Var(v) => {
                    let mut then_mask = mask.clone();
                    then_mask.iter(&bindings[*v]).retain(|val| val.rep() != 0);
                    let mut else_mask = then_mask.clone();
                    else_mask.symmetric_difference(mask);
                    if !then_mask.is_empty() {
                        for sub in then_instrs {
                            if then_mask.is_empty() {
                                break;
                            }
                            self.run_instr(&mut then_mask, sub, bindings);
                        }
                    }
                    if self.should_stop() {
                        // Do not run skipped `else_mask` rows or let them leak into
                        // post-branch instructions, while keeping surviving `then_mask`
                        // rows so non-failing early-stop match counts stay exact.
                        *mask = then_mask;
                        return;
                    }
                    if !else_mask.is_empty() {
                        for sub in else_instrs {
                            if else_mask.is_empty() {
                                break;
                            }
                            self.run_instr(&mut else_mask, sub, bindings);
                        }
                    }
                    then_mask.union(&else_mask);
                    *mask = then_mask;
                }
            },
            Instr::Switch {
                scrutinee,
                min_key,
                jump_table,
                sparse_cases,
                arms,
                default_instrs,
            } => match scrutinee {
                QueryEntry::Const(c) => {
                    let branch_instrs =
                        match resolve_switch_arm(*c, *min_key, jump_table, sparse_cases) {
                            Some(idx) => &arms[idx as usize],
                            None => default_instrs,
                        };
                    for sub in branch_instrs {
                        if mask.is_empty() {
                            break;
                        }
                        self.run_instr(mask, sub, bindings);
                    }
                }
                QueryEntry::Var(v) => {
                    let mask_len = mask.len();
                    let mut arm_masks: Vec<Option<Mask>> = (0..arms.len()).map(|_| None).collect();
                    let mut default_mask: Option<Mask> = None;
                    {
                        let vals = &bindings[*v];
                        for row in mask.ones() {
                            match resolve_switch_arm(vals[row], *min_key, jump_table, sparse_cases)
                            {
                                Some(idx) => {
                                    let m = arm_masks[idx as usize].get_or_insert_with(|| {
                                        with_pool_set(|ps| Mask::empty(mask_len, ps))
                                    });
                                    m.set_bit(row);
                                }
                                None => {
                                    let m = default_mask.get_or_insert_with(|| {
                                        with_pool_set(|ps| Mask::empty(mask_len, ps))
                                    });
                                    m.set_bit(row);
                                }
                            }
                        }
                    }
                    let mut out_mask = with_pool_set(|ps| Mask::empty(mask_len, ps));
                    for (idx, arm_mask_opt) in arm_masks.into_iter().enumerate() {
                        if let Some(mut am) = arm_mask_opt {
                            if !am.is_empty() {
                                for sub in &arms[idx] {
                                    if am.is_empty() {
                                        break;
                                    }
                                    self.run_instr(&mut am, sub, bindings);
                                }
                                out_mask.union(&am);
                                if self.should_stop() {
                                    *mask = out_mask;
                                    return;
                                }
                            }
                        }
                    }
                    if let Some(mut dm) = default_mask {
                        if !dm.is_empty() {
                            for sub in default_instrs {
                                if dm.is_empty() {
                                    break;
                                }
                                self.run_instr(&mut dm, sub, bindings);
                            }
                            out_mask.union(&dm);
                        }
                    }
                    *mask = out_mask;
                }
            },
            Instr::PrimOp {
                args,
                arity,
                dst,
                func,
                on_fail,
                ..
            } => {
                let arg_slice = &args[..*arity as usize];
                match on_fail {
                    None => {
                        invoke_batch(
                            self.db.external_funcs[*func].as_ref(),
                            self,
                            mask,
                            bindings,
                            arg_slice,
                            *dst,
                        );
                    }
                    Some(f2) => {
                        let mut f1_result = mask.clone();
                        invoke_batch(
                            self.db.external_funcs[*func].as_ref(),
                            self,
                            &mut f1_result,
                            bindings,
                            arg_slice,
                            *dst,
                        );
                        let mut to_call_f2 = f1_result.clone();
                        to_call_f2.symmetric_difference(mask);
                        if to_call_f2.is_empty() {
                            return;
                        }
                        invoke_batch_assign(
                            self.db.external_funcs[*f2].as_ref(),
                            self,
                            &mut to_call_f2,
                            bindings,
                            &[],
                            *dst,
                        );
                        f1_result.union(&to_call_f2);
                        *mask = f1_result;
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Instr {
    /// Look up the value of the given table, inserting a new entry with a
    /// default value if it is not there.
    LookupOrInsertDefault {
        table: TableId,
        args: Vec<QueryEntry>,
        default: Vec<WriteVal>,
        dst_col: ColumnId,
        dst_var: Variable,
    },

    /// Look up the value of the given table; if the value is not there, use the
    /// given default.
    LookupWithDefault {
        table: TableId,
        args: Vec<QueryEntry>,
        dst_col: ColumnId,
        dst_var: Variable,
        default: QueryEntry,
    },

    /// Look up a value of the given table, halting execution if it is not
    /// there.
    Lookup {
        table: TableId,
        args: Vec<QueryEntry>,
        dst_col: ColumnId,
        dst_var: Variable,
    },

    /// Look up the given key in the table: if the value is not present in the given table, then
    /// call the given external function with the given arguments. If the external function returns
    /// a value, that value is returned in the given `dst_var`. If the lookup fails and the
    /// external function does not return a value, then execution is halted.
    LookupWithFallback {
        table: TableId,
        table_key: Vec<QueryEntry>,
        func: ExternalFunctionId,
        func_args: Vec<QueryEntry>,
        dst_col: ColumnId,
        dst_var: Variable,
    },

    /// Insert the given return value value with the provided arguments into the
    /// table.
    Insert {
        table: TableId,
        vals: Vec<QueryEntry>,
    },

    /// Insert `vals` into `table` if `l` and `r` are equal.
    InsertIfEq {
        table: TableId,
        l: QueryEntry,
        r: QueryEntry,
        vals: Vec<QueryEntry>,
    },

    /// Remove the entry corresponding to `args` in `func`.
    Remove {
        table: TableId,
        args: Vec<QueryEntry>,
    },

    /// Bind the result of the external function to a variable.
    External {
        func: ExternalFunctionId,
        args: Vec<QueryEntry>,
        dst: Variable,
    },

    /// Bind the result of the external function to a variable. If the first external function
    /// fails, then use the second external function. If both fail, execution is haulted, (as in a
    /// single failure of `External`).
    ExternalWithFallback {
        f1: ExternalFunctionId,
        args1: Vec<QueryEntry>,
        f2: ExternalFunctionId,
        args2: Vec<QueryEntry>,
        dst: Variable,
    },

    /// Continue execution iff the two variables are equal.
    AssertEq(QueryEntry, QueryEntry),

    /// Continue execution iff the two variables are not equal.
    AssertNe(QueryEntry, QueryEntry),

    /// For the two slices: ops[0..divider] and ops[divider..], continue
    /// execution iff there is one pair of values at the same offset that are
    /// not equal.
    AssertAnyNe {
        ops: Vec<QueryEntry>,
        divider: usize,
    },

    /// Read the value of a counter and write it to the given variable.
    ReadCounter {
        /// The counter to broadcast.
        counter: CounterId,
        /// The variable to write the value to.
        dst: Variable,
    },

    /// Short-circuiting conditional branch on a boolean `QueryEntry` (`rep() != 0`).
    Branch {
        cond: QueryEntry,
        then_instrs: Vec<Instr>,
        else_instrs: Vec<Instr>,
    },

    /// Multi-way O(1) dispatch on an `i64` `QueryEntry`.
    /// When all case keys are unboxed `i64`s spanning `<= 256`, `jump_table` maps
    /// `(key - min_key)` directly to an arm index; otherwise `sparse_cases` is searched.
    Switch {
        scrutinee: QueryEntry,
        min_key: i64,
        jump_table: Vec<Option<u32>>,
        sparse_cases: Vec<(Value, u32)>,
        arms: Vec<Vec<Instr>>,
        default_instrs: Vec<Instr>,
    },

    /// Fast inline scalar execution for built-in `i64`/`bool` primitives, with
    /// exact fallback to `func` (and optional `on_fail` zero-arg fallback/panic).
    PrimOp {
        op: BuiltinPrimOp,
        args: [QueryEntry; 3],
        arity: u8,
        dst: Variable,
        func: ExternalFunctionId,
        on_fail: Option<ExternalFunctionId>,
    },
}
