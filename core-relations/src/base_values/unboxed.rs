//! Special handling for small integer types to avoid lookups in an [`InternTable`].
//!
//!
//! [`InternTable`]: crate::common::InternTable

use crate::numeric_id::NumericId;

use crate::Value;

use super::BaseValue;

/// For small unsigned base types we store them zero-extended directly in `Value`.
macro_rules! impl_small_unsigned_base_value {
    ($ty:ty) => {
        impl BaseValue for $ty {
            const MAY_UNBOX: bool = true;
            #[inline]
            fn try_unbox(val: Value) -> Option<Self> {
                Some(val.rep() as $ty)
            }
            #[inline]
            fn try_box(&self) -> Option<Value> {
                Some(Value::new(*self as u64))
            }
        }
    };
    ($ty:ty, $($rest:ty),+) => {
        impl_small_unsigned_base_value!($ty);
        impl_small_unsigned_base_value!($($rest),+);
    };
}

/// For small signed base types we cast via their same-width unsigned type before
/// zero-extending into `Value`, ensuring the top bits remain 0 (never colliding
/// with `Value::stale()`).
macro_rules! impl_small_signed_base_value {
    ($ty:ty, $uty:ty) => {
        impl BaseValue for $ty {
            const MAY_UNBOX: bool = true;
            #[inline]
            fn try_unbox(val: Value) -> Option<Self> {
                Some((val.rep() as $uty) as $ty)
            }
            #[inline]
            fn try_box(&self) -> Option<Value> {
                Some(Value::new((*self as $uty) as u64))
            }
        }
    };
}

impl_small_unsigned_base_value!(u8, u16, u32);
impl_small_signed_base_value!(i8, u8);
impl_small_signed_base_value!(i16, u16);
impl_small_signed_base_value!(i32, u32);

impl BaseValue for bool {
    const MAY_UNBOX: bool = true;
    /// see [`bool::try_box`]
    fn try_unbox(val: Value) -> Option<Self> {
        Some(val.rep() != 0)
    }
    /// To optimize storage, we map [`Value`] 1 to true and 0 to false in the implementation.
    /// As an example, the `subsumed` column of a table has type bool.
    ///
    /// ```rust
    /// use egglog_core_relations::BaseValue;
    /// let true_value = true.try_box().unwrap();
    /// let false_value = false.try_box().unwrap();
    /// assert_eq!(bool::try_unbox(true_value).unwrap(), true);
    /// assert_eq!(bool::try_unbox(false_value).unwrap(), false);
    /// ```
    fn try_box(&self) -> Option<Value> {
        Some(Value::new(if *self { 1 } else { 0 }))
    }
}

impl BaseValue for () {
    const MAY_UNBOX: bool = true;
    /// To optimize storage, we map [`Value`] 0 to unit type.
    ///
    /// ```rust
    /// use egglog_core_relations::BaseValue;
    /// let unit_value = ().try_box().unwrap();
    /// assert_eq!(<()>::try_unbox(unit_value).unwrap(), ());
    /// ```
    fn try_unbox(_val: Value) -> Option<Self> {
        Some(())
    }
    fn try_box(&self) -> Option<Value> {
        Some(Value::new(0))
    }
}

const VAL_BITS: u32 = std::mem::size_of::<Value>() as u32 * 8;
const VAL_MASK: u64 = 1u64 << (VAL_BITS - 1);

macro_rules! impl_unsigned_medium_base_value {
    ($ty:ty) => {
        impl BaseValue for $ty {
            const MAY_UNBOX: bool = true;
            #[inline]
            fn try_box(&self) -> Option<Value> {
                let raw = *self as u64;
                if raw & (VAL_MASK - 1) == raw {
                    Some(Value::new(raw))
                } else {
                    None
                }
            }
            #[inline]
            fn try_unbox(val: Value) -> Option<Self> {
                let rep = val.rep();
                if rep & VAL_MASK == 0 {
                    Some(rep as $ty)
                } else {
                    None
                }
            }
        }
    };
    ($ty:ty, $($rest:ty),+) => {
        impl_unsigned_medium_base_value!($ty);
        impl_unsigned_medium_base_value!($($rest),+);
    };
}

macro_rules! impl_signed_medium_base_value {
    ($ty:ty) => {
        impl BaseValue for $ty {
            const MAY_UNBOX: bool = true;
            #[inline]
            fn try_box(&self) -> Option<Value> {
                // Signed 63-bit two's complement unboxed range: [-2^62, 2^62 - 1].
                let v = *self as i64;
                if ((v << 1) >> 1) == v {
                    Some(Value::new((v as u64) & (VAL_MASK - 1)))
                } else {
                    None
                }
            }
            #[inline]
            fn try_unbox(val: Value) -> Option<Self> {
                let rep = val.rep();
                if rep & VAL_MASK == 0 {
                    // Sign-extend bit 62 to bit 63.
                    Some((((rep << 1) as i64) >> 1) as $ty)
                } else {
                    None
                }
            }
        }
    };
    ($ty:ty, $($rest:ty),+) => {
        impl_signed_medium_base_value!($ty);
        impl_signed_medium_base_value!($($rest),+);
    };
}

impl_unsigned_medium_base_value!(u64, usize);
impl_signed_medium_base_value!(i64, isize);
