use super::*;

/// Signed 64-bit integers supporting these primitives:
/// - Arithmetic: `+`, `-`, `*`, `/`, `%`
/// - Bitwise: `&`, `|`, `^`, `<<`, `>>`, `not-i64`
/// - Fallible comparisons: `<`, `>`, `<=`, `>=`
/// - Boolean comparisons: `bool-=`, `bool-<`, `bool->`, `bool-<=`, `bool->=`
/// - Other: `min`, `max`, `to-f64`, `to-string`, `log2`
///
/// Note: fallible comparisons are used at the top-level of a query.
/// For example, this rule will only match if `a` is less than `b`.
/// ```text
/// (rule (... (< a b)) (...))
/// ```
/// On the other hand, boolean comparisons will always match, and so
/// make sense to use inside expressions.
#[derive(Debug)]
pub struct I64Sort;

impl BaseSort for I64Sort {
    type Base = i64;

    fn name(&self) -> &str {
        "i64"
    }

    #[rustfmt::skip]
    fn register_primitives(&self, eg: &mut EGraph) {
        add_literal_prim!(eg, "+" = |a: i64, b: i64| -?> i64 { a.checked_add(b) });
        eg.register_builtin_prim_op("+", egglog_bridge::BuiltinPrimOp::AddI64);
        add_literal_prim!(eg, "-" = |a: i64, b: i64| -?> i64 { a.checked_sub(b) });
        eg.register_builtin_prim_op("-", egglog_bridge::BuiltinPrimOp::SubI64);
        add_literal_prim!(eg, "*" = |a: i64, b: i64| -?> i64 { a.checked_mul(b) });
        eg.register_builtin_prim_op("*", egglog_bridge::BuiltinPrimOp::MulI64);
        add_literal_prim!(eg, "/" = |a: i64, b: i64| -?> i64 { a.checked_div(b) });
        eg.register_builtin_prim_op("/", egglog_bridge::BuiltinPrimOp::DivI64);
        add_literal_prim!(eg, "%" = |a: i64, b: i64| -?> i64 { a.checked_rem(b) });
        eg.register_builtin_prim_op("%", egglog_bridge::BuiltinPrimOp::RemI64);

        add_literal_prim!(eg, "&" = |a: i64, b: i64| -> i64 { a & b });
        eg.register_builtin_prim_op("&", egglog_bridge::BuiltinPrimOp::BitAndI64);
        add_literal_prim!(eg, "|" = |a: i64, b: i64| -> i64 { a | b });
        eg.register_builtin_prim_op("|", egglog_bridge::BuiltinPrimOp::BitOrI64);
        add_literal_prim!(eg, "^" = |a: i64, b: i64| -> i64 { a ^ b });
        eg.register_builtin_prim_op("^", egglog_bridge::BuiltinPrimOp::BitXorI64);
        add_literal_prim!(eg, "<<" = |a: i64, b: i64| -?> i64 { b.try_into().ok().and_then(|b| a.checked_shl(b)) });
        eg.register_builtin_prim_op("<<", egglog_bridge::BuiltinPrimOp::ShlI64);
        add_literal_prim!(eg, ">>" = |a: i64, b: i64| -?> i64 { b.try_into().ok().and_then(|b| a.checked_shr(b)) });
        eg.register_builtin_prim_op(">>", egglog_bridge::BuiltinPrimOp::ShrI64);
        add_literal_prim!(eg, "not-i64" = |a: i64| -> i64 { !a });
        eg.register_builtin_prim_op("not-i64", egglog_bridge::BuiltinPrimOp::NotI64);

        add_literal_prim!(eg, "log2" = |a: i64| -?> i64 { a.checked_ilog2().map(|x| x as i64) });

        add_literal_prim!(eg, "abs" = |a: i64| -?> i64 { a.checked_abs() });

        add_literal_prim!(eg, "<" = |a: i64, b: i64| -?> () { (a < b).then_some(()) });
        add_literal_prim!(eg, ">" = |a: i64, b: i64| -?> () { (a > b).then_some(()) });
        add_literal_prim!(eg, "<=" = |a: i64, b: i64| -?> () { (a <= b).then_some(()) });
        add_literal_prim!(eg, ">=" = |a: i64, b: i64| -?> () { (a >= b).then_some(()) });

        add_literal_prim!(eg, "bool-=" = |a: i64, b: i64| -> bool { a == b });
        eg.register_builtin_prim_op("bool-=", egglog_bridge::BuiltinPrimOp::EqI64);
        add_literal_prim!(eg, "bool-<" = |a: i64, b: i64| -> bool { a < b });
        eg.register_builtin_prim_op("bool-<", egglog_bridge::BuiltinPrimOp::LtI64);
        add_literal_prim!(eg, "bool->" = |a: i64, b: i64| -> bool { a > b });
        eg.register_builtin_prim_op("bool->", egglog_bridge::BuiltinPrimOp::GtI64);
        add_literal_prim!(eg, "bool-<=" = |a: i64, b: i64| -> bool { a <= b });
        eg.register_builtin_prim_op("bool-<=", egglog_bridge::BuiltinPrimOp::LeI64);
        add_literal_prim!(eg, "bool->=" = |a: i64, b: i64| -> bool { a >= b });
        eg.register_builtin_prim_op("bool->=", egglog_bridge::BuiltinPrimOp::GeI64);

        add_literal_prim!(eg, "min" = |a: i64, b: i64| -> i64 { a.min(b) });
        add_literal_prim!(eg, "max" = |a: i64, b: i64| -> i64 { a.max(b) });
        add_literal_prim!(eg, "if-i64" = |c: bool, t: i64, f: i64| -> i64 { if c { t } else { f } });
        eg.register_builtin_prim_op("if-i64", egglog_bridge::BuiltinPrimOp::IfI64);

        add_literal_prim!(eg, "to-string" = |a: i64| -> S { S::new(a.to_string()) });

        // Must be in the i64 sort register function because
        // the string sort is registered before the i64 sort.
        add_literal_prim!(eg, "count-matches" = |a: S, b: S| -> i64 {
            a.as_str().matches(b.as_str()).count() as i64
        });
    }

    fn reconstruct_termdag(
        &self,
        base_values: &BaseValues,
        value: Value,
        termdag: &mut TermDag,
    ) -> TermId {
        let i = base_values.unwrap::<i64>(value);

        termdag.lit(Literal::Int(i))
    }
}
