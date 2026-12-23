//! Cypher's own temporal constructors (`cypher-temporal`).

use super::super::temporal::{Kind, cypher};
use super::{BuiltinFunction, ExpressionPredicate, FilterExpression};
use crate::execution::DataChunk;
use grafeo_common::types::Value;

impl ExpressionPredicate {
    pub(super) fn eval_cypher_temporal_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::OpenCypherDate
            | BuiltinFunction::OpenCypherLocalTime
            | BuiltinFunction::OpenCypherTime
            | BuiltinFunction::OpenCypherLocalDatetime
            | BuiltinFunction::OpenCypherDatetime => {
                let kind = match function {
                    BuiltinFunction::OpenCypherDate => Kind::Date,
                    BuiltinFunction::OpenCypherLocalTime => Kind::LocalTime,
                    BuiltinFunction::OpenCypherTime => Kind::Time,
                    BuiltinFunction::OpenCypherLocalDatetime => Kind::LocalDatetime,
                    _ => Kind::Datetime,
                };
                let value = match args.first() {
                    Some(arg) => self.eval_expr(arg, chunk, row)?,
                    None => Value::Timestamp(self.statement_instant()),
                };
                self.temporal_value(cypher::construct(kind, &value))
            }
            BuiltinFunction::OpenCypherDuration => {
                let value = self.eval_expr(args.first()?, chunk, row)?;
                self.temporal_value(cypher::duration_of(&value))
            }
            _ => None,
        }
    }
}
