//! The point functions (`spatial`): `point`, `distance` and `withinBBox`.

use super::{BuiltinFunction, ExpressionPredicate, FilterExpression, OperatorError};
use crate::execution::DataChunk;
use grafeo_common::types::{LogicalType, Point, PointError, Value};

impl ExpressionPredicate {
    /// The error of the point function `function` given `value`, of `expr`,
    /// where it takes `takes`.
    fn wrong_point_argument(
        &self,
        function: BuiltinFunction,
        takes: &str,
        (expr, value): (&FilterExpression, &Value),
        chunk: &DataChunk,
        row: usize,
    ) -> OperatorError {
        let found = match self.shape(expr, chunk, row) {
            LogicalType::Node => "NODE",
            LogicalType::Edge => "EDGE",
            _ => value.type_name(),
        };
        let hint = match (function, value) {
            (BuiltinFunction::Distance, Value::Vector(_)) => {
                "; the distance of two vectors is cosine_distance or euclidean_distance"
            }
            _ => "",
        };
        OperatorError::wrong_kind(format!(
            "{} takes {takes}, not {found}{hint}",
            function.name()
        ))
    }

    /// A null argument gives null first, whatever the others are.
    pub(super) fn eval_spatial_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        let wrong = |argument| {
            self.fail(self.wrong_point_argument(function, "a point", argument, chunk, row))
        };
        match function {
            BuiltinFunction::Point => {
                let [map] = args else { return None };
                match self.eval_expr(map, chunk, row)? {
                    Value::Null => None,
                    Value::Map(entries) => match Point::from_map(&entries) {
                        Ok(point) => point.map(Value::Point),
                        Err(error @ PointError::WrongType { .. }) => {
                            self.fail(OperatorError::wrong_kind(error.to_string()))
                        }
                        Err(error) => self.fail(OperatorError::InvalidValue(error.to_string())),
                    },
                    other => self.fail(self.wrong_point_argument(
                        function,
                        "a map of coordinates",
                        (map, &other),
                        chunk,
                        row,
                    )),
                }
            }
            BuiltinFunction::Distance => {
                let [from, to] = args else { return None };
                let a = self.eval_expr(from, chunk, row)?;
                let b = self.eval_expr(to, chunk, row)?;
                match (&a, &b) {
                    (Value::Null, _) | (_, Value::Null) => None,
                    (Value::Point(a), Value::Point(b)) => a.distance(b).map(Value::Float64),
                    (Value::Point(_), _) => wrong((to, &b)),
                    _ => wrong((from, &a)),
                }
            }
            BuiltinFunction::WithinBbox => {
                let [point, lower_left, upper_right] = args else {
                    return None;
                };
                let p = self.eval_expr(point, chunk, row)?;
                let low = self.eval_expr(lower_left, chunk, row)?;
                let high = self.eval_expr(upper_right, chunk, row)?;
                match (&p, &low, &high) {
                    (Value::Null, ..) | (_, Value::Null, _) | (.., Value::Null) => None,
                    (Value::Point(p), Value::Point(low), Value::Point(high)) => {
                        p.within_bbox(low, high).map(Value::Bool)
                    }
                    (Value::Point(_), Value::Point(_), _) => wrong((upper_right, &high)),
                    (Value::Point(_), ..) => wrong((lower_left, &low)),
                    _ => wrong((point, &p)),
                }
            }
            _ => None,
        }
    }
}
