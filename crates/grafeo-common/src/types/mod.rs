//! The core types you'll work with in Grafeo.
//!
//! Most of these are re-exported from the main `grafeo` crate, so you rarely
//! need to import from here directly.
//!
//! - **IDs**: [`NodeId`], [`EdgeId`] - handles to graph elements
//! - **Values**: [`Value`] - the dynamic type for properties
//! - **Keys**: [`PropertyKey`] - interned property names
//! - **Time**: [`Timestamp`] - for temporal properties

mod date;
mod decimal;
mod duration;
pub mod hlc;
mod id;
mod logical_type;
mod point;
mod property_map;
mod property_type;
pub mod rdf;
mod rdf_order;
mod read_view;
mod statement_language;
mod temporal_comparison;
mod temporal_component;
mod term_id;
mod time;
mod timestamp;
mod validity;
mod value;
mod value_type;
mod zoned_datetime;

pub use date::Date;
pub use decimal::{
    DECIMAL_SUM_BYTES, Decimal, DecimalError, DecimalSum, DecimalType, MAX_DECIMAL_DIGITS,
};
pub use duration::Duration;
pub use hlc::{HlcClock, HlcTimestamp};
pub use id::{EdgeId, EdgeTypeId, EpochId, IndexId, LabelId, NodeId, PropertyKeyId, TransactionId};
pub use logical_type::LogicalType;
pub use point::{Crs, EARTH_RADIUS_METRES, Point, PointError};
pub use property_map::{PropertyMap, map_of_entries, sort_entries};
pub use property_type::{PropertyDataType, PropertyTypeTooDeep, exact_float};
pub use rdf_order::{SparqlOrderKey, sparql_order};
pub use read_view::ReadView;
pub use statement_language::StatementLanguage;
pub use temporal_comparison::TemporalComparison;
pub use term_id::{TermId, TermIdKind};
pub use time::Time;
pub use timestamp::Timestamp;
pub use validity::ValidityTs;
pub use value::{
    HashableValue, NumberTextError, OrderableValue, OrderedFloat64, PropertyKey, Value,
    counts_by_replica,
};
pub use value_type::ValueType;
pub use zoned_datetime::ZonedDatetime;

/// What a plan has where a query says `*`: all variables, all properties or a whole map. The control
/// character keeps it apart from any name a person writes.
pub const STAR: &str = "*\u{1}";

// Re-export ArcStr so downstream crates don't need a direct arcstr dependency.
pub use arcstr::ArcStr;
