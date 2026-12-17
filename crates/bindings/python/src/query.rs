//! Query results and builders for the Python API.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use grafeo_common::types::Value;

use crate::graph::{PyEdge, PyNode};
use crate::types::PyValue;

/// Results from a GQL query - iterate rows or access nodes and edges directly.
///
/// Iterate with `for row in result:` where each row is a dict. Or use
/// `result.nodes()` and `result.edges()` to get graph elements. For single
/// values, `result.scalar()` grabs the first column of the first row.
///
/// Query performance metrics are available via `execution_time_ms` and
/// `rows_scanned` properties when timing is enabled.
#[pyclass(name = "QueryResult")]
pub struct PyQueryResult {
    pub(crate) columns: Vec<String>,
    pub(crate) rows: Vec<Vec<Value>>,
    /// The nodes and edges of the rows, found when first asked for: a result
    /// read row by row never copies them out.
    entities: OnceLock<(Vec<PyNode>, Vec<PyEdge>)>,
    /// The type each cell was built with: it says where the nodes and edges
    /// are.
    pub(crate) cell_types: grafeo_engine::database::CellTypes,
    current_row: usize,
    /// Query execution time in milliseconds.
    pub(crate) execution_time_ms: Option<f64>,
    /// Number of rows scanned during execution.
    pub(crate) rows_scanned: Option<u64>,
    /// What the query's writes changed.
    pub(crate) counters: grafeo_engine::database::WriteCounters,
    /// The operator tree of a `PROFILE` statement.
    pub(crate) profile: Option<grafeo_engine::database::QueryProfile>,
    /// What the result holds.
    pub(crate) kind: grafeo_engine::database::ResultKind,
    /// The warnings the statement raised, ordered by code.
    pub(crate) warnings: Vec<grafeo_bindings_common::warning::Warning>,
}

#[pymethods]
impl PyQueryResult {
    /// The warnings the statement raised, ordered by code: a deprecated form
    /// it wrote or ran, or a notice. Each one was also raised through
    /// `warnings.warn` when the result was returned. Empty when there were
    /// none.
    #[getter]
    fn warnings(&self) -> Vec<crate::warning::PyQueryWarning> {
        crate::warning::to_py(&self.warnings)
    }

    /// What the result holds: `"rows"` (SPARQL SELECT and updates, and every
    /// other language), `"boolean"` (SPARQL ASK: one row with a `boolean`
    /// column, see `boolean`) or `"graph"` (SPARQL CONSTRUCT and DESCRIBE:
    /// `subject`, `predicate` and `object` columns of RDF terms).
    #[getter]
    fn kind(&self) -> &'static str {
        match self.kind {
            grafeo_engine::database::ResultKind::Boolean => "boolean",
            grafeo_engine::database::ResultKind::Graph => "graph",
            _ => "rows",
        }
    }

    /// The answer of a SPARQL ASK; `None` for every other result.
    #[getter]
    fn boolean(&self) -> Option<bool> {
        if self.kind != grafeo_engine::database::ResultKind::Boolean {
            return None;
        }
        self.rows.first()?.first()?.as_bool()
    }

    /// Get column names.
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }

    /// The type the value in `row` and `column` was built with: `"node"`,
    /// `"edge"` or `"path"`; `{"list": t}`, `{"tuple": [t, ...]}`,
    /// `{"struct": {"key": t}}` or `{"map": t}` for what a list or a dict
    /// holds; `"any"`; or the name of another type (`"int64"`). A dict is a
    /// node or an edge exactly where its type says so: `{"_id": 1,
    /// "_labels": []}` returned as a map is a map.
    ///
    /// Experimental, new in 0.6.4: it may change or be removed in any
    /// release.
    fn cell_type(&self, py: Python<'_>, row: usize, column: usize) -> PyResult<Py<PyAny>> {
        cell_type_py(py, &self.cell_types, row, column)
    }

    /// Get number of rows.
    fn __len__(&self) -> usize {
        self.rows.len()
    }

    /// Get a row by index.
    fn __getitem__(&self, idx: isize, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let idx = if idx < 0 {
            // reason: Python negative indexing: len + negative_idx yields valid positive index,
            // reason: out-of-range values are caught by the bounds check below
            #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
            let resolved = (self.rows.len() as isize + idx) as usize;
            resolved
        } else {
            // reason: non-negative isize fits usize
            #[allow(clippy::cast_sign_loss)]
            let resolved = idx as usize;
            resolved
        };

        if idx >= self.rows.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "Row index out of range",
            ));
        }

        let row = &self.rows[idx];
        let dict = pyo3::types::PyDict::new(py);
        for (col, val) in self.columns.iter().zip(row.iter()) {
            dict.set_item(col, PyValue::to_py(val, py)?)?;
        }
        Ok(dict.unbind().into_any())
    }

    /// Iterate over rows.
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Get next row.
    ///
    /// # Errors
    ///
    /// The error of a value that does not convert (see `PyValue::to_py`).
    fn __next__(mut slf: PyRefMut<'_, Self>, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if slf.current_row >= slf.rows.len() {
            return Ok(None);
        }

        let idx = slf.current_row;
        slf.current_row += 1;

        let this = &*slf;
        let dict = pyo3::types::PyDict::new(py);
        for (col, val) in this.columns.iter().zip(this.rows[idx].iter()) {
            dict.set_item(col, PyValue::to_py(val, py)?)?;
        }
        Ok(Some(dict.unbind().into_any()))
    }

    /// Get all nodes from the result.
    fn nodes(&self) -> Vec<PyNode> {
        self.entities().0.clone()
    }

    /// Get all edges from the result.
    fn edges(&self) -> Vec<PyEdge> {
        self.entities().1.clone()
    }

    /// Convert to list of dictionaries.
    ///
    /// # Errors
    ///
    /// The error of a value that does not convert (see `PyValue::to_py`).
    fn to_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = pyo3::types::PyList::empty(py);
        for row in &self.rows {
            let dict = pyo3::types::PyDict::new(py);
            for (col, val) in self.columns.iter().zip(row.iter()) {
                dict.set_item(col, PyValue::to_py(val, py)?)?;
            }
            list.append(dict)?;
        }
        Ok(list.unbind().into_any())
    }

    /// Get single value (first column of first row).
    fn scalar(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.rows.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("No rows in result"));
        }
        if self.columns.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "No columns in result",
            ));
        }
        PyValue::to_py(&self.rows[0][0], py)
    }

    /// Query execution time in milliseconds (if available).
    ///
    /// Example:
    /// ```python
    /// result = db.execute("MATCH (n:Person) RETURN n")
    /// if result.execution_time_ms:
    ///     print(f"Query took {result.execution_time_ms:.2f}ms")
    /// ```
    #[getter]
    fn execution_time_ms(&self) -> Option<f64> {
        self.execution_time_ms
    }

    /// The operators of a `PROFILE` statement as a tree, or `None` for any
    /// other statement: a dict with `total_time_ms` and `root`, where each
    /// operator has `operator`, `detail`, `rows`, `calls`, `self_time_ms`,
    /// `time_ms` and its `children`. Experimental: the fields may still
    /// change (see https://grafeo.dev/stability/).
    ///
    /// Example:
    /// ```python
    /// result = db.execute("PROFILE MATCH (n:Person) RETURN n.name")
    /// root = result.profile["root"]
    /// print(root["operator"], root["rows"])
    /// ```
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.0: the operators and their keys may still change. See <https://grafeo.dev/stability/>.
    #[getter]
    fn profile(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let Some(profile) = &self.profile else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("total_time_ms", profile.total_time_ms)?;
        dict.set_item("root", operator_profile(py, &profile.root)?)?;
        Ok(Some(dict.unbind()))
    }

    /// The rows the query read from storage before any filter: nodes its
    /// scans and index lookups read, edges its expands read, search hits and
    /// RDF triples (if available).
    ///
    /// Example:
    /// ```python
    /// result = db.execute("MATCH (n:Person) RETURN n")
    /// if result.rows_scanned:
    ///     print(f"Scanned {result.rows_scanned} rows")
    /// ```
    #[getter]
    fn rows_scanned(&self) -> Option<u64> {
        self.rows_scanned
    }

    /// What the query's writes changed, as a dict: `nodes_created`,
    /// `nodes_deleted`, `edges_created`, `edges_deleted`, `properties_set`,
    /// `labels_added` and `labels_removed`.
    ///
    /// Example:
    /// ```python
    /// result = db.execute("INSERT (:Person {name: 'Alix'})")
    /// result.counters["nodes_created"]  # 1
    /// ```
    #[getter]
    fn counters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = &self.counters;
        let dict = PyDict::new(py);
        for (name, count) in [
            ("nodes_created", c.nodes_created),
            ("nodes_deleted", c.nodes_deleted),
            ("edges_created", c.edges_created),
            ("edges_deleted", c.edges_deleted),
            ("properties_set", c.properties_set),
            ("labels_added", c.labels_added),
            ("labels_removed", c.labels_removed),
        ] {
            dict.set_item(name, count)?;
        }
        Ok(dict)
    }

    /// Convert to a pandas DataFrame.
    ///
    /// Requires pandas to be installed (`uv add pandas`). Each column in the
    /// query result becomes a DataFrame column, preserving types where possible.
    /// An RDF term is the native value of a literal of a known XSD type, and
    /// its text otherwise, as in `to_arrow()`.
    ///
    /// Example:
    /// ```python
    /// result = db.execute("MATCH (n:Person) RETURN n.name, n.age")
    /// df = result.to_pandas()
    /// print(df.head())
    /// ```
    #[pyo3(signature = ())]
    fn to_pandas(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pd = py.import("pandas").map_err(|_| {
            pyo3::exceptions::PyModuleNotFoundError::new_err(
                "pandas is required for to_pandas(). Install it with: uv add pandas",
            )
        })?;

        let data = self.table_columns(py)?;
        let df = pd.call_method1("DataFrame", (data,))?;
        Ok(df.unbind())
    }

    /// Convert to a polars DataFrame.
    ///
    /// Requires polars to be installed (`uv add polars`). Each column in the
    /// query result becomes a DataFrame column. Values are converted to native
    /// Python types first (an RDF term as in `to_arrow()`), then polars infers
    /// the best dtype.
    ///
    /// Example:
    /// ```python
    /// result = db.execute("MATCH (n:Person) RETURN n.name, n.age")
    /// df = result.to_polars()
    /// print(df.head())
    /// ```
    #[pyo3(signature = ())]
    fn to_polars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pl = py.import("polars").map_err(|_| {
            pyo3::exceptions::PyModuleNotFoundError::new_err(
                "polars is required for to_polars(). Install it with: uv add polars",
            )
        })?;

        let data = self.table_columns(py)?;
        let df = pl.call_method1("DataFrame", (data,))?;
        Ok(df.unbind())
    }

    /// Convert to Arrow IPC bytes.
    ///
    /// Returns the query result as Arrow IPC stream format bytes. These can be
    /// read by any Arrow implementation:
    ///
    /// - `pyarrow.ipc.open_stream(buf).read_all()` for a PyArrow Table
    /// - `polars.read_ipc_stream(buf)` for a Polars DataFrame
    ///
    /// Example:
    /// ```python
    /// ipc_bytes = result.to_arrow_ipc()
    /// import pyarrow as pa
    /// table = pa.ipc.open_stream(ipc_bytes).read_all()
    /// ```
    #[cfg(feature = "arrow-export")]
    #[pyo3(signature = ())]
    fn to_arrow_ipc(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ipc_bytes = self.to_ipc_bytes()?;
        Ok(pyo3::types::PyBytes::new(py, &ipc_bytes).into())
    }

    /// Convert to a PyArrow Table.
    ///
    /// Requires pyarrow: the `arrow` extra installs it
    /// (`uv add "grafeo[arrow]"`). Returns an Arrow Table that can be used
    /// directly with DuckDB, Polars, pandas, or any other Arrow-compatible
    /// tool.
    ///
    /// An RDF term (a SPARQL result) is the native value of a literal of a
    /// known XSD type (`xsd:integer` an integer, `xsd:decimal` a decimal,
    /// `xsd:double` a float, `xsd:boolean`, `xsd:date`, `xsd:dateTime`), and
    /// text otherwise: an IRI, a blank node as `_:label`, any other literal as
    /// its lexical form. The language tag and the datatype of a literal
    /// exported as text are dropped.
    ///
    /// Example:
    /// ```python
    /// table = result.to_arrow()
    /// # Convert to pandas: table.to_pandas()
    /// # Convert to polars: polars.from_arrow(table)
    /// # Use with DuckDB: duckdb.from_arrow(table)
    /// ```
    #[cfg(feature = "arrow-export")]
    #[pyo3(signature = ())]
    fn to_arrow(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pa = py.import("pyarrow").map_err(|_| {
            pyo3::exceptions::PyModuleNotFoundError::new_err(
                "pyarrow is required for to_arrow(). Install it with: uv add \"grafeo[arrow]\"",
            )
        })?;
        let ipc_mod = pa.getattr("ipc")?;

        let ipc_bytes = self.to_ipc_bytes()?;
        let py_bytes = pyo3::types::PyBytes::new(py, &ipc_bytes);
        let reader = ipc_mod.call_method1("open_stream", (py_bytes,))?;
        let table = reader.call_method0("read_all")?;
        Ok(table.unbind())
    }

    /// Serialize CONSTRUCT-style results as N-Triples text.
    ///
    /// The result must have columns `["subject", "predicate", "object"]` (the
    /// standard shape returned by SPARQL CONSTRUCT queries). Each row is
    /// formatted as `<subject> <predicate> <object> .\n`.
    ///
    /// Returns a Python string. Raises `ValueError` if the columns do not
    /// match the expected triple pattern.
    ///
    /// Example:
    /// ```python
    /// result = db.execute_sparql("CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }")
    /// print(result.to_ntriples())
    /// ```
    fn to_ntriples(&self) -> PyResult<String> {
        self.validate_triple_columns()?;
        let (si, pi, oi) = self.triple_column_indices();
        let mut output = String::new();
        for row in &self.rows {
            let subj = Self::value_to_ntriples_term(&row[si])?;
            let pred = Self::value_to_ntriples_term(&row[pi])?;
            let obj = Self::value_to_ntriples_term(&row[oi])?;
            let _ = writeln!(output, "{subj} {pred} {obj} .");
        }
        Ok(output)
    }

    /// Serialize CONSTRUCT-style results as Turtle text.
    ///
    /// Groups triples by subject and uses `;` to separate predicate-object
    /// pairs sharing the same subject. This is a convenience formatter, not a
    /// full Turtle serializer (no prefix declarations are emitted).
    ///
    /// Returns a Python string. Raises `ValueError` if the columns do not
    /// match the expected triple pattern.
    ///
    /// Example:
    /// ```python
    /// result = db.execute_sparql("CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }")
    /// print(result.to_turtle())
    /// ```
    fn to_turtle(&self) -> PyResult<String> {
        self.validate_triple_columns()?;
        let (si, pi, oi) = self.triple_column_indices();

        // Group by subject, preserving insertion order via Vec of (subject, predicates).
        let mut subjects: Vec<(String, Vec<(String, String)>)> = Vec::new();
        let mut subject_index: HashMap<String, usize> = HashMap::new();

        for row in &self.rows {
            let subj = Self::value_to_turtle_term(&row[si])?;
            let pred = Self::value_to_turtle_term(&row[pi])?;
            let obj = Self::value_to_turtle_term(&row[oi])?;

            if let Some(&idx) = subject_index.get(&subj) {
                subjects[idx].1.push((pred, obj));
            } else {
                let idx = subjects.len();
                subject_index.insert(subj.clone(), idx);
                subjects.push((subj, vec![(pred, obj)]));
            }
        }

        let mut output = String::new();
        for (subj, pairs) in &subjects {
            output.push_str(subj);
            for (i, (pred, obj)) in pairs.iter().enumerate() {
                if i == 0 {
                    let _ = write!(output, " {pred} {obj}");
                } else {
                    let _ = write!(output, " ;\n    {pred} {obj}");
                }
            }
            output.push_str(" .\n\n");
        }
        Ok(output)
    }

    fn __repr__(&self) -> String {
        let time_str = self
            .execution_time_ms
            .map_or_default(|t| format!(", time={:.2}ms", t));
        format!(
            "QueryResult(columns={:?}, rows={}{})",
            self.columns,
            self.rows.len(),
            time_str
        )
    }

    fn __str__(&self) -> String {
        grafeo_common::fmt::format_result_table(
            &self.columns,
            &self.rows,
            self.execution_time_ms,
            None,
        )
    }
}

/// The cell type in `row` and `column` of `types` as a Python value (see
/// `QueryResult.cell_type`).
pub(crate) fn cell_type_py(
    py: Python<'_>,
    types: &grafeo_engine::database::CellTypes,
    row: usize,
    column: usize,
) -> PyResult<Py<PyAny>> {
    let json = grafeo_bindings_common::entity::type_to_json(types.get(row, column));
    Ok(py
        .import("json")?
        .call_method1("loads", (json.to_string(),))?
        .unbind())
}

impl PyQueryResult {
    /// Creates a new query result (used internally).
    pub fn new(
        columns: Vec<String>,
        rows: Vec<Vec<Value>>,
        nodes: Vec<PyNode>,
        edges: Vec<PyEdge>,
    ) -> Self {
        Self {
            columns,
            rows,
            entities: OnceLock::from((nodes, edges)),
            cell_types: grafeo_engine::database::CellTypes::default(),
            current_row: 0,
            execution_time_ms: None,
            rows_scanned: None,
            counters: grafeo_engine::database::WriteCounters::default(),
            profile: None,
            kind: grafeo_engine::database::ResultKind::Rows,
            warnings: Vec::new(),
        }
    }

    /// Creates a new query result with execution metrics (used internally);
    /// its nodes and edges are found in the rows when first asked for.
    pub fn with_metrics(
        columns: Vec<String>,
        rows: Vec<Vec<Value>>,
        execution_time_ms: Option<f64>,
        rows_scanned: Option<u64>,
    ) -> Self {
        Self {
            columns,
            rows,
            entities: OnceLock::new(),
            cell_types: grafeo_engine::database::CellTypes::default(),
            current_row: 0,
            execution_time_ms,
            rows_scanned,
            counters: grafeo_engine::database::WriteCounters::default(),
            profile: None,
            kind: grafeo_engine::database::ResultKind::Rows,
            warnings: Vec::new(),
        }
    }

    /// The result as `{column: [value, ...]}` for a DataFrame: an RDF term as
    /// its export value (see `to_arrow`).
    fn table_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let data = pyo3::types::PyDict::new(py);
        for (col_idx, col_name) in self.columns.iter().enumerate() {
            let values = pyo3::types::PyList::empty(py);
            for row in &self.rows {
                let val = match row.get(col_idx) {
                    None => py.None(),
                    Some(Value::RdfTerm(term)) => PyValue::to_py(&term.export_value(), py)?,
                    Some(value) => crate::types::dataframe_value(value, py)?,
                };
                values.append(val)?;
            }
            data.set_item(col_name, values)?;
        }
        Ok(data)
    }

    /// Serializes the query result to Arrow IPC stream bytes.
    #[cfg(feature = "arrow-export")]
    fn to_ipc_bytes(&self) -> PyResult<Vec<u8>> {
        let col_types = vec![grafeo_common::LogicalType::Any; self.columns.len()];
        let batch = grafeo_engine::database::arrow::query_result_to_record_batch(
            &self.columns,
            &col_types,
            &self.rows,
        )
        .map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Arrow export failed: {e}"))
        })?;
        grafeo_engine::database::arrow::record_batch_to_ipc_stream(&batch).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Arrow IPC failed: {e}"))
        })
    }

    /// The nodes and edges of the rows, each once (see
    /// [extract_entities_from_rows](grafeo_bindings_common::entity::extract_entities_from_rows)),
    /// found on the first call.
    fn entities(&self) -> &(Vec<PyNode>, Vec<PyEdge>) {
        self.entities.get_or_init(|| {
            grafeo_bindings_common::entity::extract_and_map_rows(
                &self.rows,
                &self.cell_types,
                |n| PyNode::new(n.id, n.labels, n.properties),
                |e| PyEdge::new(e.id, e.edge_type, e.source_id, e.target_id, e.properties),
            )
        })
    }

    /// Creates an empty result (used internally).
    pub fn empty() -> Self {
        Self {
            columns: Vec::new(),
            rows: Vec::new(),
            entities: OnceLock::from((Vec::new(), Vec::new())),
            cell_types: grafeo_engine::database::CellTypes::default(),
            current_row: 0,
            execution_time_ms: None,
            rows_scanned: None,
            counters: grafeo_engine::database::WriteCounters::default(),
            profile: None,
            kind: grafeo_engine::database::ResultKind::Rows,
            warnings: Vec::new(),
        }
    }

    /// Validates that this result has triple-shaped columns (subject, predicate, object).
    fn validate_triple_columns(&self) -> PyResult<()> {
        let normalized: Vec<String> = self.columns.iter().map(|c| c.to_lowercase()).collect();
        let has_s = normalized.iter().any(|c| c == "subject" || c == "s");
        let has_p = normalized.iter().any(|c| c == "predicate" || c == "p");
        let has_o = normalized.iter().any(|c| c == "object" || c == "o");

        if has_s && has_p && has_o {
            Ok(())
        } else {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "to_ntriples()/to_turtle() requires columns named \
                 [subject, predicate, object] (or [s, p, o]). \
                 Got: {:?}",
                self.columns
            )))
        }
    }

    /// Returns the column indices for (subject, predicate, object).
    /// Must be called after `validate_triple_columns`.
    fn triple_column_indices(&self) -> (usize, usize, usize) {
        let normalized: Vec<String> = self.columns.iter().map(|c| c.to_lowercase()).collect();
        let si = normalized
            .iter()
            .position(|c| c == "subject" || c == "s")
            .unwrap_or(0);
        let pi = normalized
            .iter()
            .position(|c| c == "predicate" || c == "p")
            .unwrap_or(1);
        let oi = normalized
            .iter()
            .position(|c| c == "object" || c == "o")
            .unwrap_or(2);
        (si, pi, oi)
    }

    /// A result's RDF term as a Turtle document writes it: as N-Triples does, a blank node
    /// with its Turtle label.
    ///
    /// # Errors
    ///
    /// `ValueError` for a value that is no RDF term.
    fn value_to_turtle_term(val: &Value) -> PyResult<String> {
        match val {
            // Turtle ends a label at a `:`, where N-Triples takes one.
            Value::RdfTerm(term) if term.is_blank_node() => Ok(format!(
                "_:{}",
                grafeo_common::types::rdf::turtle_label(
                    term.as_blank_node().map_or("", |node| node.id())
                )
            )),
            other => Self::value_to_ntriples_term(other),
        }
    }

    /// A result's RDF term as an N-Triples document writes it (see `Term::document_form`).
    ///
    /// # Errors
    ///
    /// `ValueError` for a value that is no RDF term (a CONSTRUCT or DESCRIBE
    /// result holds only terms).
    fn value_to_ntriples_term(val: &Value) -> PyResult<String> {
        match val {
            Value::RdfTerm(term) => Ok(term.document_form().to_string()),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "to_ntriples()/to_turtle() take RDF terms, as a SPARQL CONSTRUCT \
                 result holds them; got {other:?}"
            ))),
        }
    }
}

/// Builds parameterized queries with a fluent API.
///
/// Add parameters with `.param("name", value)` to safely inject values
/// without string concatenation (prevents injection).
#[pyclass(name = "QueryBuilder")]
pub struct PyQueryBuilder {
    pub(crate) query: String,
    pub(crate) params: HashMap<String, Value>,
}

impl PyQueryBuilder {
    /// Creates a new query builder (Rust API).
    pub fn create(query: String) -> Self {
        Self {
            query,
            params: HashMap::new(),
        }
    }
}

#[pymethods]
impl PyQueryBuilder {
    /// Create a new query builder.
    #[new]
    fn new(query: String) -> Self {
        Self::create(query)
    }

    /// Set a parameter.
    ///
    /// # Errors
    ///
    /// Raises `ValueError` if the value cannot be converted to a Grafeo type.
    fn param(&mut self, name: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = PyValue::from_py(value).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot convert parameter '{}' to a Grafeo value: {}",
                name, e
            ))
        })?;
        self.params.insert(name, v);
        Ok(())
    }

    /// Get the query string.
    #[getter]
    fn query(&self) -> &str {
        &self.query
    }
}

/// One operator of a `PROFILE` tree as a dict (see `QueryResult.profile`).
fn operator_profile<'py>(
    py: Python<'py>,
    operator: &grafeo_engine::database::OperatorProfile,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("operator", &operator.operator)?;
    dict.set_item("detail", &operator.detail)?;
    dict.set_item("rows", operator.rows)?;
    dict.set_item("calls", operator.calls)?;
    dict.set_item("self_time_ms", operator.self_time_ms)?;
    dict.set_item("time_ms", operator.time_ms)?;
    let children = operator
        .children
        .iter()
        .map(|child| operator_profile(py, child))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("children", pyo3::types::PyList::new(py, children)?)?;
    Ok(dict)
}
