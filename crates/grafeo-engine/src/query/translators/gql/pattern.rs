//! Path, node, edge, and mutation pattern translation.

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::query::plan::BuiltinFunction;

impl GqlTranslator {
    /// Translates a MERGE clause into a MergeOp.
    pub(super) fn translate_merge(
        &self,
        merge_clause: &ast::MergeClause,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        // A lone node bound before: MERGE would only find it again.
        let lone = match &merge_clause.pattern {
            ast::Pattern::Node(node) => Some(node),
            ast::Pattern::Path(path) if path.edges.is_empty() => Some(&path.source),
            _ => None,
        };
        if let Some(name) = lone.and_then(|node| node.variable.as_ref())
            && input
                .bound_variables(self.call_scope.borrow().as_ref())
                .is_some_and(|bound| bound.contains(name))
        {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "Variable '{name}' is already bound, so MERGE ({name}) would make nothing: \
                     MERGE a pattern that ends at it, or a node of another name"
                ),
            )));
        }
        if lone.is_some_and(|node| node.where_clause.is_some()) {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "MERGE takes labels and properties on its node, not a WHERE",
            )));
        }
        let (variable, labels, match_properties) = match &merge_clause.pattern {
            ast::Pattern::Node(node) => {
                let var = node
                    .variable
                    .clone()
                    .unwrap_or_else(|| self.anonymous_name());
                let labels = written_labels(node, "MERGE")?;
                let props: Vec<(String, LogicalExpression)> = node
                    .properties
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), self.translate_expression(v)?)))
                    .collect::<Result<_>>()?;
                (var, labels, props)
            }
            ast::Pattern::Path(path) if !path.edges.is_empty() => {
                return self.translate_merge_pattern(path, merge_clause, input);
            }
            ast::Pattern::Path(path) => {
                // Path with no edges is just a node pattern
                let var = path
                    .source
                    .variable
                    .clone()
                    .unwrap_or_else(|| self.anonymous_name());
                let labels = written_labels(&path.source, "MERGE")?;
                let props: Vec<(String, LogicalExpression)> = path
                    .source
                    .properties
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), self.translate_expression(v)?)))
                    .collect::<Result<_>>()?;
                (var, labels, props)
            }
            ast::Pattern::Quantified { .. }
            | ast::Pattern::Union(_)
            | ast::Pattern::MultisetUnion(_) => {
                return Err(quantified_or_union("MERGE"));
            }
        };

        let on_create =
            self.merge_assignments(merge_clause.on_create.as_deref(), "ON CREATE", &variable)?;
        let on_match =
            self.merge_assignments(merge_clause.on_match.as_deref(), "ON MATCH", &variable)?;

        Ok(LogicalOperator::Merge(MergeOp {
            index_hint: None,
            variable,
            labels,
            match_properties,
            on_create,
            on_match,
            on_create_labels: Vec::new(),
            on_match_labels: Vec::new(),
            input: Box::new(input),
        }))
    }

    /// The property assignments of an `ON CREATE` or `ON MATCH` (`clause`)
    /// of a MERGE that binds `variable`. The MERGE writes the element it binds
    /// only, so an assignment to another variable is an error instead of a
    /// write to the wrong element.
    fn merge_assignments(
        &self,
        assignments: Option<&[ast::PropertyAssignment]>,
        clause: &str,
        variable: &str,
    ) -> Result<Vec<(String, LogicalExpression)>> {
        assignments
            .unwrap_or_default()
            .iter()
            .map(|assignment| {
                if assignment.variable != variable {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Unsupported,
                        format!(
                            "MERGE ... {clause} SET sets {}, but can only set the element the \
                             MERGE binds",
                            assignment.variable
                        ),
                    )));
                }
                Ok((
                    assignment.property.clone(),
                    self.translate_expression(&assignment.value)?,
                ))
            })
            .collect()
    }

    /// Translates the MERGE of a pattern with edges: for each input row it
    /// matches the whole pattern, or when nothing matches inserts all of it,
    /// as openCypher defines MERGE (and Cypher's MERGE does here). Variables
    /// bound before are reused, never created; every other node and edge of
    /// the pattern is matched or inserted with the rest. `ON MATCH` sets
    /// what was found, `ON CREATE` what was inserted.
    ///
    /// The plan is `CALL { MATCH pattern SET ... RETURN new OTHERWISE INSERT
    /// pattern SET ... RETURN new }`: both branches return the pattern's
    /// other variables, so the rows that follow see them either way.
    pub(super) fn translate_merge_pattern(
        &self,
        path: &ast::PathPattern,
        merge_clause: &ast::MergeClause,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let semantic =
            |message: &str| Error::from(QueryError::new(QueryErrorKind::Semantic, message));
        for edge in &path.edges {
            match edge.types.as_slice() {
                [_] => {}
                [] => return Err(semantic("MERGE relationship pattern requires an edge type")),
                types => {
                    return Err(semantic(&format!(
                        "MERGE gives an edge one type: :{} names alternatives, which only a \
                         pattern to match can have",
                        types.join("|")
                    )));
                }
            }
            if edge.min_hops.is_some() || edge.max_hops.is_some() || edge.questioned {
                return Err(semantic("MERGE cannot merge a variable-length edge"));
            }
            if edge.where_clause.is_some() {
                return Err(semantic("MERGE cannot have a WHERE inside an edge pattern"));
            }
        }
        let has_where = |node: &ast::NodePattern| {
            node.where_clause.is_some() || node.label_expression.is_some()
        };
        if has_where(&path.source) || path.edges.iter().any(|edge| has_where(&edge.target)) {
            return Err(semantic(
                "MERGE takes labels and properties on its nodes, not a WHERE or an IS label \
                 expression",
            ));
        }

        // Every element gets a name, so both branches return the same columns
        // and a match of several edges gives a row each.
        let mut path = path.clone();
        let name = |variable: &mut Option<String>| {
            variable
                .get_or_insert_with(|| self.anonymous_name())
                .clone()
        };
        let mut elements = vec![name(&mut path.source.variable)];
        for edge in &mut path.edges {
            elements.push(name(&mut edge.variable));
            elements.push(name(&mut edge.target.variable));
        }

        // What the MERGE binds: the pattern's elements the row does not hold.
        let mut outer_names = input
            .bound_variables(self.call_scope.borrow().as_ref())
            .ok_or_else(|| {
                Error::from(QueryError::unsupported(
                    "MERGE cannot tell which variables the rows before it bind here; name them \
                     in a RETURN ... NEXT or a WITH before the MERGE",
                ))
            })?;
        // A bound name stays what it is: no new node or edge takes it.
        let bound =
            |variable: &Option<String>| variable.clone().filter(|name| outer_names.contains(name));
        for node in std::iter::once(&path.source).chain(path.edges.iter().map(|edge| &edge.target))
        {
            if (!node.labels.is_empty() || !node.properties.is_empty())
                && let Some(name) = bound(&node.variable)
            {
                return Err(semantic(&format!(
                    "Variable '{name}' is already bound, so MERGE cannot give it labels or \
                     properties: set them with SET {name}:Label or SET {name}.key = value"
                )));
            }
        }
        if let Some(name) = path.edges.iter().find_map(|edge| bound(&edge.variable)) {
            return Err(semantic(&format!(
                "Variable '{name}' is already bound, so MERGE cannot make a relationship of \
                 that name"
            )));
        }
        let mut new: Vec<String> = Vec::new();
        for element in elements {
            if !outer_names.contains(&element) && !new.contains(&element) {
                new.push(element);
            }
        }
        let input = super::super::common::hold_volatile_values(
            input,
            &mut outer_names,
            merge_clause.on_create.is_some() || merge_clause.on_match.is_some(),
            std::iter::once(&mut path.source.properties).chain(
                (path.edges.iter_mut())
                    .flat_map(|edge| [&mut edge.properties, &mut edge.target.properties]),
            ),
            &self.names,
            ast::Expression::Parameter,
            |value| self.translate_expression(value),
        )?;

        // What the insert branch claims (see
        // `claim_merge_pattern`): the nodes in path order, and each edge with
        // whether it matches either way.
        let claim_nodes: Vec<String> = std::iter::once(&path.source)
            .chain(path.edges.iter().map(|edge| &edge.target))
            .filter_map(|node| node.variable.clone())
            .collect();
        let claim_edges: Vec<(String, bool)> = path
            .edges
            .iter()
            .filter_map(|edge| {
                let either = edge.direction == ast::EdgeDirection::Undirected;
                edge.variable.clone().map(|variable| (variable, either))
            })
            .collect();
        // An undirected edge is matched either way and inserted from left to
        // right.
        let mut inserted = path.clone();
        for edge in &mut inserted.edges {
            if edge.direction == ast::EdgeDirection::Undirected {
                edge.direction = ast::EdgeDirection::Outgoing;
            }
        }
        let branch = |first: ast::QueryClause, set: Option<&Vec<ast::PropertyAssignment>>| {
            let set = set.map(|assignments| ast::SetClause {
                items: assignments
                    .iter()
                    .cloned()
                    .map(ast::SetItem::Property)
                    .collect(),
                span: None,
            });
            let mut statement = ast::QueryStatement {
                match_clauses: Vec::new(),
                where_clause: None,
                set_clauses: set.iter().cloned().collect(),
                remove_clauses: Vec::new(),
                with_clauses: Vec::new(),
                unwind_clauses: Vec::new(),
                merge_clauses: Vec::new(),
                create_clauses: Vec::new(),
                delete_clauses: Vec::new(),
                return_clause: ast::ReturnClause {
                    distinct: false,
                    items: new
                        .iter()
                        .map(|variable| ast::ReturnItem {
                            expression: ast::Expression::Variable(variable.clone()),
                            alias: None,
                            span: None,
                        })
                        .collect(),
                    is_wildcard: false,
                    group_by: Vec::new(),
                    order_by: None,
                    skip: None,
                    limit: None,
                    is_finish: false,
                    span: None,
                },
                having_clause: None,
                ordered_clauses: Vec::new(),
                span: None,
            };
            match &first {
                ast::QueryClause::Match(clause) => statement.match_clauses.push(clause.clone()),
                ast::QueryClause::Create(clause) => statement.create_clauses.push(clause.clone()),
                _ => {}
            }
            statement.ordered_clauses.push(first);
            statement
                .ordered_clauses
                .extend(set.map(ast::QueryClause::Set));
            statement
        };
        // A null in a property map equals nothing, so its row reaches the insert, which refuses it.
        let matched = branch(
            ast::QueryClause::Match(ast::MatchClause {
                optional: false,
                path_mode: None,
                search_prefix: None,
                match_mode: None,
                patterns: vec![ast::AliasedPattern {
                    alias: None,
                    path_function: None,
                    search_prefix: None,
                    path_mode: None,
                    keep: None,
                    pattern: ast::Pattern::Path(path),
                }],
                span: None,
            }),
            merge_clause.on_match.as_ref(),
        );
        // A bare node in an INSERT path refers to a node of the row, so each
        // new node is inserted on its own first, with its labels and
        // properties, and the path then joins them.
        let mut patterns = Vec::new();
        let mut take_if_new = |node: &mut ast::NodePattern| {
            if node
                .variable
                .as_ref()
                .is_some_and(|name| new.contains(name))
            {
                patterns.push(ast::Pattern::Node(node.clone()));
                node.labels.clear();
                node.properties.clear();
            }
        };
        take_if_new(&mut inserted.source);
        for edge in &mut inserted.edges {
            take_if_new(&mut edge.target);
        }
        patterns.push(ast::Pattern::Path(inserted));
        let insert = branch(
            ast::QueryClause::Create(ast::InsertStatement {
                keyword: "MERGE",
                patterns,
                span: None,
            }),
            merge_clause.on_create.as_ref(),
        );
        let plan = self.translate_inline_call(
            &matched,
            &[(ast::CompositeOp::Otherwise, insert)],
            input,
            false,
            None,
        )?;
        // The insert branch claims the pattern: the right side of the
        // OTHERWISE the call runs for each row.
        let LogicalOperator::Apply(mut apply) = plan else {
            return Err(Error::Internal(
                "a MERGE of a path translates to a CALL".to_string(),
            ));
        };
        let LogicalOperator::Otherwise(mut otherwise) = *apply.subplan else {
            return Err(Error::Internal(
                "a MERGE of a path runs a MATCH OTHERWISE INSERT".to_string(),
            ));
        };
        otherwise.right = Box::new(super::super::common::claim_merge_pattern(
            *otherwise.right,
            claim_nodes,
            &claim_edges,
        )?);
        apply.subplan = Box::new(LogicalOperator::Otherwise(otherwise));
        Ok(LogicalOperator::Apply(apply))
    }

    /// Translates an INSERT (or CREATE) that follows other clauses, so `plan`
    /// produces the input rows.
    pub(super) fn translate_create_patterns(
        &self,
        insert: &ast::InsertStatement,
        plan: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let keyword = insert.keyword;
        // When the input's variables are known exactly, a bare variable of a
        // path that none of them binds is a new node, as in an INSERT that
        // starts the statement (`INSERT (a) INSERT (a)-[:R]->(b)` creates
        // `b`), also one that a WITH left out; when they are not, it refers to
        // a node of the input rows.
        let (mut bound, bare_is_new) = match plan.bound_variables(None) {
            Some(known) => (known, true),
            None => (insert_input_variables(&plan), false),
        };
        let mut endpoint = |node, bare_is_new| {
            insert_endpoint(keyword, node, &mut bound, bare_is_new, &self.names)
        };
        let mut elements = Vec::new();
        for pattern in &insert.patterns {
            match pattern {
                ast::Pattern::Node(node) => {
                    let (variable, is_new) = endpoint(node, true)?;
                    if is_new {
                        elements.push(self.created_node(keyword, &variable, node)?);
                    }
                }
                ast::Pattern::Path(path) => {
                    let (mut source_var, is_new) = endpoint(&path.source, bare_is_new)?;
                    if is_new {
                        elements.push(self.created_node(keyword, &source_var, &path.source)?);
                    }

                    for edge in &path.edges {
                        let (target_var, is_new) = endpoint(&edge.target, bare_is_new)?;
                        if is_new {
                            elements.push(self.created_node(keyword, &target_var, &edge.target)?);
                        }

                        let (from_variable, to_variable) = match edge.direction {
                            ast::EdgeDirection::Incoming => (target_var.clone(), source_var),
                            ast::EdgeDirection::Outgoing | ast::EdgeDirection::Undirected => {
                                (source_var, target_var.clone())
                            }
                        };
                        elements.push(self.created_edge(
                            keyword,
                            edge,
                            from_variable,
                            to_variable,
                        )?);
                        // The next edge of the path starts at this target.
                        source_var = target_var;
                    }
                }
                ast::Pattern::Quantified { .. }
                | ast::Pattern::Union(_)
                | ast::Pattern::MultisetUnion(_) => {
                    return Err(quantified_or_union(keyword));
                }
            }
        }
        if elements.is_empty() {
            return Ok(plan);
        }
        Ok(LogicalOperator::Create(CreateOp {
            elements,
            input: Some(Box::new(plan)),
            claim: None,
        }))
    }

    pub(super) fn translate_node_pattern(
        &self,
        node: &ast::NodePattern,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let variable = node
            .variable
            .clone()
            .unwrap_or_else(|| self.anonymous_name());

        // Use first label from colon syntax for the NodeScan optimization,
        // or first label from IS expression if it's a simple label.
        let label = if let Some(ref label_expr) = node.label_expression {
            if let ast::LabelExpression::Label(name) = label_expr {
                Some(name.clone())
            } else {
                None
            }
        } else {
            node.labels.first().cloned()
        };

        let mut plan = LogicalOperator::NodeScan(NodeScanOp {
            variable: variable.clone(),
            label,
            input: input.map(Box::new),
        });

        // Add hasLabel filters for additional colon-syntax labels (AND semantics).
        // First label is used in NodeScan for scan-time filtering; remaining
        // labels are checked via post-scan Filter.
        if node.labels.len() > 1 {
            plan = Self::add_extra_label_filters(plan, &variable, &node.labels[1..]);
        }

        // Add label expression filter for complex IS expressions
        if let Some(ref label_expr) = node.label_expression {
            // Only add filter for non-simple expressions (simple Label already used in NodeScan)
            if !matches!(label_expr, ast::LabelExpression::Label(_)) {
                let predicate = Self::translate_label_expression(&variable, label_expr);
                plan = wrap_filter(plan, predicate);
            }
        }

        // Add filter for node pattern properties (e.g., {name: 'Alix'})
        if !node.properties.is_empty() {
            let predicate = self.build_property_predicate(&variable, &node.properties)?;
            plan = self.with_condition(plan, predicate)?;
        }

        // Add element pattern WHERE clause (e.g., (n WHERE n.age > 30))
        if let Some(ref where_expr) = node.where_clause {
            let predicate = self.translate_expression(where_expr)?;
            plan = self.with_condition(plan, predicate)?;
        }

        Ok(plan)
    }

    /// `plan` with a condition of the element it binds (see
    /// [`PatternConditions::place`]).
    pub(super) fn with_condition(
        &self,
        plan: LogicalOperator,
        condition: LogicalExpression,
    ) -> Result<LogicalOperator> {
        self.pattern_conditions
            .place(plan, condition, self.call_scope.borrow().as_ref())
    }

    /// Translates a label expression into a filter predicate using hasLabel() calls
    /// (see [`common::label_expression_predicate`](super::super::common::label_expression_predicate)).
    pub(super) fn translate_label_expression(
        variable: &str,
        expr: &ast::LabelExpression,
    ) -> LogicalExpression {
        super::super::common::label_expression_predicate(variable, expr)
    }

    /// Wraps a plan with AND-combined `hasLabel` filters for extra labels beyond the
    /// first (which is already used in `NodeScan` for scan-time filtering).
    fn add_extra_label_filters(
        plan: LogicalOperator,
        variable: &str,
        extra_labels: &[String],
    ) -> LogicalOperator {
        match has_all_labels(variable, extra_labels) {
            Some(predicate) => wrap_filter(plan, predicate),
            None => plan,
        }
    }

    /// Builds a predicate expression for property filters like {name: 'Alix', age: 30}: an
    /// equality per entry, so a null entry finds nothing.
    pub(super) fn build_property_predicate(
        &self,
        variable: &str,
        properties: &[(String, ast::Expression)],
    ) -> Result<LogicalExpression> {
        let predicates = properties
            .iter()
            .map(|(prop_name, prop_value)| {
                let left = LogicalExpression::Property {
                    variable: variable.to_string(),
                    property: prop_name.clone(),
                };
                // An entry is the equality `variable.property = value` (ISO/IEC 39075 16.3
                // SR 21 h iii), so a null value finds nothing: it never meant "the key is absent".
                let right = self.translate_expression(prop_value)?;
                Ok(LogicalExpression::Binary {
                    left: Box::new(left),
                    op: BinaryOp::Eq,
                    right: Box::new(right),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        combine_with_and(predicates)
    }

    pub(super) fn translate_path_pattern_with_alias(
        &self,
        path: &ast::PathPattern,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        crate::query::limits::check_path_length(path.edges.len())?;
        // Start with the source node
        let source_var = path
            .source
            .variable
            .clone()
            .unwrap_or_else(|| self.anonymous_name());

        let mut source = path.source.clone();
        source.variable = Some(source_var.clone());
        let mut plan = self.translate_node_pattern(&source, input)?;

        // Process each edge in the chain
        let path_start = source_var.clone();
        let mut current_source = source_var;
        let edge_count = path.edges.len();

        // A path variable on more than one edge pattern binds the path of all
        // of them (ISO/IEC 39075:2024 16.7), which no single expand has: the
        // hops are bound one by one and the path is put together after them.
        // A path mode holds for that whole path too (16.6), while an expand
        // checks it for its own edge pattern only.
        let whole_path_alias = path_alias.filter(|_| edge_count > 1);
        // One edge without a quantifier is a single expand, which checks no
        // mode: only ACYCLIC can fail there, on a self-loop. (A questioned
        // edge is expanded as a path, which checks it.)
        let single_hop = matches!(path.edges.as_slice(), [edge] if edge.min_hops.is_none() && edge.max_hops.is_none() && !edge.questioned);
        let whole_path_check = match path_mode {
            PathMode::Walk => None,
            PathMode::Trail => Some(BuiltinFunction::IsTrail),
            PathMode::Simple => Some(BuiltinFunction::IsSimple),
            PathMode::Acyclic => Some(BuiltinFunction::IsAcyclic),
        }
        .filter(|check| edge_count > 1 || (single_hop && *check == BuiltinFunction::IsAcyclic));
        let tracks_hops = whole_path_alias.is_some() || whole_path_check.is_some();
        let mut hops: Vec<crate::query::translators::common::PathHop> = Vec::new();

        for edge in &path.edges {
            let target_var = edge
                .target
                .variable
                .clone()
                .unwrap_or_else(|| self.anonymous_name());

            // A quantifier (`{1,1}` too) makes the edge variable a group
            // variable: the list of the path's edges. An edge without one is a
            // single hop, so the quantified edges are the variable-length ones.
            // A questioned edge (`->?`) has zero or one edge, as `{0,1}`, but
            // its variable is that edge, or null for the path without one
            // (ISO/IEC 39075:2024 16.7 and 22.3 GR 3 d) iii)).
            let quantified = edge.min_hops.is_some() || edge.max_hops.is_some();
            let is_variable_length = quantified;

            // An edge with a property map needs a variable to filter on, even
            // when the pattern leaves it anonymous: `-[:T {w: 1}]->`. So does
            // every edge of a path put together from its hops, and a
            // quantified edge with a WHERE, which holds for each of its edges,
            // or a questioned one, for the edge when there is one.
            let edge_var = edge.variable.clone().or_else(|| {
                (!edge.properties.is_empty()
                    || tracks_hops
                    || ((quantified || edge.questioned) && edge.where_clause.is_some()))
                .then(|| self.anonymous_name())
            });
            let edge_types = edge.types.clone();

            let direction = match edge.direction {
                ast::EdgeDirection::Outgoing => ExpandDirection::Outgoing,
                ast::EdgeDirection::Incoming => ExpandDirection::Incoming,
                ast::EdgeDirection::Undirected => ExpandDirection::Both,
            };

            let edge_var_for_filter = edge_var.clone();

            // A named path of one edge pattern is the path of its expand
            let expand_path_alias = if edge_count == 1 {
                path_alias.map(String::from)
            } else {
                None
            };

            let (min_hops, max_hops) = edge_hop_bounds(edge);

            // For variable-length edges with a named edge variable, auto-generate
            // a path alias if none exists, so the path's edges are available
            // to the edge's property map and WHERE, which hold for each edge.
            // A questioned edge gives its hop of the whole path that way: no
            // edge and no node when it has none.
            let expand_path_alias = if ((is_variable_length && edge_var_for_filter.is_some())
                || (edge.questioned && tracks_hops))
                && expand_path_alias.is_none()
            {
                Some(self.names.next_unnamed("_auto_path_"))
            } else {
                expand_path_alias
            };

            // Track group-list variables for horizontal aggregation detection
            self.makes_lists
                .set(self.makes_lists.get() || (is_variable_length && edge.variable.is_some()));
            if is_variable_length
                && let (Some(ev), Some(pa)) = (&edge_var_for_filter, &expand_path_alias)
            {
                self.group_list_variables
                    .borrow_mut()
                    .insert(ev.clone(), Some(pa.clone()));
            }

            // Detect cycle pattern: (s)-[*]->(s) where source == target variable.
            // The expand must use a temporary target, then filter for equality.
            let is_cycle = target_var == current_source;
            let expand_target = if is_cycle {
                self.names.next_unnamed("_cycle_")
            } else {
                target_var.clone()
            };

            let property_path = expand_path_alias.clone();
            plan = LogicalOperator::Expand(ExpandOp {
                quantified,
                from_variable: current_source,
                to_variable: expand_target.clone(),
                edge_variable: edge_var,
                direction,
                edge_types,
                min_hops,
                max_hops,
                input: Box::new(plan),
                path_alias: expand_path_alias,
                path_mode,
            });

            // For cycle patterns, enforce that expanded target == original source
            if is_cycle {
                plan = wrap_filter(
                    plan,
                    crate::query::optimizer::same(&expand_target, target_var.clone()),
                );
            }

            // What the pattern says of its edge holds for the edge of a
            // questioned pattern when there is one
            let or_no_edge = |predicate: LogicalExpression| match &edge_var_for_filter {
                Some(variable) if edge.questioned => LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Unary {
                        op: UnaryOp::IsNull,
                        operand: Box::new(LogicalExpression::Variable(variable.clone())),
                    }),
                    op: BinaryOp::Or,
                    right: Box::new(predicate),
                },
                _ => predicate,
            };

            // Add filter for edge properties
            if !edge.properties.is_empty()
                && let Some(ref ev) = edge_var_for_filter
            {
                let predicate = match property_path.clone().filter(|_| is_variable_length) {
                    // `all(e IN edges(path) WHERE e.k = v ...)`: the edge column
                    // of a variable-length expand only holds the last hop.
                    Some(path) => {
                        let hop = self.anonymous_name();
                        crate::query::translators::common::every_edge_matches(
                            path,
                            hop.clone(),
                            self.build_property_predicate(&hop, &edge.properties)?,
                        )
                    }
                    None => or_no_edge(self.build_property_predicate(ev, &edge.properties)?),
                };
                plan = self.with_condition(plan, predicate)?;
            }

            // Add element WHERE clause for edge. Inside a quantified edge
            // pattern its variable is one edge of the path (a singleton; it
            // is the group list of the edges only outside the pattern, ISO/IEC
            // 39075:2024 16.7), so the WHERE holds for each edge:
            // `all(e IN edges(path) WHERE ...)`, whose `e` is that edge.
            if let Some(ref where_expr) = edge.where_clause {
                let predicate = self.translate_expression(where_expr)?;
                let predicate = match (
                    property_path.clone().filter(|_| is_variable_length),
                    &edge_var_for_filter,
                ) {
                    (Some(path), Some(edge_name)) => {
                        crate::query::translators::common::every_edge_matches(
                            path,
                            edge_name.clone(),
                            predicate,
                        )
                    }
                    _ => or_no_edge(predicate),
                };
                plan = self.with_condition(plan, predicate)?;
            }

            // Add filter for target node properties
            if !edge.target.properties.is_empty() {
                let predicate =
                    self.build_property_predicate(&target_var, &edge.target.properties)?;
                plan = self.with_condition(plan, predicate)?;
            }

            // Add filter for target node labels (colon syntax or IS expression)
            if let Some(ref label_expr) = edge.target.label_expression {
                let predicate = Self::translate_label_expression(&target_var, label_expr);
                plan = wrap_filter(plan, predicate);
            } else if !edge.target.labels.is_empty() {
                // Filter for ALL target labels (AND semantics per ISO GQL)
                for target_label in &edge.target.labels {
                    plan = wrap_filter(
                        plan,
                        LogicalExpression::builtin(
                            BuiltinFunction::HasLabel,
                            vec![
                                LogicalExpression::Variable(target_var.clone()),
                                LogicalExpression::Literal(Value::from(target_label.clone())),
                            ],
                        ),
                    );
                }
            }

            // Add element WHERE clause for target node
            if let Some(ref where_expr) = edge.target.where_clause {
                let predicate = self.translate_expression(where_expr)?;
                plan = self.with_condition(plan, predicate)?;
            }

            if let Some(edge_name) = &edge_var_for_filter {
                hops.push(crate::query::translators::common::PathHop {
                    edge: edge_name.clone(),
                    target: target_var.clone(),
                    segment: property_path.filter(|_| is_variable_length || edge.questioned),
                });
            }
            current_source = target_var;
        }

        if let Some(alias) = whole_path_alias {
            plan =
                crate::query::translators::common::bind_whole_path(plan, alias, &path_start, &hops);
        }
        if let Some(check) = whole_path_check {
            let path = match whole_path_alias {
                Some(alias) => LogicalExpression::Variable(alias.to_string()),
                None => crate::query::translators::common::whole_path(&path_start, &hops),
            };
            plan = wrap_filter(plan, LogicalExpression::builtin(check, vec![path]));
        }

        Ok(plan)
    }

    /// Translates the property map of an inserted node or edge.
    pub(super) fn insert_properties(
        &self,
        properties: &[(String, ast::Expression)],
    ) -> Result<Vec<(String, LogicalExpression)>> {
        properties
            .iter()
            .map(|(k, v)| Ok((k.clone(), self.translate_expression(v)?)))
            .collect()
    }

    /// The node `statement`, an INSERT or a CREATE, makes for `node`, bound to
    /// `variable`.
    pub(super) fn created_node(
        &self,
        statement: &str,
        variable: &str,
        node: &ast::NodePattern,
    ) -> Result<CreateElement> {
        Ok(CreateElement::Node {
            variable: variable.to_string(),
            labels: written_labels(node, statement)?,
            properties: self.insert_properties(&node.properties)?,
        })
    }

    /// The edge `statement` makes for `edge`, from `from_variable` to
    /// `to_variable`.
    pub(super) fn created_edge(
        &self,
        statement: &str,
        edge: &ast::EdgePattern,
        from_variable: String,
        to_variable: String,
    ) -> Result<CreateElement> {
        if edge.min_hops.is_some() || edge.max_hops.is_some() || edge.questioned {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "{statement} makes one edge for each it names, without a quantifier such as \
                     `{{2}}`, `+`, `*` or `?`"
                ),
            )));
        }
        refuse_inserted_where(statement, edge.where_clause.as_ref())?;
        Ok(CreateElement::Edge {
            variable: edge.variable.clone(),
            from_variable,
            to_variable,
            edge_type: edge.types.first().cloned().unwrap_or_default(),
            properties: self.insert_properties(&edge.properties)?,
        })
    }
}

/// The error for a pattern of `statement` with a quantified part or a union.
pub(super) fn quantified_or_union(statement: &str) -> Error {
    Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        format!("{statement} does not support quantified or union patterns"),
    ))
}

/// The labels `statement`, such as an `INSERT` or a `MERGE`, gives `node`: the list of `:A:B`,
/// or the labels of `IS A` and `A & B`, each once, the label set ISO/IEC 39075:2024 18 has a new
/// node take. `|`, `!`, `%` and parentheses name no set of labels.
///
/// # Errors
///
/// A semantic error naming the statement for those.
fn written_labels(node: &ast::NodePattern, statement: &str) -> Result<Vec<String>> {
    fn collect(expression: &ast::LabelExpression, labels: &mut Vec<String>) -> bool {
        match expression {
            ast::LabelExpression::Label(name) => {
                if !labels.contains(name) {
                    labels.push(name.clone());
                }
                true
            }
            ast::LabelExpression::Conjunction(operands) => {
                operands.iter().all(|operand| collect(operand, labels))
            }
            ast::LabelExpression::Disjunction(_)
            | ast::LabelExpression::Negation(_)
            | ast::LabelExpression::Wildcard
            | ast::LabelExpression::Parenthesized(_) => false,
        }
    }
    let Some(expression) = &node.label_expression else {
        return Ok(node.labels.clone());
    };
    let mut labels = Vec::new();
    if collect(expression, &mut labels) {
        return Ok(labels);
    }
    Err(Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        format!(
            "{statement} gives a node the labels it names, as `:A&B` or `IS A&B`: `|`, `!`, `%` and \
             parentheses name no labels to give"
        ),
    )))
}

/// Checks that a node or edge of `statement`, an INSERT or a CREATE, has no
/// `condition`: it makes what the pattern names, so there is nothing to choose
/// from.
///
/// # Errors
///
/// A semantic error for a WHERE inside the pattern.
fn refuse_inserted_where(statement: &str, condition: Option<&ast::Expression>) -> Result<()> {
    if condition.is_none() {
        return Ok(());
    }
    Err(Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        format!(
            "{statement} takes labels and properties on its nodes and edges, not a WHERE: put the \
             condition in a WHERE before the {statement}"
        ),
    )))
}

/// How `statement`, an INSERT or a CREATE, treats a node pattern: returns its
/// variable and whether it is a new node.
///
/// A variable in `bound` (bound by the input rows or created earlier in this
/// INSERT) refers to its node, and INSERT cannot add labels or properties to
/// it: they used to be dropped, or a second node was created under the same
/// name. Anonymous, labeled and property-carrying endpoints are new nodes
/// (only labeled ones used to be, so `({id: 1})` failed as undefined), and so
/// is a bare variable when `bare_is_new`. An anonymous node gets a name from
/// `names`.
pub(super) fn insert_endpoint(
    statement: &str,
    node: &ast::NodePattern,
    bound: &mut HashSet<String>,
    bare_is_new: bool,
    names: &GeneratedNames,
) -> Result<(String, bool)> {
    refuse_inserted_where(statement, node.where_clause.as_ref())?;
    let Some(variable) = &node.variable else {
        return Ok((names.next_unnamed("_anon_"), true));
    };
    let declares =
        !node.labels.is_empty() || node.label_expression.is_some() || !node.properties.is_empty();
    if bound.contains(variable) {
        if declares {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "{statement} cannot add labels or properties to the bound variable \
                     '{variable}': use SET"
                ),
            )));
        }
        return Ok((variable.clone(), false));
    }
    let is_new = declares || bare_is_new;
    if is_new {
        bound.insert(variable.clone());
    }
    Ok((variable.clone(), is_new))
}

/// The variables `plan` binds anywhere, for one whose rows' variables are not
/// known: pattern variables, and the nodes and edges created by an earlier
/// INSERT clause of the same query.
fn insert_input_variables(plan: &LogicalOperator) -> HashSet<String> {
    fn collect(op: &LogicalOperator, vars: &mut HashSet<String>) {
        match op {
            LogicalOperator::Create(create) => {
                vars.extend(create.variables().map(str::to_string));
                if let Some(input) = &create.input {
                    collect(input, vars);
                }
            }
            LogicalOperator::Merge(merge) => {
                vars.insert(merge.variable.clone());
                collect(&merge.input, vars);
            }
            LogicalOperator::MergeRelationship(merge) => {
                vars.insert(merge.variable.clone());
                collect(&merge.input, vars);
            }
            other => crate::query::translators::common::collect_operator_variables(other, vars),
        }
    }
    let mut vars = HashSet::new();
    collect(plan, &mut vars);
    vars
}

/// Whether a condition of `match_clause` may wait for a name bound later: an
/// element has a `WHERE` or a property that is no literal or parameter, or the
/// pattern is a path search, a union or in parentheses.
pub(super) fn hold_conditions(match_clause: &ast::MatchClause) -> bool {
    let computed = |properties: &[(String, ast::Expression)]| {
        properties.iter().any(|(_, value)| {
            !matches!(
                value,
                ast::Expression::Literal(_) | ast::Expression::Parameter(_)
            )
        })
    };
    let on_node =
        |node: &ast::NodePattern| computed(&node.properties) || node.where_clause.is_some();
    match_clause.search_prefix.is_some()
        || match_clause.patterns.iter().any(|part| {
            part.path_function.is_some()
                || part.search_prefix.is_some()
                || match &part.pattern {
                    ast::Pattern::Node(node) => on_node(node),
                    ast::Pattern::Path(path) => {
                        on_node(&path.source)
                            || path.edges.iter().any(|edge| {
                                let repeats = edge.min_hops.is_some()
                                    || edge.max_hops.is_some()
                                    || edge.questioned;
                                computed(&edge.properties)
                                    || (repeats && !edge.properties.is_empty())
                                    || edge.where_clause.is_some()
                                    || on_node(&edge.target)
                            })
                    }
                    ast::Pattern::Quantified { .. }
                    | ast::Pattern::Union(_)
                    | ast::Pattern::MultisetUnion(_) => true,
                }
        })
}

/// A copy of `match_clause` in which every anonymous edge pattern has a
/// variable from `names`, so that a check over the edges of the clause can
/// name them.
pub(super) fn with_named_edges(
    match_clause: &ast::MatchClause,
    names: &GeneratedNames,
) -> ast::MatchClause {
    fn name_edges(pattern: &mut ast::Pattern, names: &GeneratedNames) {
        match pattern {
            ast::Pattern::Node(_) => {}
            ast::Pattern::Path(path) => {
                for edge in &mut path.edges {
                    if edge.variable.is_none() {
                        edge.variable = Some(names.next_unnamed("_anon_"));
                    }
                }
            }
            ast::Pattern::Quantified { pattern, .. } => name_edges(pattern, names),
            ast::Pattern::Union(patterns) | ast::Pattern::MultisetUnion(patterns) => {
                for pattern in patterns {
                    name_edges(pattern, names);
                }
            }
        }
    }
    let mut named = match_clause.clone();
    for aliased in &mut named.patterns {
        name_edges(&mut aliased.pattern, names);
    }
    named
}

/// The DIFFERENT EDGES condition over the edge patterns of `patterns`
/// (ISO/IEC 39075:2024 16.4): the edges they bind are all different, each
/// edge of a quantified edge pattern (a group variable, bound to the list of
/// its edges) included (see
/// [`different_edges`](crate::query::translators::common::different_edges)).
/// Every edge pattern has a variable (see [`with_named_edges`]); one that
/// occurs twice binds one edge. `None` when there is nothing to compare.
///
/// # Errors
///
/// Returns an error for a union of path patterns, whose alternatives bind
/// different edge variables.
pub(super) fn different_edges(patterns: &[&ast::Pattern]) -> Result<Option<LogicalExpression>> {
    use crate::query::translators::common::EdgeOccurrence;

    /// Adds the edge patterns of `pattern` to `edges`, each variable once;
    /// with `group`, their variables are group variables.
    fn collect(
        pattern: &ast::Pattern,
        group: bool,
        seen: &mut HashSet<String>,
        edges: &mut Vec<EdgeOccurrence>,
    ) -> Result<()> {
        match pattern {
            ast::Pattern::Node(_) => {}
            ast::Pattern::Path(path) => {
                for edge in &path.edges {
                    let Some(variable) = &edge.variable else {
                        continue;
                    };
                    if seen.insert(variable.clone()) {
                        edges.push(EdgeOccurrence {
                            variable: variable.clone(),
                            group: group || edge.min_hops.is_some() || edge.max_hops.is_some(),
                            types: edge.types.clone(),
                            may_be_null: edge.questioned,
                        });
                    }
                }
            }
            // The edges of a repeated pattern are lists, one entry per repetition
            ast::Pattern::Quantified {
                pattern,
                quantifier,
                ..
            } => collect(pattern, group || quantifier.is_some(), seen, edges)?,
            ast::Pattern::Union(_) | ast::Pattern::MultisetUnion(_) => {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Unsupported,
                    "DIFFERENT EDGES is not supported for a union of path patterns",
                )));
            }
        }
        Ok(())
    }

    let mut seen = HashSet::new();
    let mut edges = Vec::new();
    for pattern in patterns {
        collect(pattern, false, &mut seen, &mut edges)?;
    }
    // A group on its own is checked too: KEEP DIFFERENT EDGES leaves the
    // path mode of its pattern as it is, so its expand may repeat an edge
    let groups = crate::query::translators::common::edges_to_compare(&edges, true);
    Ok(crate::query::translators::common::different_edges(
        &edges, &groups,
    ))
}

/// Refuses a name that two parts of `match_clause` give a path, each to its
/// own (`p = (a)-->(b)`) or to a parenthesized one in it (`(p = (a)-->(b))`): a
/// graph pattern declares a path variable once (ISO/IEC 39075:2024 16.4 SR 4).
/// The sides of a union are one part, and may share it. No element of the clause may have the
/// name either (16.3 SR 4): the list of a repeated part would take its place.
pub(super) fn check_path_names(match_clause: &ast::MatchClause) -> Result<()> {
    let mut given: HashSet<String> = HashSet::new();
    for part in &match_clause.patterns {
        let names = path_names(part);
        if let Some(name) = names.iter().find(|name| given.contains(*name)) {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "Variable '{name}' names two paths of one MATCH: give each path a name of \
                     its own"
                ),
            )));
        }
        given.extend(names);
    }
    if given.is_empty() {
        return Ok(());
    }
    for part in &match_clause.patterns {
        for (name, kind) in GqlTranslator::element_variables(&part.pattern) {
            if given.contains(&name) {
                let element = match kind {
                    EntityKind::Node => "a node",
                    EntityKind::Edge => "an edge",
                };
                return Err(Error::from(QueryError::semantic(format!(
                    "Variable '{name}' is a path, so it cannot also be {element}"
                ))));
            }
        }
    }
    Ok(())
}

/// Refuses a parenthesized path of `match_clause` with the name of a variable
/// that the rows before it have (`bound`, called only when there is such a
/// path; `None` when they are not known here): the standard joins a later
/// MATCH on the path of a whole part alone (ISO/IEC 39075:2024 16.3 SR 7).
pub(super) fn check_subpath_names(
    match_clause: &ast::MatchClause,
    bound: impl FnOnce() -> Option<HashSet<String>>,
) -> Result<()> {
    let mut names = Vec::new();
    for part in &match_clause.patterns {
        add_subpath_names(&part.pattern, &mut names);
    }
    if names.is_empty() {
        return Ok(());
    }
    let bound = bound().unwrap_or_default();
    match names.iter().find(|name| bound.contains(*name)) {
        None => Ok(()),
        Some(name) => Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "Variable '{name}' is already bound, so a parenthesized path cannot have its \
                 name: give the path another name"
            ),
        ))),
    }
}

/// The names `part` gives a path: its own, and those of the parenthesized ones.
pub(super) fn path_names(part: &ast::AliasedPattern) -> Vec<String> {
    let mut names: Vec<String> = part.alias.iter().cloned().collect();
    add_subpath_names(&part.pattern, &mut names);
    names
}

/// Adds the names of the parenthesized paths in `pattern` to `names`.
fn add_subpath_names(pattern: &ast::Pattern, names: &mut Vec<String>) {
    GqlTranslator::each_pattern_variable(pattern, &mut |name, kind| {
        if kind.is_none() {
            names.push(name.clone());
        }
    });
}

/// Refuses a path pattern of `match_clause` that can match without end: a
/// quantifier without an upper bound (`*`, `+`, `{m,}`, `-[*]->`) must be in
/// the scope of a selector (ANY, ANY k, ANY SHORTEST, ALL SHORTEST,
/// SHORTEST k, SHORTEST k GROUPS, `shortestPath`, `allShortestPaths`), of a
/// restrictor (TRAIL, ACYCLIC, SIMPLE) on the clause, the pattern or a
/// parenthesized pattern around it, or of DIFFERENT EDGES (ISO/IEC
/// 39075:2024 16.4, syntax rule 14: each quantified path primary is bounded,
/// or inside a restrictive parenthesized path pattern, or in a selective
/// path pattern, or the match mode is DIFFERENT EDGES). In WALK mode such a
/// pattern has infinitely many matches on a cycle. `ALL` alone selects every path, and a restrictor inside the
/// repeated part restricts each repetition, not their number: neither bounds
/// it.
///
/// # Errors
///
/// `42001` naming the quantifier and the fixes.
pub(super) fn check_bounded_patterns(match_clause: &ast::MatchClause) -> Result<()> {
    fn restricts(mode: Option<ast::PathMode>) -> bool {
        matches!(
            mode,
            Some(ast::PathMode::Trail | ast::PathMode::Acyclic | ast::PathMode::Simple)
        )
    }
    fn unbounded(min: u32) -> Error {
        Error::from(QueryError::new(
            QueryErrorKind::Syntax,
            format!(
                "The quantifier {{{min},}} has no upper bound, so in WALK mode its path pattern \
                 can match without end, which GQL does not allow: add a path mode (`MATCH TRAIL`, \
                 `ACYCLIC` or `SIMPLE`), a selector (`MATCH ANY SHORTEST`, `ANY`, \
                 `SHORTEST k`), or an upper bound (`{{{min},5}}`)"
            ),
        ))
    }
    fn check(pattern: &ast::Pattern, bounded: bool) -> Result<()> {
        match pattern {
            ast::Pattern::Node(_) => Ok(()),
            ast::Pattern::Path(path) => {
                for edge in &path.edges {
                    if let (min, None) = edge_hop_bounds(edge)
                        && !bounded
                    {
                        return Err(unbounded(min));
                    }
                }
                Ok(())
            }
            ast::Pattern::Quantified {
                pattern,
                quantifier,
                path_mode,
                ..
            } => {
                if let Some((min, None)) = quantifier
                    && !bounded
                {
                    return Err(unbounded(*min));
                }
                check(pattern, bounded || restricts(*path_mode))
            }
            ast::Pattern::Union(alternatives) | ast::Pattern::MultisetUnion(alternatives) => {
                alternatives
                    .iter()
                    .try_for_each(|alternative| check(alternative, bounded))
            }
        }
    }
    for aliased in &match_clause.patterns {
        let selects = aliased.path_function.is_some()
            || aliased
                .search_prefix
                .as_ref()
                .or(match_clause.search_prefix.as_ref())
                .is_some_and(|prefix| *prefix != ast::PathSearchPrefix::All);
        let different_edges =
            aliased.keep.or(match_clause.match_mode) == Some(ast::MatchMode::DifferentEdges);
        let bounded =
            selects || restricts(aliased.path_mode.or(match_clause.path_mode)) || different_edges;
        check(&aliased.pattern, bounded)?;
    }
    Ok(())
}

/// The minimum and maximum number of hops (`None` = unbounded) an edge pattern
/// matches: an edge without a quantifier is exactly one hop, a questioned one
/// (`->?`) none or one.
pub(super) fn edge_hop_bounds(edge: &ast::EdgePattern) -> (u32, Option<u32>) {
    if edge.questioned {
        (0, Some(1))
    } else if edge.min_hops.is_none() && edge.max_hops.is_none() {
        (1, Some(1))
    } else {
        (edge.min_hops.unwrap_or(1), edge.max_hops)
    }
}
