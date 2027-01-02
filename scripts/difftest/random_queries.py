"""Random search: random GQL and Cypher queries, each checked against its right answer.

The queries mix what the written tests rarely put together: OPTIONAL MATCH and null nodes,
subqueries in every place, names given again, unions, grouping, named paths, more rows
than one chunk holds, and writes behind all of these. `query_answers.py` works out the right
answer from openCypher and ISO GQL, so no earlier release decides what is right.

    # What CI runs: the seeds below, with the grafeo this interpreter imports
    python scripts/difftest/difftest.py random

    # Before a release, and after a change to the planner or an operator: other seeds
    python scripts/difftest/difftest.py random --seeds 101 102 103 --count 20000

    # One query of a run again; a failure prints this command
    python scripts/difftest/difftest.py random --seeds 7 --only 123

A failure prints the shortest query that is still wrong, the graph as an INSERT, and the
right and the found rows. Fix it, or give its shape to `KNOWN_GAPS` with the issue; either
way it also becomes a named gtest, since another seed may not find it again.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from query_answers import (
    Edge,
    Graph,
    Node,
    State,
    TooLargeError,
    answer,
    properties,
    state_of,
)
from query_model import (
    CYPHER,
    EDGE,
    EDGES,
    FUNCTIONS,
    GQL,
    INT,
    NODE,
    NODES,
    PATH,
    Aggregate,
    Body,
    Compare,
    Comprehension,
    Count,
    EdgePattern,
    Exists,
    Expression,
    Function,
    GroupPattern,
    HasLabel,
    InvalidQueryError,
    IsNull,
    Item,
    Junction,
    ListOf,
    Literal,
    Match,
    Name,
    NodePattern,
    Not,
    Order,
    PathPattern,
    PatternPredicate,
    Projection,
    Property,
    Query,
    Scope,
    Size,
    UnionCall,
    Unwind,
    Write,
    kinds_of,
    names_in,
    render,
    scope_after,
    smaller,
    walk,
)  # fmt: skip

SEEDS = (1, 2, 3, 4)
COUNT = 3_000
QUERIES_PER_GRAPH = 40
NODE_NAMES, EDGE_NAMES, VALUES = "abcdf", ("e1", "e2", "e3"), "xy"
GROUP_NAMES = ("g0", "g1", "g2", "g3", "g4", "g5")
EDGE_CONDITIONS = 0.06  # how often an edge has its own WHERE
NAMED_NODES = 0.5  # how often a node in a repeated group has a name
AFTER_A_CHANGE = ", again after"
NUMBER = "u"  # the row number in the theme `many`, read only by its own MATCH


@dataclass(frozen=True)
class Gap:
    """A query that is refused today and should run one day: one of this `shape` whose error
    holds `error` does not fail the run. `example` must still be refused; when it runs, the
    entry has to go. A query that is rightly refused is `InvalidQueryError` in `query_model.py`."""

    error: str
    shape: Callable[[Query], bool]
    issue: str
    language: str
    example: str

    def covers(self, query: Query, message: str) -> bool:
        return (
            query.language == self.language
            and self.error in message
            and self.shape(query)
        )


def sorts_by_a_comprehension(query: Query) -> bool:
    return any(
        isinstance(part, Order)
        and any(isinstance(inner, Comprehension) for inner in walk(part.key))
        for part in walk(query)
    )


def long_group_beside_a_path(query: Query) -> bool:
    """A group of two edges, or of a repeated one, in a MATCH with another path."""
    return any(
        isinstance(part, Body)
        and len(part.paths) > 1
        and any(
            isinstance(edge, GroupPattern)
            and (len(edge.path.edges) > 1 or edge.path.edges[0].length)
            for path in part.paths
            for edge in path.edges
        )
        for part in walk(query)
    )


def condition_beside_a_group(query: Query) -> bool:
    """A MATCH with a group and with a condition or a value in an element."""
    return any(
        isinstance(part, Body)
        and any(isinstance(e, GroupPattern) for path in part.paths for e in path.edges)
        and any(
            node.condition is not None or node.value is not None
            for path in part.paths
            for node in path.nodes
        )
        for part in walk(query)
    )


def subquery_in_a_part(query: Query) -> bool:
    """A repeated edge or a group with a subquery in one of its conditions."""
    return any(
        (
            isinstance(part, GroupPattern)
            or isinstance(part, EdgePattern)
            and part.length
        )
        and any(isinstance(inner, Body) for inner in walk(part))
        for part in walk(query)
    )


def with_clauses(query: Query) -> Iterator[tuple[Projection, set[str], set[str]]]:
    """Each WITH, the names it drops, and those that only an earlier WITH dropped."""
    scope: Scope = {}
    gone: set[str] = set()
    for clause in query.clauses:
        after = scope_after(clause, scope, query.language)
        gone -= after.keys()
        if isinstance(clause, Projection):
            yield clause, scope.keys() - after.keys(), set(gone)
        gone |= scope.keys() - after.keys()
        scope = after


def filters_after_a_limit(query: Query) -> bool:
    """A WHERE behind an ORDER BY or LIMIT that names a variable its WITH drops."""
    return any(
        (part.order is not None or part.limit is not None)
        and bool(names_in(part.where) & dropped)
        for part, dropped, _ in with_clauses(query)
    )


def group_in_a_sort_key(query: Query) -> bool:
    """A WITH * whose sort key has a repeated group and a name an earlier WITH dropped."""
    return any(
        part.star
        and any(isinstance(inner, GroupPattern) for inner in walk(part.order))
        and bool(names_in(part.order) & gone)
        for part, _, gone in with_clauses(query)
    )


KNOWN_GAPS: tuple[Gap, ...] = (
    Gap(
        "a pattern comprehension is not supported here yet",
        sorts_by_a_comprehension,
        "fix in 0.6.7",
        CYPHER,
        "MATCH (a) RETURN a.k AS r ORDER BY size([()-[]->() | r])",
    ),
    # The same gap: the names of the comprehension are looked up in the row first
    Gap(
        "Undefined variable",
        sorts_by_a_comprehension,
        "fix in 0.6.7",
        CYPHER,
        "MATCH (a) WITH a ORDER BY size([()-[]->(b) | b.v]) RETURN a.k AS r",
    ),
    Gap(
        "ORDER BY reads",
        sorts_by_a_comprehension,
        "fix in 0.6.7",
        CYPHER,
        "MATCH (a) WITH DISTINCT a ORDER BY size([(c)-[]->() | c.v]) RETURN a.k AS r",
    ),
    Gap(
        "Undefined variable",
        filters_after_a_limit,
        "fix in 0.6.7",
        CYPHER,
        "MATCH (a), (b) WITH a LIMIT 1 WHERE EXISTS { MATCH (b) } RETURN a.k AS r",
    ),
    Gap(
        "Undefined variable",
        filters_after_a_limit,
        "fix in 0.6.7",
        GQL,
        "MATCH (a), (b) WITH a LIMIT 1 WHERE EXISTS { MATCH (b) } RETURN a.k AS r",
    ),
    Gap(
        "is already declared outside the CALL subquery",
        long_group_beside_a_path,
        "fix in 0.6.7",
        GQL,
        "MATCH (a) OPTIONAL MATCH (), (a) (()-[]->()-[]->()){0,1} () RETURN a.k AS r",
    ),
    Gap(
        "a condition in a parenthesized path pattern that reads",
        condition_beside_a_group,
        "fix in 0.6.7",
        GQL,
        "MATCH () (()-[]->()){2,3} (a WHERE b.v IS NULL), (b) RETURN a.k AS r",
    ),
    Gap(
        "is supported here only when it follows one edge from a variable",
        subquery_in_a_part,
        "fix in 0.6.7",
        GQL,
        "MATCH ()-[e WHERE COUNT { MATCH () } = 2]->{1,2}() RETURN count(*) AS r",
    ),
    # After WITH *, a name that an earlier WITH dropped still counts as bound
    Gap(
        "is bound outside it too",
        group_in_a_sort_key,
        "fix in 0.6.7",
        GQL,
        "MATCH (g1) WITH g1.k AS k WITH * ORDER BY EXISTS { MATCH ({k: 0}) ((g1)-[]->()){2,2} () } RETURN k AS r",
    ),
)

# --- Making queries -------------------------------------------------------------------------


class Maker:
    """Makes one query of a theme. It may make a tree that is no query: the caller asks
    `kinds_of` and takes the next one."""

    def __init__(self, choose: random.Random, language: str, theme: str):
        self.choose = choose
        self.language = language
        self.theme = theme

    def chance(self, probability: float) -> bool:
        return self.choose.random() < probability

    # Patterns

    def node(self, scope: Scope) -> NodePattern:
        bound = [name for name, kind in scope.items() if kind == NODE]
        free = [name for name in NODE_NAMES if name not in scope]
        name = None
        if not self.chance(0.2):
            if bound and (self.chance(0.55) or not free):
                name = self.choose.choice(bound)
            elif free:
                name = self.choose.choice(free)
        if name:
            scope[name] = NODE
        return NodePattern(
            name,
            self.choose.choice("PC") if self.chance(0.2) else None,
            Literal(self.choose.choice([1, 2])) if self.chance(0.08) else None,
        )

    def edge(
        self,
        scope: Scope,
        used: set[str],
        plain: bool = False,
    ) -> EdgePattern:
        name = length = None
        if not plain and self.chance(0.2):
            free = [
                e for e in EDGE_NAMES if e not in used and scope.get(e, EDGE) == EDGE
            ]
            name = self.choose.choice(free) if free else None
        if (
            name is None
            and self.chance(0.1)
            or self.theme == "paths"
            and self.chance(0.2)
        ):
            length = self.choose.choice([(1, 2), (0, 1), (1, 3), (2, 2), (0, 2)])
            if name in scope:
                name = None
        value = Literal(self.choose.choice([1, 2])) if self.chance(0.05) else None
        condition = None
        if self.language == GQL and not plain and self.chance(EDGE_CONDITIONS):
            free = [e for e in EDGE_NAMES if e not in used and e not in scope]
            name = name or (self.choose.choice(free) if free else None)
            if name:
                value, condition = None, self.own_condition({name: EDGE}, scope)
        if name:
            scope[name] = EDGES if length else EDGE
            used.add(name)
        return EdgePattern(
            self.choose.choice(">><<-"),
            name,
            self.choose.choice("KKL") if self.chance(0.35) else None,
            value,
            length,
            condition,
        )

    def map_value(self) -> Expression | None:
        """`{v: 1}` for an element of a group, now and then."""
        return Literal(self.choose.choice([1, 2])) if self.chance(0.05) else None

    def own_condition(self, own: Scope, scope: Scope) -> Expression:
        """The WHERE of an edge or a group: of its own elements, of what stands before it
        too, or now and then with a subquery."""
        if self.chance(0.4):
            depth = 2 if self.chance(0.3) else 3
            single = {n: kind for n, kind in scope.items() if kind in (NODE, EDGE)}
            return self.condition({**single, **own}, depth)
        read = Property(self.choose.choice(list(own)), "v")
        other = Literal(self.choose.choice([1, 2]))
        return Compare(self.choose.choice(["=", "<>", "<", ">"]), read, other)

    def group(self, scope: Scope) -> GroupPattern:
        """A group of one to three edges, repeated or not, with names for some nodes."""
        free = [name for name in GROUP_NAMES if name not in scope]
        hops = self.choose.choice([1, 1, 1, 2, 2, 3])
        nodes = []
        for _ in range(hops + 1):
            name = free.pop(0) if free and self.chance(NAMED_NODES) else None
            label = self.choose.choice("PC") if self.chance(0.1) else None
            nodes.append(NodePattern(name, label, self.map_value()))
        edges = []
        for _ in range(hops):
            repeated = hops < 3 and self.chance(0.25)
            name = (
                free.pop() if free and self.chance(0.6 if repeated else 0.3) else None
            )
            edges.append(
                EdgePattern(
                    self.choose.choice(">><-"),
                    name,
                    type=self.choose.choice("KKL") if self.chance(0.2) else None,
                    length=self.choose.choice([(1, 1), (0, 1), (1, 2), (2, 2)])
                    if repeated
                    else None,
                )
            )
            if name and self.chance(0.5 if repeated else 0.3):
                turn = {node.name: NODE for node in nodes if node.name}
                condition = self.own_condition({name: EDGE}, {**scope, **turn})
                edges[-1] = replace(edges[-1], condition=condition)
            else:
                edges[-1] = replace(edges[-1], value=self.map_value())
        repeats = any(edge.length for edge in edges)
        group = GroupPattern(
            PathPattern(tuple(nodes), tuple(edges)),
            self.choose.choice(
                [None, (0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
                + [(2, 3)] * (hops < 3 and not repeats)
            ),
        )
        if self.chance(0.2):
            inside = group.kinds_inside
            lists = [name for name, kind in inside.items() if kind == EDGES]
            single = {n: kind for n, kind in inside.items() if n not in lists}
            if lists and self.chance(0.7):
                size = Function("size", self.choose.choice(lists))
                number = Literal(self.choose.choice([1, 2]))
                where = Compare(self.choose.choice(["=", "<", ">"]), size, number)
                group = replace(group, where=where)
            elif single:
                group = replace(group, where=self.own_condition(single, scope))
        scope |= group.kinds
        return group

    def body(
        self,
        scope: Scope,
        depth: int,
        condition: float = 0.5,
        most: int = 1,
        hops: tuple[int, ...] = (0, 1, 1, 1, 2, 2, 3),
        named_paths: bool = False,
    ) -> tuple[Body, Scope]:
        outer = {name: kind for name, kind in scope.items() if kind in (NODE, EDGE)}
        scope = dict(scope)
        used: set[str] = set()
        paths = []
        for _ in range(self.choose.choice([1, 1, 1, most, most] if most > 1 else [1])):
            nodes = [self.node(scope)]
            edges: list[EdgePattern | GroupPattern] = []
            # A group beside another edge of its path is a syntax error in Grafeo
            repeats = 0.5 if self.theme == "repeats" else 0.03
            alone = self.language == GQL and self.chance(repeats)
            if alone:
                edges.append(self.group(scope))
                nodes.append(self.node(scope))
            for _ in range(0 if alone else self.choose.choice(hops)):
                edges.append(self.edge(scope, used))
                nodes.append(self.node(scope))
            if self.theme == "conditions" and outer:
                nodes = [self.reads_row(node, outer) for node in nodes]
                edges = [
                    edge
                    if isinstance(edge, GroupPattern)
                    else self.reads_row(edge, outer)
                    for edge in edges
                ]
            path = PathPattern(tuple(nodes), tuple(edges))
            if named_paths and edges and "p" not in scope and self.chance(0.6):
                path = replace(path, name="p")
                scope["p"] = PATH
            paths.append(path)
        if self.theme == "conditions" and self.language == GQL:
            paths = [
                replace(
                    path, nodes=tuple(self.with_condition(n, scope) for n in path.nodes)
                )
                for path in paths
            ]
        where = self.condition(scope, depth + 1) if self.chance(condition) else None
        return Body(tuple(paths), where), scope

    def reads_row(self, part: Any, outer: Scope) -> Any:
        if not self.chance(0.2):
            return part
        return replace(
            part, value=Property(self.choose.choice(list(outer)), self.key())
        )

    def with_condition(self, node: NodePattern, scope: Scope) -> NodePattern:
        if node.name is None or node.value is not None or not self.chance(0.15):
            return node
        return replace(node, condition=self.condition(scope, 2))

    # Expressions

    def key(self) -> str:
        return self.choose.choice("vvk")

    def number(self, scope: Scope) -> Expression:
        """A number of the row that is there without a subquery."""
        readable = [
            n for n, kind in scope.items() if kind in (NODE, EDGE, INT) and n != NUMBER
        ]
        if not readable:
            return Literal(1)
        name = self.choose.choice(readable)
        return Name(name) if scope[name] == INT else Property(name, self.key())

    def subquery(self, scope: Scope, depth: int) -> Expression:
        most = 2 if self.chance(0.3) else 1
        if self.language == CYPHER and self.chance(0.2):
            return Size(self.comprehension(scope, depth))
        body, _ = self.body(scope, depth, most=most)
        return self.choose.choice([Exists, Count])(body)

    def comprehension(self, scope: Scope, depth: int) -> Comprehension:
        body, inner = self.body(scope, depth, hops=(1, 1, 2))
        return Comprehension(body.paths[0], self.number(inner), body.where)

    def predicate(self, scope: Scope) -> Expression:
        names = [name for name, kind in scope.items() if kind == NODE]
        nodes = [NodePattern(self.choose.choice(names))]
        edges = []
        for _ in range(self.choose.choice([1, 1, 2])):
            edges.append(self.edge({}, set(), plain=True))
            name = self.choose.choice(names) if self.chance(0.4) else None
            nodes.append(
                NodePattern(
                    name, self.choose.choice("PC") if self.chance(0.2) else None
                )
            )
        if self.chance(0.3):
            nodes.reverse()
            edges.reverse()
        return PatternPredicate(PathPattern(tuple(nodes), tuple(edges)))

    def condition(self, scope: Scope, depth: int = 0) -> Expression:
        part = self.choose.random()
        nodes = [name for name, kind in scope.items() if kind == NODE]
        if part < 0.2 and depth < 4:
            operator = self.choose.choice(["AND", "AND", "OR"])
            return Junction(
                operator,
                self.condition(scope, depth + 1),
                self.condition(scope, depth + 1),
            )
        if part < 0.3 and depth < 4:
            return Not(self.condition(scope, depth + 1))
        if part < 0.55 and depth < 3:
            exists = Exists(
                self.body(scope, depth, most=2 if self.chance(0.3) else 1)[0]
            )
            return Not(exists) if self.chance(0.4) else exists
        if part < 0.62 and depth < 3:
            count = Count(self.body(scope, depth)[0])
            return Compare(
                self.choose.choice("=><"), count, Literal(self.choose.choice([0, 1, 2]))
            )
        if part < 0.72 and self.language == CYPHER and nodes:
            predicate = self.predicate(scope)
            return Not(predicate) if self.chance(0.4) else predicate
        number = self.number(scope)
        if part < 0.82 and not isinstance(number, Literal):
            return IsNull(number, self.chance(0.33))
        if part < 0.88 and nodes:
            return HasLabel(self.choose.choice(nodes), self.choose.choice("PC"))
        other = (
            self.number(scope)
            if self.chance(0.5)
            else Literal(self.choose.choice([1, 1, 2, 3]))
        )
        return Compare(self.choose.choice(["=", "=", "<>", "<", ">"]), number, other)

    # Clauses

    def names(self, scope: Scope) -> list[Item]:
        """The names a WITH keeps. In the theme `names` it renames them, also to a name
        that another one had."""
        kept = [name for name in scope if name == NUMBER or self.chance(0.8)]
        given = list(kept)
        if self.theme == "names":
            for i, name in enumerate(kept):
                if name != NUMBER and self.chance(0.5):
                    given[i] = self.choose.choice(
                        NODE_NAMES if scope[name] == NODE else [*NODE_NAMES, *VALUES]
                    )
            if len(kept) > 1 and self.chance(0.3):
                given[0], given[1] = kept[1], kept[0]
        return [Item(new, Name(old)) for new, old in zip(given, kept, strict=True)]

    def aggregate(self, scope: Scope) -> Aggregate:
        function = self.choose.choice(
            ["count(*)", "count", "count", "sum", "min", "max", "collect"]
        )
        if function == "count(*)":
            return Aggregate("count")
        part = self.choose.random()
        operand = self.number(scope) if part < 0.6 else self.subquery(scope, 2)
        names = [name for name in scope if name != NUMBER]
        if part > 0.9 and function == "count" and names:
            operand = Name(self.choose.choice(names))
        return Aggregate(function, operand, self.chance(0.25))

    def with_clause(self, scope: Scope) -> Projection:
        free = [name for name in VALUES if name not in scope]
        items = self.names(scope)
        taken = {item.name for item in items}
        added = self.choose.choice([None, None, "aggregate", "value"])
        if self.theme == "groups":
            added = self.choose.choice(["aggregate", "aggregate", "both"])
        if added in ("value", "both") and free:
            plain = added == "both" and self.chance(0.5)
            value = self.number(scope) if plain else self.subquery(scope, 2)
            items.append(Item(free[0], value))
        if added in ("aggregate", "both"):
            left = [name for name in free if name not in {item.name for item in items}]
            if left:
                items.append(Item(left[0], self.aggregate(scope)))
        star = added is None and self.chance(0.7 if self.theme == "repeats" else 0.3)
        if star:
            items = []
        grouped = any(isinstance(item.value, Aggregate) for item in items)
        clause = Projection(
            tuple(items), star, not grouped and self.chance(0.5 if star else 0.15)
        )
        if NUMBER not in scope and self.chance(0.4 if self.theme == "order" else 0.08):
            clause = replace(clause, order=self.order(clause, scope))
            if self.chance(0.8):
                clause = replace(clause, limit=self.choose.choice([1, 2, 3]))
        if self.chance(0.6):
            # In Cypher it may read what the WITH drops: `kinds_of` refuses the others.
            before = scope if self.language == CYPHER and self.chance(0.5) else {}
            after = {**before, **self.after(clause, scope)}
            clause = replace(
                clause, where=self.condition(after or dict.fromkeys(taken, INT))
            )
            if grouped and self.chance(0.5):
                clause = replace(clause, where=self.compares_columns(clause, scope))
        return clause

    def compares_columns(self, clause: Projection, scope: Scope) -> Expression | None:
        """A condition over an aggregate and another column of the WITH."""
        after = self.after(clause, scope)
        aggregates = [
            item.name
            for item in clause.items
            if isinstance(item.value, Aggregate) and after.get(item.name) == INT
        ]
        others = {
            name: kind
            for name, kind in after.items()
            if name not in aggregates and name != NUMBER
        }
        number = self.number(others)
        if not aggregates or isinstance(number, Literal):
            return clause.where
        compare = Compare(
            self.choose.choice(["=", "<>", "<", ">"]), number, Name(aggregates[0])
        )
        return Not(compare) if self.chance(0.2) else compare

    def after(self, clause: Projection, scope: Scope) -> Scope:
        try:
            return scope_after(
                replace(clause, order=None, where=None), scope, self.language
            )
        except InvalidQueryError:
            return {}

    def order(self, clause: Projection, scope: Scope) -> Order:
        after = {**scope, **self.after(clause, scope)}
        return Order(
            self.subquery(after, 2) if self.chance(0.6) else self.number(after),
            self.chance(0.5),
        )

    def union(self, scope: Scope) -> UnionCall | None:
        body, inner = self.body(scope, 2, condition=0.3)
        new = [
            name for name, kind in inner.items() if kind == NODE and name not in scope
        ]
        if not new:
            return None
        parts = [body, None]
        self.choose.shuffle(parts)
        return UnionCall(self.choose.choice(new), tuple(parts))

    def many_rows(self) -> list:
        """Rows for more than one chunk: 700 alike, or a node that is null for the first
        or for the last 2,500 of them."""
        kind = self.choose.choice(["alike", "null first", "null last"])
        if kind == "alike":
            return [Unwind(NUMBER, (1,), (1, 700))]
        span = (-2500, 5) if kind == "null first" else (0, 2505)
        is_number = Compare("=", Property("a", "k"), Name(NUMBER))
        body = Body((PathPattern((NodePattern("a"),)),), is_number)
        # A graph has five nodes at most, and `Runner.change` adds one.
        return [
            Unwind(NUMBER, (0, 1, 2, 3, 4, 5, 99), span),
            Match(body, optional=True),
        ]

    def query(self) -> Query:
        clauses: list = self.many_rows() if self.theme == "many" else []
        scope: Scope = {}
        for clause in clauses:
            scope = scope_after(clause, scope, self.language)
        for _ in range(self.choose.choice([1, 2, 2, 3, 3, 4])):
            part = self.choose.random()
            clause: Any = None
            named_paths = self.theme == "paths"
            if self.theme == "unions" and self.chance(0.4):
                clause = self.union(scope)
            elif self.theme == "repeats" and scope and self.chance(0.4):
                clause = self.with_clause(scope)
            elif part < (0.25 if clauses else 0.75):
                body, _ = self.body(scope, 0, 0.45, 2, named_paths=named_paths)
                clause = Match(body)
            elif part < (0.7 if clauses else 0.85):
                body, _ = self.body(scope, 0, 0.45, 2, named_paths=named_paths)
                clause = Match(body, optional=True)
            elif part < 0.82 or not scope:
                free = [name for name in VALUES if name not in scope]
                values = self.choose.choice(
                    [(1, None), (1, 2), (None,), (1, 1, None), (2, None, 3)]
                )
                clause = Unwind(free[0], values) if free else None
            else:
                clause = self.with_clause(scope)
            if clause is not None:
                clauses.append(clause)
                scope = scope_after(clause, scope, self.language)
        end = self.write(scope) if self.theme == "writes" else self.end(scope)
        return Query(self.language, tuple(clauses), end)

    def column(self, name: str, scope: Scope) -> Expression:
        """What a RETURN shows of a name."""
        kind = scope[name]
        functions = [
            function
            for function, (kinds, _, _, cypher_only) in FUNCTIONS.items()
            if kind in kinds and (self.language == CYPHER or not cypher_only)
        ]
        if kind in (PATH, NODES, EDGES) or kind in (NODE, EDGE) and self.chance(0.15):
            return Function(self.choose.choice(functions), name)
        return Property(name, "k") if kind in (NODE, EDGE) else Name(name)

    def end(self, scope: Scope) -> Projection:
        shown = [name for name in scope if name != NUMBER][:6]
        values = [self.column(name, scope) for name in shown]
        if self.theme == "groups" or self.chance(0.1):
            simple = [v for v in values if isinstance(v, (Property, Name))]
            values = self.choose.sample(
                simple, min(len(simple), self.choose.choice([0, 1, 1, 2]))
            )
            if self.chance(0.5):
                values.append(self.subquery(scope, 2))
            values += [
                self.aggregate(scope) for _ in range(self.choose.choice([1, 1, 2]))
            ]
            self.choose.shuffle(values)
        elif self.chance(0.35) or not values:
            values.append(self.subquery(scope, 1))
            if self.chance(0.2):
                values[-1] = ListOf(
                    (self.number(scope), Literal(None), self.number(scope))
                )
            elif self.language == CYPHER and self.chance(0.3):
                values[-1] = self.comprehension(scope, 2)
        names = [f"r{i}" for i in range(len(values))]
        if self.theme == "names":
            free = list(NODE_NAMES)
            self.choose.shuffle(free)
            names = [
                free.pop() if free and self.chance(0.5) else name for name in names
            ]
        items = tuple(
            Item(name, value) for name, value in zip(names, values, strict=True)
        )
        end = Projection(items, distinct=self.chance(0.08))
        if self.chance(0.7 if self.theme in ("order", "names") else 0.05):
            end = replace(end, order=self.order(end, scope))
            if self.chance(0.6):
                end = replace(end, limit=self.choose.choice([1, 1, 2, 3]))
        return end

    def write(self, scope: Scope) -> Write:
        elements = [name for name, kind in scope.items() if kind in (NODE, EDGE)]
        nodes = [name for name in elements if scope[name] == NODE]
        if not elements:
            raise InvalidQueryError
        one = (self.choose.choice(elements),)
        part = self.choose.random()
        if part < 0.35:
            count = min(len(elements), self.choose.choice([1, 1, 1, 2]))
            return Write("delete", tuple(self.choose.sample(elements, count)))
        if part < 0.6:
            if self.chance(0.4):
                return Write("set", one, "v", Literal(self.choose.choice([1, 7])))
            return Write("set", one, "w", self.number(scope))
        if part < 0.67:
            return Write("remove", one, "v")
        if part < 0.75 and nodes:
            return Write("label", (self.choose.choice(nodes),))
        if part < 0.85:
            return Write("create", value=self.number(scope))
        if part < 0.94 or not nodes:
            return Write("merge", value=self.number(scope))
        return Write("connect", (self.choose.choice(nodes), self.choose.choice(nodes)))


# Theme: how often it comes up
THEMES = {
    "plain": 4, "conditions": 2, "writes": 4, "unions": 2, "many": 1, "names": 3, "groups": 3,
    "order": 2, "paths": 3, "repeats": 2,
}  # fmt: skip


def make(seed: int, number: int, theme: str | None = None) -> Query:
    """The query of this number; the same for the same seed on every machine."""
    choose = random.Random(f"{seed}:{number}")
    drawn = choose.choices(list(THEMES), list(THEMES.values()))[0]
    language = choose.choice([GQL, CYPHER])
    while True:
        try:
            query = Maker(choose, language, theme or drawn).query()
            kinds_of(query)
        except InvalidQueryError:
            continue
        return query


# --- Running queries ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """`ok`, `open` (no fixed answer, or too large), `gap` (a known refusal), `refused`,
    or `wrong`."""

    kind: str
    found: str = ""
    right: str = ""

    @property
    def fails(self) -> bool:
        return self.kind in ("wrong", "refused")


def add_indexes(database: Any) -> None:
    for key in "vk":
        database.create_property_index(key)


class Runner:
    """Runs queries on one graph. `open_database` gives an empty database; `before` is told
    the text of each query before it runs. `indexed`: with an index on each property."""

    def __init__(
        self,
        open_database: Callable[[], Any],
        graph: Graph,
        before: Callable[[str], None] = lambda text: None,
        indexed: bool = False,
    ):
        self.open_database = open_database
        self.graph = graph
        self.before = before
        self.indexed = indexed
        self.database = self.filled()

    def filled(self) -> Any:
        database = self.open_database()
        database.execute(self.graph.insert())
        if self.indexed:
            add_indexes(database)
        return database

    def change(self, choose: random.Random) -> str:
        """Changes the database between two runs of a query, and says how: a plan or an
        answer kept from before it must not come back."""
        if choose.random() < 0.5:
            add_indexes(self.database)
            return "a new index"
        end = len(self.graph.nodes)
        node = Node(["P"], choose.choice([1, 2, None]))
        edge = Edge(choose.randrange(end), end, "K", choose.choice([1, None]))
        self.database.execute(
            f"MATCH (a {{k: {edge.source}}}) INSERT (a)-[:K {properties(len(self.graph.edges), edge.v)}]->"
            f"(:P {properties(end, node.v)})"
        )
        self.graph = Graph([*self.graph.nodes, node], [*self.graph.edges, edge])
        return "an INSERT"

    def run(self, query: Query, parameters: bool = False) -> Outcome:
        try:
            right = answer(query, self.graph)
        except (InvalidQueryError, TooLargeError):
            return Outcome("open")
        values: dict[str, int] | None = {} if parameters else None
        text = render(query, values)
        writes = isinstance(query.end, Write)
        database = self.filled() if writes else self.database
        execute = database.execute if query.language == GQL else database.execute_cypher
        self.before(
            f"({query.language}): {text}" + (f"  with {values}" if values else "")
        )
        try:
            found: Any = [
                dict(row)
                for row in (execute(text, values) if values else execute(text))
            ]
        except (KeyboardInterrupt, SystemExit):
            raise
        # A Rust panic raises pyo3's PanicException, which is no Exception.
        except BaseException as error:  # noqa: BLE001
            message = str(error)
            known = any(gap.covers(query, message) for gap in KNOWN_GAPS)
            return Outcome("gap" if known else "refused", message.strip(), right.show())
        if writes:
            found = state_of(database.execute_cypher)
        if right.fits(found):
            return Outcome("ok")
        shown = (
            found.show()
            if isinstance(found, State)
            else str([list(r.values()) for r in found])
        )
        return Outcome("wrong", shown, right.show())

    def shortest(
        self, query: Query, outcome: Outcome, parameters: bool
    ) -> tuple[Query, Outcome]:
        """The shortest query that still fails in the same way."""

        def size(tree: Query) -> tuple[int, int]:
            text = render(tree)
            return text.count("OPTIONAL"), len(text)

        while True:
            for less in smaller(query):
                try:
                    kinds_of(less)
                    if size(less) >= size(query):
                        continue
                except InvalidQueryError:
                    continue
                again = self.run(less, parameters)
                if again.kind == outcome.kind and (
                    again.kind == "wrong" or again.found[:45] == outcome.found[:45]
                ):
                    query, outcome = less, again
                    break
            else:
                return query, outcome


def other_numbers(query: Query, choose: random.Random) -> Query:
    """The query with another number in place of each one: the same text once the
    numbers are parameters."""

    def change(part: Any) -> Any:
        if isinstance(part, Literal) and part.value is not None:
            return Literal(choose.choice([1, 2, 3]))
        if isinstance(part, tuple):
            return tuple(change(item) for item in part)
        if isinstance(part, Unwind) or not hasattr(part, "__dataclass_fields__"):
            return part
        return replace(
            part, **{n: change(getattr(part, n)) for n in part.__dataclass_fields__}
        )

    return change(query)


def again(seed: int, number: int) -> str:
    """The command that runs one query of a seed again."""
    return f"python scripts/difftest/difftest.py random --seeds {seed} --only {number}"


@dataclass(frozen=True)
class Failure:
    seed: int
    number: int
    query: Query
    outcome: Outcome
    graph: Graph
    note: str = ""

    def __str__(self) -> str:
        text = render(self.query)
        execute = "execute" if self.query.language == GQL else "execute_cypher"
        return "\n".join(
            [
                f"{self.outcome.kind} ({self.query.language}{self.note}): {text}",
                f"    graph  {self.graph.insert()}",
                f"    right  {self.outcome.right[:600]}",
                f"    found  {self.outcome.found[:600]}",
                f"    again  {again(self.seed, self.number)}   (by hand: db.{execute})",
            ]
        )


def search(
    open_database: Callable[[], Any],
    seed: int,
    numbers: range | list[int],
    theme: str | None = None,
    shorten: bool = True,
    trace: Path | None = None,
) -> tuple[Counter[str], list[Failure]]:
    """Runs the queries of a seed. One in four also runs with its numbers as parameters, and
    then again as the same text with other numbers; one in ten runs twice on a database of
    its own, with an INSERT or a new index in between. Both find a plan kept too long.
    `trace` always holds the query that runs, for a crash that ends the process."""
    tally: Counter[str] = Counter()
    failures: list[Failure] = []
    runner: Runner | None = None
    running: Runner | None = None
    graph_number = None

    def before(text: str) -> None:
        if trace and running:
            insert = running.graph.insert()
            trace.write_text(
                f"{text}\n    graph  {insert}\n    again  {again(seed, number)}",
                encoding="utf-8",
            )

    for number in numbers:
        if number // QUERIES_PER_GRAPH != graph_number:
            graph_number = number // QUERIES_PER_GRAPH
            choose = random.Random(f"{seed}:graph:{graph_number}")
            graph = Graph.at_random(choose)
            runner = Runner(open_database, graph, before, choose.random() < 0.3)
        assert runner is not None
        query = make(seed, number, theme)
        choose = random.Random(f"{seed}:{number}:again")
        plan = [(runner, query, False, "")]
        if choose.random() < 0.25:
            other = other_numbers(query, choose)
            plan.append((runner, query, True, ", numbers as parameters"))
            plan.append((runner, other, True, ", the same text with other numbers"))
        if choose.random() < 0.1 and not isinstance(query.end, Write):
            own = Runner(open_database, runner.graph, before)
            plan.append((own, query, False, ", on a database of its own"))
            plan.append((own, query, False, AFTER_A_CHANGE))
        for running, tree, parameters, note in plan:  # noqa: B007, `before` reads it
            if note == AFTER_A_CHANGE:
                note = f"{note} {running.change(choose)}"
            if running.indexed:
                note += ", with an index on v and k"
            outcome = running.run(tree, parameters)
            tally[outcome.kind] += 1
            if outcome.fails:
                if shorten:
                    tree, outcome = running.shortest(tree, outcome, parameters)
                failures.append(
                    Failure(seed, number, tree, outcome, running.graph, note)
                )
                break
    return tally, failures


def gaps_that_run(
    open_database: Callable[[], Any], before: Callable[[str], None] = lambda text: None
) -> list[Gap]:
    """The known gaps that are gone: their example is no longer refused in that way."""
    gone = []
    for gap in KNOWN_GAPS:
        database = open_database()
        before(f"({gap.language}): {gap.example}")
        try:
            (database.execute if gap.language == GQL else database.execute_cypher)(
                gap.example
            )
        except Exception as error:  # noqa: BLE001
            if gap.error in str(error):
                continue
        gone.append(gap)
    return gone


def run_seed(options: argparse.Namespace, seed: int) -> int:
    """Runs one seed in this process: 0 when nothing failed, else 1."""
    import grafeo

    warnings.simplefilter(
        "ignore"
    )  # the notifications of a query are no part of its answer
    numbers = options.only or range(options.count)
    tally, failures = search(
        grafeo.GrafeoDB, seed, numbers, options.theme, trace=options.trace
    )
    print(
        f"seed {seed}:",
        ", ".join(f"{kind} {count}" for kind, count in sorted(tally.items())),
    )
    for failure in failures[: options.most]:
        print(f"\n{failure}")
    if len(failures) > options.most:
        print(f"\nand {len(failures) - options.most} more")
    return 1 if failures else 0


def run_gaps(trace: Path) -> int:
    """Runs the examples of the known gaps in this process: 1 when one is no longer refused."""
    import grafeo

    def before(text: str) -> None:
        trace.write_text(text, encoding="utf-8")

    gone = gaps_that_run(grafeo.GrafeoDB, before)
    for gap in gone:
        print(
            f"\nno longer refused, so take it out of KNOWN_GAPS ({gap.issue}): {gap.example}"
        )
    return 1 if gone else 0


def run_apart(command: list[str], trace: Path) -> int:
    """Runs `command` in a process of its own: a stack overflow or an abort ends that one,
    and this one still names the query, which `trace` holds."""
    code = subprocess.run(command, check=False).returncode
    if code in (0, 1) or not trace.exists():
        return code
    print(
        f"\ncrashed, exit code {code} {trace.read_text(encoding='utf-8')}", flush=True
    )
    return 1


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--count", type=int, default=COUNT, help="queries of each seed")
    parser.add_argument(
        "--only", type=int, nargs="+", help="these queries of the seeds"
    )
    parser.add_argument("--theme", choices=list(THEMES))
    parser.add_argument(
        "--most", type=int, default=20, help="failures to print of a seed"
    )
    # What a process of its own runs: one seed, or the known gaps
    parser.add_argument("--trace", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--gaps", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(arguments)
    if options.gaps:
        return run_gaps(options.trace)
    if options.trace:
        return run_seed(options, options.seeds[0])
    import grafeo

    print(f"grafeo {grafeo.__version__}", flush=True)
    # The last value of an option given twice counts.
    parts = [["--seeds", str(seed)] for seed in options.seeds]
    if not options.only:
        parts.append(["--gaps"])
    failed = False
    with tempfile.TemporaryDirectory() as folder:
        for number, part in enumerate(parts):
            trace = Path(folder, f"{number}.txt")
            command = [
                sys.executable,
                __file__,
                *arguments,
                *part,
                "--trace",
                str(trace),
            ]
            failed |= run_apart(command, trace) != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
