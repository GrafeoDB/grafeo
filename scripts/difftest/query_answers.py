"""The right answer of a query of the random search, from the standards and nothing else.

`Evaluator` runs a query clause by clause, row by row, as openCypher 9 and ISO/IEC 39075
define it, on a graph small enough for that. It shares no code or plan with Grafeo. The
places where the two languages differ are the properties of `Rules`, each with its source.
"""

from __future__ import annotations

import dataclasses
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from query_model import (
    BAG,
    CYPHER,
    EDGES,
    GQL,
    NODE,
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
    Junction,
    ListOf,
    Literal,
    Match,
    Name,
    NodePattern,
    Not,
    PathPattern,
    PatternPredicate,
    Projection,
    Property,
    Query,
    Size,
    UnionCall,
    Unwind,
    Write,
    filters_first,
    is_grouped,
    kinds_of,
    sees,
)  # fmt: skip


class TooLargeError(Exception):
    """The query takes the evaluator too many steps."""


class Element(NamedTuple):
    kind: str
    index: int


class Path(NamedTuple):
    nodes: tuple[int, ...]
    edges: tuple[int, ...]


Row = dict[str, Any]
STEPS = 400_000
ROWS = 1_500


@dataclass(frozen=True)
class Rules:
    """Where the languages differ."""

    language: str

    @property
    def repeats_edges(self) -> bool:
        """openCypher 9, "Uniqueness": a MATCH uses a relationship once. In Grafeo's GQL
        a pattern without a path mode is a WALK (ISO/IEC 39075, 16.4), which may repeat."""
        return self.language == GQL

    @property
    def where_sees_incoming(self) -> bool:
        """The WHERE of a WITH reads the names it drops: openCypher TCK, WithWhere7."""
        return self.language == CYPHER

    @property
    def nulls_are_largest(self) -> bool:
        """openCypher 9, "Orderability": null after every value. ISO/IEC 39075 leaves the
        place of nulls to the implementation, so no GQL query sorts by one."""
        return self.language == CYPHER

    @property
    def sum_of_nothing(self) -> int | None:
        """openCypher TCK, Aggregation: 0. ISO/IEC 39075, 20.9: null."""
        return 0 if self.language == CYPHER else None


# --- The graph ---------------------------------------------------------------------------


@dataclass
class Node:
    labels: list[str]
    v: int | None


@dataclass
class Edge:
    source: int
    target: int
    type: str
    v: int | None


def properties(k: int, v: int | None) -> str:
    return f"{{k: {k}}}" if v is None else f"{{k: {k}, v: {v}}}"


@dataclass
class Graph:
    """Nodes and edges with their index as `k` and a small number or nothing as `v`, so
    loops, parallel edges, cycles, lone nodes and missing values are all common."""

    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    @staticmethod
    def at_random(choose: random.Random) -> Graph:
        nodes = [
            Node(
                sorted(choose.sample(["P", "C"], choose.choice([0, 1, 1, 1, 2]))),
                choose.choice([1, 1, 2, 3, None]),
            )
            for _ in range(choose.randint(3, 5))
        ]
        edges = [
            Edge(
                choose.randrange(len(nodes)),
                choose.randrange(len(nodes)),
                choose.choice("KKL"),
                choose.choice([1, 2, None]),
            )
            for _ in range(choose.randint(3, 8))
        ]
        return Graph(nodes, edges)

    def insert(self) -> str:
        """One GQL statement that makes the graph."""

        parts = [
            f"(n{k}{':' if node.labels else ''}{'&'.join(node.labels)} {properties(k, node.v)})"
            for k, node in enumerate(self.nodes)
        ]
        parts += [
            f"(n{edge.source})-[:{edge.type} {properties(k, edge.v)}]->(n{edge.target})"
            for k, edge in enumerate(self.edges)
        ]
        return "INSERT " + ", ".join(parts)


# --- Reading ----------------------------------------------------------------------------------


class Evaluator:
    def __init__(self, graph: Graph, language: str):
        self.graph = graph
        self.rules = Rules(language)
        self.steps = 0

    def step(self) -> None:
        self.steps += 1
        if self.steps > STEPS:
            raise TooLargeError

    # Patterns

    def matches(self, row: Row, body: Body) -> Iterator[Row]:
        """The row with the names of the body, once for each match."""
        for found in self._paths(row, row, body.paths, frozenset()):
            # A condition in an element reads every name of its MATCH, as the WHERE does
            # (ISO/IEC 39075, 16.7), so it is tested on the whole match.
            conditions = [node.condition for path in body.paths for node in path.nodes]
            if all(
                c is None or self.value(c, found) is True
                for c in (*conditions, body.where)
            ):
                yield found

    def _paths(
        self, outer: Row, row: Row, paths: tuple[PathPattern, ...], used: frozenset[int]
    ) -> Iterator[Row]:
        if not paths:
            yield row
            return
        first, *rest = paths
        for index in range(len(self.graph.nodes)):
            start = self._bind(outer, row, first.nodes[0], index)
            if start is None:
                continue
            for end, taken, trace in self._walk(
                outer, start, first, 0, used, Path((index,), ())
            ):
                bound = {**end, first.name: trace} if first.name else end
                yield from self._paths(outer, bound, tuple(rest), taken)

    def _bind(self, outer: Row, row: Row, node: NodePattern, index: int) -> Row | None:
        """The row with the node under the name of the pattern, `None` where it cannot be.
        A name that is null is no node, so nothing matches it."""
        if not self._fits(outer, node, index):
            return None
        element = Element("node", index)
        if node.name is None or (node.name in row and row[node.name] == element):
            return row
        return None if node.name in row else {**row, node.name: element}

    def _fits(self, outer: Row, node: NodePattern, index: int) -> bool:
        self.step()
        found = self.graph.nodes[index]
        if node.label and node.label not in found.labels:
            return False
        return node.value is None or self._equal(node.value, outer, found.v)

    def _equal(self, wanted: Expression, outer: Row, value: int | None) -> bool:
        """`{v: wanted}`: null is equal to nothing."""
        expected = self.value(wanted, outer)
        return expected is not None and expected == value

    def _walk(
        self,
        outer: Row,
        row: Row,
        path: PathPattern,
        at: int,
        used: frozenset[int],
        trace: Path,
    ) -> Iterator[tuple[Row, frozenset[int], Path]]:
        if at == len(path.edges):
            yield row, used, trace
            return
        edge, node = path.edges[at], path.nodes[at + 1]
        known = {**outer, **row}
        for steps, taken, names in self._ways(known, trace.nodes[-1], edge, used):
            if any(row.get(name, value) != value for name, value in names.items()):
                continue
            bound = {**row, **names}
            end = steps[-1][1] if steps else trace.nodes[-1]
            following = self._bind(outer, bound, node, end)
            if following is not None:
                longer = Path(
                    trace.nodes + tuple(to for _, to in steps),
                    trace.edges + tuple(index for index, _ in steps),
                )
                yield from self._walk(outer, following, path, at + 1, taken, longer)

    def _hops(
        self, outer: Row, start: int, edge: EdgePattern, used: frozenset[int]
    ) -> Iterator[tuple[list[tuple[int, int]], frozenset[int]]]:
        """The ways over one edge pattern: (edge, node after it) for each edge taken."""
        low, high = edge.length or (1, 1)

        def go(at: int, steps: list, taken: frozenset[int]) -> Iterator:
            self.step()
            if len(steps) >= low:
                yield steps, taken
            if len(steps) == high:
                return
            for index, found in enumerate(self.graph.edges):
                if index in taken and not self.rules.repeats_edges:
                    continue
                if edge.type and edge.type != found.type:
                    continue
                if edge.value is not None and not self._equal(
                    edge.value, outer, found.v
                ):
                    continue
                if edge.condition is not None:
                    one = {**outer, edge.name: Element("edge", index)}
                    if self.value(edge.condition, one) is not True:
                        continue
                if edge.direction != "<" and found.source == at:
                    to = found.target
                elif edge.direction != ">" and found.target == at:
                    to = found.source
                else:
                    continue
                yield from go(to, [*steps, (index, to)], taken | {index})

        return go(start, [], used)

    def _ways(
        self,
        outer: Row,
        start: int,
        part: EdgePattern | GroupPattern,
        used: frozenset[int],
    ) -> Iterator[tuple[list[tuple[int, int]], frozenset[int], Row]]:
        """The ways over an edge or a group, as `_hops` gives them, with the names each binds."""
        if isinstance(part, GroupPattern):
            yield from self._turns(outer, start, part, used)
            return
        for steps, taken in self._hops(outer, start, part, used):
            edges = tuple(Element("edge", index) for index, _ in steps)
            names = {part.name: edges if part.length else edges[0]} if part.name else {}
            yield steps, taken, names

    def _turns(
        self, outer: Row, start: int, group: GroupPattern, used: frozenset[int]
    ) -> Iterator[tuple[list[tuple[int, int]], frozenset[int], Row]]:
        """The ways over a group. The last node of a turn is the first one of the next, and
        fits both patterns."""
        nodes, edges = group.path.nodes, group.path.edges
        low, high = group.length or (1, 1)
        inside = group.kinds_inside

        def holds(row: Row) -> bool:
            """The conditions of a turn: of each edge, and its own."""
            known = {**outer, **row}
            for edge in edges:
                if edge.condition is not None:
                    found = row[edge.name] if edge.length else (row[edge.name],)
                    for one in found:
                        asked = {**known, edge.name: one}
                        if self.value(edge.condition, asked) is not True:
                            return False
            return group.where is None or self.value(group.where, known) is True

        def turn(at: int, place: int, steps: list, taken: frozenset[int], row: Row):
            if not self._fits(outer, nodes[place], at):
                return
            if nodes[place].name:
                row = {**row, nodes[place].name: Element("node", at)}
            if place == len(edges):
                if holds(row):
                    yield steps, taken, row
                return
            # Its condition may read a node of the turn that comes later
            edge = dataclasses.replace(edges[place], condition=None)
            for more, after, names in self._ways(outer, at, edge, taken):
                end = more[-1][1] if more else at
                yield from turn(end, place + 1, steps + more, after, {**row, **names})

        def go(at: int, turns: int, steps: list, taken: frozenset[int], lists: Row):
            if turns >= low:
                yield steps, taken, lists
            if turns == high:
                return
            for more, after, row in turn(at, 0, [], taken, {}):
                end = more[-1][1] if more else at
                # A repeated edge in the group adds all its edges: one flat list
                longer = {
                    name: lists[name] + (new if inside[name] == EDGES else (new,))
                    for name, new in row.items()
                }
                yield from go(end, turns + 1, steps + more, after, longer)

        if group.length:
            return go(start, 0, [], used, dict.fromkeys(group.kinds, ()))
        return turn(start, 0, [], used, {})

    # Expressions

    def property(self, element: Element | None, key: str) -> int | None:
        if element is None:
            return None
        if key == "k":
            return element.index
        elements = self.graph.nodes if element.kind == "node" else self.graph.edges
        return elements[element.index].v

    def value(self, expression: Expression, row: Row) -> Any:
        self.step()
        match expression:
            case Literal(value):
                return value
            case Name(name):
                return row[name]
            case Property(name, key):
                return self.property(row[name], key)
            case Compare(operator, left, right):
                a, b = self.value(left, row), self.value(right, row)
                if a is None or b is None:
                    return None
                return {"=": a == b, "<>": a != b, "<": a < b, ">": a > b}[operator]
            case IsNull(operand, negated):
                return (self.value(operand, row) is None) != negated
            case HasLabel(name, label):
                element = row[name]
                return (
                    None
                    if element is None
                    else label in self.graph.nodes[element.index].labels
                )
            case Not(operand):
                value = self.value(operand, row)
                return None if value is None else not value
            case Junction(operator, left, right):
                decides = operator == "OR"
                values = (self.value(left, row), self.value(right, row))
                if decides in values:
                    return decides
                return None if None in values else not decides
            case Exists(body):
                return any(True for _ in self.matches(row, body))
            case Count(body):
                return sum(1 for _ in self.matches(row, body))
            case PatternPredicate(path):
                return any(True for _ in self.matches(row, Body((path,))))
            case Comprehension(path, value, where):
                return [
                    self.value(value, found)
                    for found in self.matches(row, Body((path,), where))
                ]
            case Size(operand):
                items = self.value(operand, row)
                return None if items is None else len(items)
            case Function(function, name):
                return self.function(function, row[name])
            case ListOf(items):
                return [self.value(item, row) for item in items]
        raise TypeError(expression)

    def function(self, function: str, value: Any) -> Any:
        if value is None:
            # Also a map projection: null is no map (openCypher, #861). `{k: a.k}` is one.
            return {"k": None, "v": None} if function == "map" else None
        match function:
            case "length":
                return len(value.edges)
            case "nodes":
                return list(value.nodes)
            case "relationships":
                return list(value.edges)
            case "items":
                return [element.index for element in value]
            case "size":
                return len(value)
            case "labels":
                return list(self.graph.nodes[value.index].labels)
            case "keys":
                return ["k"] if self.property(value, "v") is None else ["k", "v"]
        return {"k": value.index, "v": self.property(value, "v")}

    # Clauses

    def rows(self, query: Query) -> list[Row]:
        """The rows in front of the end of the query."""
        return [dict(row) for row in self._run(query)]

    def _run(self, query: Query) -> list[Row]:
        first = query.clauses[0]
        if isinstance(first, Unwind) and first.span:
            return self._rows_of_many(query, first)
        return self._clauses([{}], query.clauses)

    def _rows_of_many(self, query: Query, first: Unwind) -> list[Row]:
        """Each number of the span goes its own way, since every WITH keeps it. So the rows
        of one number stand for those of all numbers that match alike: the last value of
        the clause is for all that no other value names."""
        low, high = first.span or (0, 0)
        for clause in query.clauses[1:]:
            if isinstance(clause, Projection):
                kept = clause.star or any(
                    item.name == first.name == getattr(item.value, "name", None)
                    for item in clause.items
                )
                if not kept or clause.order or clause.limit is not None:
                    raise InvalidQueryError
        rows: list[Row] = []
        for value in first.values:
            alike = (
                high - low + 1 - (len(first.values) - 1)
                if value == first.values[-1]
                else 1
            )
            found = self._clauses([{first.name: value}], query.clauses[1:])
            if len(found) * alike > 40_000:
                raise TooLargeError
            rows += [row for row in found for _ in range(alike)]
        return rows

    def _clauses(self, rows: list[Row], clauses: Iterable) -> list[Row]:
        for clause in clauses:
            match clause:
                case Match(body, optional):
                    names = [
                        name
                        for path in body.paths
                        for part in (*path.nodes, *path.edges, path)
                        for name in (
                            part.kinds
                            if isinstance(part, GroupPattern)
                            else [part.name]
                        )
                        if name
                    ]
                    after: list[Row] = []
                    for row in rows:
                        found = list(self.matches(row, body))
                        after += found or (
                            [{**dict.fromkeys(names), **row}] if optional else []
                        )
                    rows = after
                case Unwind(name, values, _):
                    rows = [{**row, name: value} for row in rows for value in values]
                case UnionCall(name, parts):
                    rows = [
                        {**row, name: value}
                        for row in rows
                        for part in parts
                        for value in (
                            [None]
                            if part is None
                            else [m[name] for m in self.matches(row, part)]
                        )
                    ]
                case Projection():
                    rows = [row for row, _ in self.project(clause, rows)]
            if len(rows) > ROWS:
                raise TooLargeError
        return rows

    def project(
        self, projection: Projection, rows: list[Row], last: bool = False
    ) -> list[tuple[Row, Any]]:
        """The rows of a WITH or RETURN, each with its sort key, sorted when it has an
        ORDER BY. The `last` one, a RETURN, keeps all rows: its LIMIT is for `Rows`."""
        pairs: list[tuple[Row, Row]]  # the row that came in, the row that goes out
        if is_grouped(projection):
            pairs = [({}, group) for group in self._groups(projection, rows)]
        else:
            pairs = []
            for row in rows:
                out = dict(row) if projection.star else {}
                out |= {
                    item.name: self.value(item.value, row) for item in projection.items
                }
                pairs.append((row, out))
        first = self.rules.where_sees_incoming and filters_first(projection)
        if projection.where is not None and first:
            pairs = [
                (row, out)
                for row, out in pairs
                if self.value(projection.where, {**row, **out}) is True
            ]
        if projection.distinct:
            pairs = list(
                {repr(out): (row, out) for row, out in reversed(pairs)}.values()
            )[::-1]
        keyed: list[tuple[Row, Row, Any]] = [(row, out, None) for row, out in pairs]
        if projection.order:
            keyed = [
                (row, out, self._sort_key(projection, row, out)) for row, out in pairs
            ]
            keyed.sort(key=lambda entry: entry[2])
        if projection.limit is not None and not last:
            keyed = self._cut(keyed, projection.limit)
        if projection.where is not None and not first:
            keyed = [
                entry
                for entry in keyed
                if self.value(
                    projection.where,
                    sees(
                        projection, entry[0], entry[1], self.rules.where_sees_incoming
                    ),
                )
                is True
            ]
        return [(out, key) for _, out, key in keyed]

    @staticmethod
    def _cut(keyed: list, limit: int) -> list:
        """The first rows. Which of the rows with equal keys come first is open, so the
        rows on both sides of the cut must differ in their key, or not at all."""
        if len(keyed) > limit:
            last = [
                entry for entry in keyed if limit and entry[2] == keyed[limit - 1][2]
            ]
            on_both = limit and keyed[limit][2] == keyed[limit - 1][2]
            if on_both and len({repr(entry[:2]) for entry in last}) > 1:
                raise InvalidQueryError
        return keyed[:limit]

    def _sort_key(self, projection: Projection, row: Row, out: Row) -> tuple[int, int]:
        assert projection.order
        value = self.value(projection.order.key, sees(projection, row, out, True))
        if value is None and not self.rules.nulls_are_largest:
            raise InvalidQueryError
        key = (1, 0) if value is None else (0, int(value))
        return (-key[0], -key[1]) if projection.order.descending else key

    def _groups(self, projection: Projection, rows: list[Row]) -> Iterator[Row]:
        keys = [
            item for item in projection.items if not isinstance(item.value, Aggregate)
        ]
        groups: dict[str, tuple[Row, list[Row]]] = {}
        for row in rows:
            key = {item.name: self.value(item.value, row) for item in keys}
            groups.setdefault(repr(key), (key, []))[1].append(row)
        if not keys and not groups:
            groups[""] = ({}, [])
        for key, members in groups.values():
            yield {
                item.name: self._aggregate(item.value, members)
                if isinstance(item.value, Aggregate)
                else key[item.name]
                for item in projection.items
            }

    def _aggregate(self, aggregate: Aggregate, rows: list[Row]) -> Any:
        if aggregate.operand is None:
            return len(rows)
        values = [self.value(aggregate.operand, row) for row in rows]
        values = [value for value in values if value is not None]
        if aggregate.distinct:
            values = list(dict.fromkeys(values))
        match aggregate.function:
            case "count":
                return len(values)
            case "sum":
                return sum(values) if values else self.rules.sum_of_nothing
            case "min":
                return min(values, default=None)
            case "max":
                return max(values, default=None)
            case "collect":
                return values
        raise TypeError(aggregate)


# --- Answers -------------------------------------------------------------------------------------


def plain(value: Any, kind: str) -> Any:
    """A value as it compares: a list whose order is open is sorted, and so is a map."""
    if isinstance(value, dict):
        return dict(sorted(value.items()))
    return sorted(value, key=repr) if kind == BAG and value is not None else value


@dataclass
class Rows:
    """The rows a RETURN may give: all of them, or with an ORDER BY groups in this order,
    the rows of one group in any order; with a LIMIT the first ones."""

    groups: list[list[str]]
    limit: int | None
    kinds: dict[str, str]

    def fits(self, found: list[dict[str, Any]]) -> bool:
        rows = [
            repr(
                [
                    plain(value, kind)
                    for value, kind in zip(
                        row.values(), self.kinds.values(), strict=True
                    )
                ]
            )
            for row in found
            if list(row) == list(self.kinds)
        ]
        total = sum(map(len, self.groups))
        if len(rows) != len(found) or len(rows) != min(total, self.limit or total):
            return False
        at = 0
        for group in self.groups:
            here = Counter(rows[at : at + len(group)])
            if here - Counter(group):
                return False
            at += len(group)
        return True

    def show(self) -> str:
        first = "" if self.limit is None else f"the first {self.limit} of "
        order = " (rows in one bracket in any order)" if len(self.groups) > 1 else ""
        rows = self.groups[0] if len(self.groups) == 1 else self.groups
        return f"{first}{rows}{order}" if rows else "no rows"


@dataclass
class State:
    """The graph a write must leave: nodes, edges, and the values and ends of new ones."""

    nodes: list
    edges: list
    created: list

    def fits(self, found: State) -> bool:
        return repr(self) == repr(found)

    def show(self) -> str:
        return f"nodes {self.nodes}, edges {self.edges}, new {self.created}"


def answer(query: Query, graph: Graph) -> Rows | State:
    """What the query must give. Raises `InvalidQueryError` when that is open, `TooLargeError` when it
    takes too long."""
    kinds = kinds_of(query)
    evaluator = Evaluator(graph, query.language)
    rows = evaluator.rows(query)
    if isinstance(query.end, Write):
        return written(query.end, rows, evaluator, kinds)
    groups: list[list[str]] = []
    last: Any = object()
    for row, key in evaluator.project(query.end, rows, last=True):
        if key != last:
            groups.append([])
            last = key
        groups[-1].append(
            repr([plain(row[name], kind) for name, kind in kinds.items()])
        )
    return Rows(groups, query.end.limit, kinds)


def written(
    write: Write, rows: list[Row], evaluator: Evaluator, kinds: dict[str, str]
) -> State:
    """The graph after the write. The rows are all read before the first change: one
    clause does not see what it writes itself."""
    graph = evaluator.graph
    nodes = {
        i: [list(node.labels), i, node.v, None] for i, node in enumerate(graph.nodes)
    }
    edges = {
        i: [edge.type, edge.source, edge.target, i, edge.v, None]
        for i, edge in enumerate(graph.edges)
    }
    created: list = []
    changes: dict[Element, Any] = {}
    for row in rows:
        elements = [row[name] for name in write.names]
        value = None if write.value is None else evaluator.value(write.value, row)
        match write.action:
            case "delete":
                for element in filter(None, elements):
                    (nodes if element.kind == NODE else edges).pop(element.index, None)
            case "set" | "remove" if elements[0] is not None:
                # Two rows with other values: which one is last is open.
                if repr(changes.setdefault(elements[0], value)) != repr(value):
                    raise InvalidQueryError
            case "label" if elements[0] is not None:
                changes[elements[0]] = "Q"
            case "create":
                created.append(value)
            case "merge":
                if value is None:  # an error in both languages
                    raise InvalidQueryError
                if repr(value) not in map(repr, created):
                    created.append(value)
            case "connect":
                if None in elements:  # an error in both languages
                    raise InvalidQueryError
                created.append([element.index for element in elements])
    for element, value in changes.items():
        record = (nodes if element.kind == NODE else edges)[element.index]
        if write.action == "label":
            record[0] = sorted([*record[0], value])
        else:
            record[-2 if write.key == "v" else -1] = value
    kept = [edge for edge in edges.values() if edge[1] in nodes and edge[2] in nodes]
    return State(
        sorted(nodes.values(), key=repr),
        sorted(kept, key=repr),
        sorted(created, key=repr),
    )


def state_of(execute: Any) -> State:
    """The state of a database after a write; `execute` runs a Cypher query."""

    def rows(query: str) -> list[list]:
        return [list(dict(row).values()) for row in execute(query)]

    nodes = rows(
        "MATCH (n) WHERE NOT n:New RETURN labels(n) AS a, n.k AS b, n.v AS c, n.w AS d"
    )
    edges = rows(
        "MATCH (a)-[r]->(b) WHERE type(r) <> 'NEW' "
        "RETURN type(r) AS a, a.k AS b, b.k AS c, r.k AS d, r.v AS e, r.w AS f"
    )
    created: list = [row[0] for row in rows("MATCH (n:New) RETURN n.x AS a")]
    created += rows("MATCH (a)-[:NEW]->(b) RETURN a.k AS a, b.k AS b")
    return State(
        sorted(([sorted(row[0]), *row[1:]] for row in nodes), key=repr),
        sorted(edges, key=repr),
        sorted(created, key=repr),
    )
