"""The queries of the random search: their parts, their text in GQL and Cypher, and which are valid.

A query is a tree of the frozen classes below. `render` writes it as text, `kinds_of` gives
the kind of each column and refuses a tree that is no query, and `smaller` gives every tree
with one part less, which is how a wrong query is cut down.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

GQL, CYPHER = "gql", "cypher"

# Kinds of values. A `bag` is a list whose order is not fixed (`collect`, a comprehension).
NODE, EDGE, PATH = "node", "edge", "path"
NODES, EDGES = "nodes", "edges"  # a list of them, in the order of the path
INT, BOOL, BAG, LIST, MAP = "int", "bool", "bag", "list", "map"
Scope = dict[str, str]


class InvalidQueryError(Exception):
    """The tree is no query, or openCypher and ISO GQL leave its answer open."""


# --- Patterns ----------------------------------------------------------------


@dataclass(frozen=True)
class NodePattern:
    name: str | None = None
    label: str | None = None
    value: Expression | None = None  # {v: value}
    condition: Expression | None = None  # (x WHERE condition), GQL only


@dataclass(frozen=True)
class EdgePattern:
    direction: str = ">"  # ">", "<" or "-"
    name: str | None = None
    type: str | None = None
    value: Expression | None = None
    length: tuple[int, int] | None = None
    condition: Expression | None = None  # [e WHERE condition] of each edge, GQL only


@dataclass(frozen=True)
class GroupPattern:
    """`((g0)-[]->(g1)){1,2}`, GQL only: a path that repeats, in the place of an edge. Outside
    it each of its variables is a list with one item for each turn (ISO/IEC 39075, 16.7),
    and a repeated edge in it one flat list. `where` is asked in each turn, of its names."""

    path: PathPattern
    length: tuple[int, int] | None  # None: a part in parentheses, its names stay single
    where: Expression | None = None

    @property
    def kinds(self) -> Scope:
        """Its variables, each with the kind it has outside the group."""
        if not self.length:
            return self.kinds_inside
        return {
            name: NODES if kind == NODE else EDGES
            for name, kind in self.kinds_inside.items()
        }

    @property
    def kinds_inside(self) -> Scope:
        nodes = {node.name: NODE for node in self.path.nodes if node.name}
        return nodes | {
            edge.name: EDGES if edge.length else EDGE
            for edge in self.path.edges
            if edge.name
        }


@dataclass(frozen=True)
class PathPattern:
    nodes: tuple[NodePattern, ...]
    edges: tuple[EdgePattern | GroupPattern, ...] = ()
    name: str | None = None


@dataclass(frozen=True)
class Body:
    """A MATCH: the clause, and what stands inside EXISTS and COUNT."""

    paths: tuple[PathPattern, ...]
    where: Expression | None = None


# --- Expressions ---------------------------------------------------------------


@dataclass(frozen=True)
class Literal:
    value: int | None


@dataclass(frozen=True)
class Name:
    name: str


@dataclass(frozen=True)
class Property:
    name: str
    key: str


@dataclass(frozen=True)
class Compare:
    operator: str
    left: Expression
    right: Expression


@dataclass(frozen=True)
class IsNull:
    operand: Expression
    negated: bool = False


@dataclass(frozen=True)
class HasLabel:
    name: str
    label: str


@dataclass(frozen=True)
class Not:
    operand: Expression


@dataclass(frozen=True)
class Junction:
    operator: str  # "AND" or "OR"
    left: Expression
    right: Expression


@dataclass(frozen=True)
class Exists:
    body: Body


@dataclass(frozen=True)
class Count:
    body: Body


@dataclass(frozen=True)
class PatternPredicate:
    """`(a)-[]->(b)` as a condition; Cypher only."""

    path: PathPattern


@dataclass(frozen=True)
class Comprehension:
    """`[(a)-[]->(b) WHERE where | value]`; Cypher only."""

    path: PathPattern
    value: Expression
    where: Expression | None = None


@dataclass(frozen=True)
class Size:
    operand: Expression


@dataclass(frozen=True)
class Function:
    """`function` of the element, edge list or path in `name`; see `FUNCTIONS`."""

    function: str
    name: str


@dataclass(frozen=True)
class ListOf:
    items: tuple[Expression, ...]


@dataclass(frozen=True)
class Aggregate:
    """An aggregate; only a whole item of a projection. `count(*)` has no operand."""

    function: str
    operand: Expression | None = None
    distinct: bool = False


type Expression = (
    Literal | Name | Property | Compare | IsNull | HasLabel | Not | Junction | Exists | Count
    | PatternPredicate | Comprehension | Size | Function | ListOf | Aggregate
)  # fmt: skip

# Function: (kinds of its operand, kind of its result, text, Cypher only)
FUNCTIONS: dict[str, tuple[tuple[str, ...], str, str, bool]] = {
    "length": ((PATH,), INT, "length({0})", False),
    "nodes": ((PATH,), LIST, "[i IN nodes({0}) | i.k]", False),
    "relationships": ((PATH,), LIST, "[i IN relationships({0}) | i.k]", False),
    "items": ((NODES, EDGES), LIST, "[i IN {0} | i.k]", False),
    "size": ((NODES, EDGES), INT, "size({0})", False),
    "labels": ((NODE,), BAG, "labels({0})", False),
    "keys": ((NODE, EDGE), BAG, "keys({0})", False),
    "map": ((NODE, EDGE), MAP, "{{k: {0}.k, v: {0}.v}}", False),
    "projection": ((NODE, EDGE), MAP, "{0} {{.k, .v}}", True),
}

# --- Clauses ---------------------------------------------------------------------


@dataclass(frozen=True)
class Match:
    body: Body
    optional: bool = False


@dataclass(frozen=True)
class Unwind:
    """`values` as rows. With a `span` the text says `range(...)`, and `values` holds one
    of each kind of row in it (see `random_queries.rows_of_many`)."""

    name: str
    values: tuple[int | None, ...]
    span: tuple[int, int] | None = None


@dataclass(frozen=True)
class UnionCall:
    """A CALL whose parts, joined by UNION ALL, each give `name`: a node of a pattern, or
    null where the part is `None`. It takes in the whole row."""

    name: str
    parts: tuple[Body | None, ...]


@dataclass(frozen=True)
class Item:
    name: str
    value: Expression


@dataclass(frozen=True)
class Order:
    key: Expression
    descending: bool = False


@dataclass(frozen=True)
class Projection:
    """A WITH, or the RETURN at the end. `star` keeps the whole row before the items."""

    items: tuple[Item, ...]
    star: bool = False
    distinct: bool = False
    order: Order | None = None
    limit: int | None = None
    where: Expression | None = None


@dataclass(frozen=True)
class Write:
    """`delete` its names, `set` or `remove` a key of one, `label` one, `create` or `merge`
    a node with the value, or `connect` two names with a new edge."""

    action: str
    names: tuple[str, ...] = ()
    key: str | None = None
    value: Expression | None = None


@dataclass(frozen=True)
class Query:
    language: str
    clauses: tuple[Match | Unwind | UnionCall | Projection, ...]
    end: Projection | Write


# --- Text --------------------------------------------------------------------------


class Renderer:
    """Writes a query. With `parameters` every number in it becomes `$p0`, `$p1`, ..."""

    def __init__(self, language: str, parameters: dict[str, int] | None = None):
        self.language = language
        self.parameters = parameters

    def number(self, value: int | None) -> str:
        if value is None:
            return "null"
        if self.parameters is None:
            return str(value)
        name = f"p{len(self.parameters)}"
        self.parameters[name] = value
        return f"${name}"

    def node(self, node: NodePattern) -> str:
        text = (node.name or "") + (f":{node.label}" if node.label else "")
        if node.value is not None:
            text += f"{' ' if text else ''}{{v: {self.expression(node.value)}}}"
        if node.condition is not None:
            text += f" WHERE {self.expression(node.condition)}"
        return f"({text})"

    def edge(self, edge: EdgePattern) -> str:
        text = (edge.name or "") + (f":{edge.type}" if edge.type else "")
        after = ""
        if edge.length:
            low, high = edge.length
            if self.language == CYPHER:
                text += f"*{low}..{high}"
            else:
                after = f"{{{low},{high}}}"
        if edge.value is not None:
            text += f"{' ' if text else ''}{{v: {self.expression(edge.value)}}}"
        if edge.condition is not None:
            text += f" WHERE {self.expression(edge.condition)}"
        start = "<-" if edge.direction == "<" else "-"
        return f"{start}[{text}]{'->' if edge.direction == '>' else '-'}{after}"

    def path(self, path: PathPattern) -> str:
        text = self.node(path.nodes[0])
        for edge, node in zip(path.edges, path.nodes[1:], strict=True):
            if isinstance(edge, GroupPattern):
                text += f" ({self.path(edge.path)}{self.where(edge.where)})"
                text += "{{{},{}}} ".format(*edge.length) if edge.length else " "
            else:
                text += self.edge(edge)
            text += self.node(node)
        return f"{path.name} = {text}" if path.name else text

    def body(self, body: Body) -> str:
        text = "MATCH " + ", ".join(self.path(path) for path in body.paths)
        return text + self.where(body.where)

    def where(self, condition: Expression | None) -> str:
        return "" if condition is None else f" WHERE {self.expression(condition)}"

    def expression(self, expression: Expression) -> str:
        write = self.expression
        match expression:
            case Literal(value):
                return self.number(value)
            case Name(name):
                return name
            case Property(name, key):
                return f"{name}.{key}"
            case Compare(operator, left, right):
                return f"{write(left)} {operator} {write(right)}"
            case IsNull(operand, negated):
                return f"{write(operand)} IS {'NOT ' if negated else ''}NULL"
            case HasLabel(name, label):
                return (
                    f"{name}{':' if self.language == CYPHER else ' IS LABELED '}{label}"
                )
            case Not(Exists() | PatternPredicate() as operand):
                return f"NOT {write(operand)}"
            case Not(operand):
                return f"NOT ({write(operand)})"
            case Junction(operator, left, right):
                return f"({write(left)} {operator} {write(right)})"
            case Exists(body):
                return f"EXISTS {{ {self.body(body)} }}"
            case Count(body):
                return f"COUNT {{ {self.body(body)} }}"
            case PatternPredicate(path):
                return self.path(path)
            case Comprehension(path, value, where):
                return f"[{self.path(path)}{self.where(where)} | {write(value)}]"
            case Size(operand):
                return f"size({write(operand)})"
            case Function(function, name):
                return FUNCTIONS[function][2].format(name)
            case ListOf(items):
                return f"[{', '.join(map(write, items))}]"
            case Aggregate(function, operand, distinct):
                if operand is None:
                    return "count(*)"
                return f"{function}({'DISTINCT ' if distinct else ''}{write(operand)})"
        raise TypeError(expression)

    def projection(self, projection: Projection, word: str) -> str:
        items = ["*"] if projection.star else []
        for item in projection.items:
            text = self.expression(item.value)
            items.append(text if text == item.name else f"{text} AS {item.name}")
        text = f"{word} {'DISTINCT ' if projection.distinct else ''}{', '.join(items)}"
        if projection.order:
            down = " DESC" if projection.order.descending else ""
            text += f" ORDER BY {self.expression(projection.order.key)}{down}"
        if projection.limit is not None:
            text += f" LIMIT {projection.limit}"
        return text + self.where(projection.where)

    def union_call(self, call: UnionCall, scope: Scope) -> str:
        names = ", ".join(scope)
        cypher = self.language == CYPHER
        first = f"WITH {names} " if names and cypher else ""
        parts = [
            f"{first}RETURN null AS {call.name}"
            if part is None
            else f"{first}{self.body(part)} RETURN {call.name}"
            for part in call.parts
        ]
        takes = f"({names}) " if names and not cypher else ""
        return f"CALL {takes}{{ {' UNION ALL '.join(parts)} }}"

    def write(self, write: Write, scope: Scope) -> str:
        names = ", ".join(write.names)
        create = "CREATE" if self.language == CYPHER else "INSERT"
        value = None if write.value is None else self.expression(write.value)
        match write.action:
            case "delete":
                nodes = any(scope[name] == NODE for name in write.names)
                return f"{'DETACH ' if nodes else ''}DELETE {names}"
            case "set":
                return f"SET {names}.{write.key} = {value}"
            case "remove":
                return f"REMOVE {names}.{write.key}"
            case "label":
                return f"SET {names}:Q"
            case "create":
                return f"{create} (:New {{x: {value}}})"
            case "merge":
                return f"MERGE (:New {{x: {value}}})"
            case "connect":
                return f"{create} ({write.names[0]})-[:NEW]->({write.names[1]})"
        raise TypeError(write)


def render(query: Query, parameters: dict[str, int] | None = None) -> str:
    """The text of a valid query. Numbers go into `parameters` when it is given."""
    renderer = Renderer(query.language, parameters)
    parts: list[str] = []
    scope: Scope = {}
    for clause in query.clauses:
        match clause:
            case Match(body, optional):
                parts.append(("OPTIONAL " if optional else "") + renderer.body(body))
            case Unwind(name, values, None):
                parts.append(
                    f"UNWIND [{', '.join(map(renderer.number, values))}] AS {name}"
                )
            case Unwind(name, _, (low, high)):
                parts.append(f"UNWIND range({low}, {high}) AS {name}")
            case UnionCall():
                parts.append(renderer.union_call(clause, scope))
            case Projection():
                parts.append(renderer.projection(clause, "WITH"))
        scope = scope_after(clause, scope, query.language)
    if isinstance(query.end, Write):
        parts.append(renderer.write(query.end, scope))
    else:
        parts.append(renderer.projection(query.end, "RETURN"))
    return " ".join(parts)


# --- Validity ------------------------------------------------------------------------


def require(condition: bool) -> None:
    if not condition:
        raise InvalidQueryError


def check_paths(paths: tuple[PathPattern, ...], scope: Scope, language: str) -> Scope:
    """The scope with the names of the patterns."""
    require(bool(paths))
    after = dict(scope)
    new_edges: set[str] = set()
    for path in paths:
        require(len(path.nodes) == len(path.edges) + 1)
        for group in path.edges:
            if isinstance(group, GroupPattern):
                check_group(group, language)
                require(not set(group.kinds) & set(after))
                after |= group.kinds
        edges = [edge for edge in path.edges if isinstance(edge, EdgePattern)]
        for part in (*path.nodes, *edges):
            if part.value is not None:
                require(kind_of(part.value, scope, language) == INT)
        for edge in edges:
            require(edge.condition is None or language == GQL)
        for node in path.nodes:
            if node.name:
                require(after.setdefault(node.name, NODE) == NODE)
        for edge in edges:
            if edge.name and edge.length:
                require(edge.name not in after)
                after[edge.name] = EDGES
            elif edge.name:
                require(
                    after.setdefault(edge.name, EDGE) == EDGE
                    and edge.name not in new_edges
                )
            if edge.name:
                new_edges.add(edge.name)
        if path.name:
            require(path.name not in after and bool(path.edges))
            after[path.name] = PATH
    before = set(scope)
    for path in paths:
        for i, node in enumerate(path.nodes):
            before |= {node.name}
            if node.condition is not None:
                require(
                    language == GQL and node.name is not None and node.value is None
                )
                require(kind_of(node.condition, after, language) == BOOL)
                # Read directly, a name that stands later in the pattern is refused for
                # good; a subquery of the condition may read it.
                require(not read_directly(node.condition) & (set(after) - before))
            for edge in path.edges[i : i + 1]:
                # Its own WHERE knows what stands before it and its own part. A name that
                # comes later is refused for good.
                known = {name: after[name] for name in before if name in after}
                if isinstance(edge, GroupPattern):
                    check_conditions(edge, known, set(after))
                    before |= set(edge.kinds)
                else:
                    check_condition(edge, known, set(after))
                    before |= {edge.name}
        before |= {path.name}
    return after


def names_in(part: Any) -> set[str]:
    """All names in it, those of its subqueries too."""
    return {
        name for p in walk(part) if isinstance(name := getattr(p, "name", None), str)
    }


def check_condition(edge: EdgePattern, known: Scope, given: set[str]) -> None:
    """In the condition of an edge its name is one edge, also where the edge repeats. No
    other name of those `given` by the MATCH may stand in it, in a subquery neither."""
    if edge.condition is not None:
        require(edge.name is not None and edge.value is None)
        visible = {**known, edge.name: EDGE}
        require(kind_of(edge.condition, visible, GQL) == BOOL)
        require(not names_in(edge.condition) & (given - set(visible)))


def check_conditions(group: GroupPattern, known: Scope, given: set[str]) -> None:
    """The conditions of a group: one of an edge reads the nodes of its turn as well. In a
    group that does not repeat these are the ones before it and its own, as in a path."""
    inside = group.kinds_inside
    for i, edge in enumerate(group.path.edges):
        nodes = group.path.nodes if group.length else group.path.nodes[: i + 2]
        turn = {node.name: NODE for node in nodes if node.name}
        check_condition(edge, {**known, **turn}, given | set(inside))
    if group.where is not None:
        visible = {**known, **inside}
        require(kind_of(group.where, visible, GQL) == BOOL)
        require(not names_in(group.where) & (given - set(visible)))


def check_group(group: GroupPattern, language: str) -> None:
    require(language == GQL and bool(group.path.edges) and group.path.name is None)
    parts = (*group.path.nodes, *group.path.edges)
    require(len(group.kinds) == sum(part.name is not None for part in parts))
    for part in parts:
        require(not isinstance(part, GroupPattern))
        require(part.value is None or isinstance(part.value, Literal))
        require(isinstance(part, EdgePattern) or part.condition is None)


def check_body(body: Body, scope: Scope, language: str) -> Scope:
    after = check_paths(body.paths, scope, language)
    require(body.where is None or kind_of(body.where, after, language) == BOOL)
    return after


def kind_of(expression: Expression, scope: Scope, language: str) -> str:
    """The kind of the value of an expression that is no aggregate."""

    def kind(part: Expression) -> str:
        return kind_of(part, scope, language)

    match expression:
        case Literal():
            return INT
        case Name(name):
            require(name in scope)
            return scope[name]
        case Property(name, _):
            require(scope.get(name) in (NODE, EDGE))
            return INT
        case Compare(_, left, right):
            require(kind(left) == INT and kind(right) == INT)
            return BOOL
        case IsNull(operand, _):
            require(
                not isinstance(operand, Literal) and kind(operand) in (INT, NODE, EDGE)
            )
            return BOOL
        case HasLabel(name, _):
            require(scope.get(name) == NODE)
            return BOOL
        case Not(operand):
            require(kind(operand) == BOOL)
            return BOOL
        case Junction(_, left, right):
            require(kind(left) == BOOL and kind(right) == BOOL)
            return BOOL
        case Exists(body):
            check_body(body, scope, language)
            return BOOL
        case Count(body):
            check_body(body, scope, language)
            return INT
        case PatternPredicate(path):
            require(language == CYPHER and bool(path.edges) and path.name is None)
            require(check_paths((path,), scope, language) == scope)
            return BOOL
        case Comprehension(path, value, where):
            require(language == CYPHER and bool(path.edges) and path.name is None)
            inner = check_body(Body((path,), where), scope, language)
            require(kind_of(value, inner, language) == INT)
            return BAG
        case Size(operand):
            require(kind(operand) in (BAG, LIST))
            return INT
        case Function(function, name):
            operands, result, _, cypher_only = FUNCTIONS[function]
            require(
                scope.get(name) in operands and (language == CYPHER or not cypher_only)
            )
            return result
        case ListOf(items):
            require(bool(items) and all(kind(item) == INT for item in items))
            return LIST
    raise InvalidQueryError


def check_projection(projection: Projection, scope: Scope, language: str) -> Scope:
    """The scope a WITH or RETURN leaves, each name with its kind."""
    after = dict(scope) if projection.star else {}
    require(bool(after or projection.items))
    grouped = is_grouped(projection)
    require(not (projection.star and grouped))
    for item in projection.items:
        require(item.name not in after)
        if isinstance(item.value, Aggregate):
            operand = item.value.operand
            kind = None if operand is None else kind_of(operand, scope, language)
            if item.value.function == "count":
                require(kind not in (BAG, LIST, MAP, PATH, NODES, EDGES))
                require(kind is not None or not item.value.distinct)
            else:
                require(kind == INT)
            after[item.name] = BAG if item.value.function == "collect" else INT
        else:
            after[item.name] = kind_of(item.value, scope, language)
    if grouped or projection.distinct:
        # Two lists in another order would be one group or two, by chance.
        require(BAG not in after.values() or not projection.distinct)
        require(
            all(
                after[item.name] not in (BAG, PATH, MAP)
                for item in projection.items
                if not isinstance(item.value, Aggregate)
            )
        )
    if projection.order:
        key = kind_of(
            projection.order.key, sees(projection, scope, after, True), language
        )
        require(key in (INT, BOOL))
        require(not reads_what_it_drops(projection, projection.order.key, scope, after))
    if projection.where is not None:
        incoming = language == CYPHER
        visible = where_sees(projection, scope, after, incoming)
        require(kind_of(projection.where, visible, language) == BOOL)
        require(
            language == GQL
            or filters_first(projection)
            or not reads_what_it_drops(projection, projection.where, scope, after)
        )
    return after


def is_grouped(projection: Projection) -> bool:
    return any(isinstance(item.value, Aggregate) for item in projection.items)


def sees(projection: Projection, before: dict, after: dict, incoming: bool) -> dict:
    """What an ORDER BY or WHERE of a projection reads: the names it gives first, then
    those that came in, unless it groups or removes duplicates. openCypher lets both read
    what came in (TCK WithWhere7, WithOrderBy); the WHERE of a GQL WITH reads only the
    names it gives."""
    if incoming and not is_grouped(projection) and not projection.distinct:
        return {**before, **after}
    return after


def filters_first(projection: Projection) -> bool:
    """Whether the WHERE of a Cypher WITH DISTINCT runs before the DISTINCT, so that it reads
    what came in (TCK WithWhere1 [2]). Not with an ORDER BY or a LIMIT between the two."""
    return (
        projection.distinct
        and not is_grouped(projection)
        and projection.order is None
        and projection.limit is None
    )


def where_sees(
    projection: Projection, before: dict, after: dict, incoming: bool
) -> dict:
    """What the WHERE of a WITH reads: see `sees` and `filters_first`."""
    if incoming and filters_first(projection):
        return {**before, **after}
    return sees(projection, before, after, incoming)


def reads_what_it_drops(
    projection: Projection, expression: Expression, before: dict, after: dict
) -> bool:
    """Whether a subquery after an aggregate or a DISTINCT uses the name of a dropped variable.
    That is refused for good: it would be another variable than the one the reader sees."""
    if not is_grouped(projection) and not projection.distinct:
        return False
    dropped = set(before) - set(after)
    return any(getattr(part, "name", None) in dropped for part in walk(expression))


def read_directly(expression: Any) -> set[str]:
    """The names an expression reads outside its subqueries."""
    if isinstance(expression, (Exists, Count)):
        return set()
    names = (
        {expression.name}
        if isinstance(expression, (Name, Property, HasLabel, Function))
        else set()
    )
    parts = (
        expression
        if isinstance(expression, tuple)
        else (getattr(expression, f.name) for f in dataclasses.fields(expression))
        if dataclasses.is_dataclass(expression)
        else ()
    )
    return names.union(*(read_directly(part) for part in parts))


def scope_after(clause: Any, scope: Scope, language: str) -> Scope:
    match clause:
        case Match(body, _):
            return check_body(body, scope, language)
        case Unwind(name, values, _):
            require(name not in scope and bool(values))
            return {**scope, name: INT}
        case UnionCall(name, parts):
            require(name not in scope and bool(parts))
            for part in parts:
                require(
                    part is None or check_body(part, scope, language).get(name) == NODE
                )
            return {**scope, name: NODE}
        case Projection():
            return check_projection(clause, scope, language)
    raise TypeError(clause)


def kinds_of(query: Query) -> Scope:
    """The columns of the query with their kinds, or its last scope before a write.
    Raises `InvalidQueryError` for a tree that is no query."""
    require(bool(query.clauses))
    scope: Scope = {}
    for clause in query.clauses:
        scope = scope_after(clause, scope, query.language)
    if isinstance(query.end, Projection):
        require(query.end.where is None and not query.end.star)
        after = check_projection(query.end, scope, query.language)
        require(not {NODE, EDGE, NODES, EDGES, PATH} & set(after.values()))
        return after
    write = query.end
    kinds = [scope.get(name) for name in write.names]
    require(all(kind in (NODE, EDGE) for kind in kinds))
    require(
        {"create": 0, "merge": 0, "connect": 2}.get(write.action, len(kinds) or 1)
        == len(kinds)
    )
    if write.action in ("label", "connect"):
        require(EDGE not in kinds)
    if write.value is not None:
        require(kind_of(write.value, scope, query.language) in (INT, BOOL))
    return scope


# --- Smaller queries --------------------------------------------------------------------


def smaller(part: Any) -> Iterator[Any]:
    """Every tree with one part of this one gone or made plainer. Many are no query."""
    if isinstance(part, tuple):
        for i, item in enumerate(part):
            yield part[:i] + part[i + 1 :]
            for less in smaller(item):
                yield (*part[:i], less, *part[i + 1 :])
        return
    if not dataclasses.is_dataclass(part):
        return
    match part:
        case Not(operand):
            yield operand
        case Junction(_, left, right):
            yield left
            yield right
        case PathPattern(nodes, edges, name) if edges:
            yield PathPattern(nodes[1:], edges[1:], name if edges[1:] else None)
            yield PathPattern(nodes[:-1], edges[:-1], name if edges[:-1] else None)
            for i in range(1, len(edges)):
                yield PathPattern(
                    nodes[:i] + nodes[i + 1 :], edges[:i] + edges[i + 1 :], name
                )
    for field in dataclasses.fields(part):
        value = getattr(part, field.name)
        if isinstance(part, PathPattern) and field.name in ("nodes", "edges"):
            for i, item in enumerate(value):
                for less in smaller(item):
                    yield dataclasses.replace(
                        part, **{field.name: (*value[:i], less, *value[i + 1 :])}
                    )
            continue
        if value is not None and field.default is None:
            yield dataclasses.replace(part, **{field.name: None})
        if value is True:
            yield dataclasses.replace(part, **{field.name: False})
        if value in ("<", "-") and field.name == "direction":
            yield dataclasses.replace(part, direction=">")
        if field.name not in ("length", "span"):  # a pair of numbers
            for less in smaller(value):
                yield dataclasses.replace(part, **{field.name: less})


def walk(part: Any) -> Iterator[Any]:
    """The part and all parts in it."""
    yield part
    if isinstance(part, tuple):
        for item in part:
            yield from walk(item)
    elif dataclasses.is_dataclass(part):
        for field in dataclasses.fields(part):
            yield from walk(getattr(part, field.name))
