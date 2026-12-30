# Changelog

All notable changes to Grafeo, for future reference (and enjoyment).

## [0.6.5] - 2026-12-30

Correctness release: many queries that returned wrong rows, or changed the wrong data without an error, now give the right result or a clear error. A query that ran in 0.6.4 can therefore fail or return something else: names in subqueries and sort keys are checked, a name inside a repeated GQL pattern is a list, a null in a `MERGE` pattern and a `CAST` of text that gives no date are errors, and GraphQL queries with fragments or several root fields can return other columns and rows. [Upgrading to 0.6](https://docs.grafeo.dev/get-started/upgrading/0.6/) shows how to change such queries.

### Added

- **Cypher builds temporal values from week, quarter and ordinal forms** ([#805](https://github.com/GrafeoDB/grafeo/issues/805)): `date`, `time`, `localtime`, `datetime` and `localdatetime` read weeks, quarters, days of the year and texts without separators (`date('2015-W30-2')`, `time('2140-02')`), and `duration` a fraction in any part. GQL and `CAST` read the same texts as before; named time zones and nanoseconds in a datetime are not supported yet.
- **Temporal maps take week, ordinal and quarter fields and a value to start from** ([#805](https://github.com/GrafeoDB/grafeo/issues/805)): `date({year: 2020, week: 53})` and `datetime({date: d, time: t, timezone: '+02:00'})` work in GQL and Cypher. These fields were ignored before, and a map that mixes two forms, such as `week` with `month`, now raises `22G05`.
- **`TIMESTAMP '...'` is a literal in GQL**: it is the same as `DATETIME '...'` (ISO/IEC 39075 21.2). Both, `CAST` and the datetime constructors read a small `t` between the date and the time.

### Changed

- **A null in a `MERGE` pattern is an error**, in GQL and Cypher: `MERGE (t:T {id: r.id, nick: r.nick})` with a null `nick`, such as an empty field of `LOAD CSV`, fails with `GRAFEO-Q002` and writes nothing, where it matched the nodes without that property. Merge on the key alone and `SET t.nick = r.nick`, and leave out rows without a key first (`WITH r WHERE r.id IS NOT NULL`).
- **A `MERGE` of a long path has one limit for every kind of value**: 40 relationships when the nodes have one label and properties, and 30 when the relationships have properties too, where parameters and computed values took about 60. A longer one fails with `GRAFEO-Q002` and writes nothing.
- **The first run of a new query text is slower**: names, patterns and sort keys are checked more strictly before a query runs, which adds about 15% to a first run on average, up to half in a few short queries, and about 20 microseconds at most in the queries measured. Later runs of the same text skip that step, so pass values as parameters.
- **Threads that share one Rust `Session` or `AsOfView` wait for each other**: it runs one call at a time, reads included, so several threads reading through one are slower than in 0.6.4. Open one per thread for work side by side.
- **Names inside a repeated GQL or SQL/PGQ pattern are lists**: after `((x)-[:KNOWS]->(y)){1,3}`, `x` and `y` hold one node for each repetition, where they were the first and the last node (undefined between two nodes, as in `(a) ((x)-[:KNOWS]->(y)){2} (b)`), and `y.name` or `DELETE y` is an error. Read `y[-1].name` or `[v IN y | v.name]` (GQL only), or name the node beside the pattern, `(first) ((x)-[:KNOWS]->(y)){1,3} (last)`, which runs in 0.6.4 too.
- **A name outside a repeated pattern cannot be used inside it**: `MATCH (p) MATCH ((p)-[:KNOWS]->(q)){1,3}` and `MATCH (p) ((p)-[:KNOWS]->(q)){1,3}` gave rows and fail now, in GQL and SQL/PGQ. Leave the name out inside the pattern, as in `(p) (()-[:KNOWS]->(q)){1,3} ()`; for an edge `e`, which never matched there, write `-[es:KNOWS]->{1,3}` and `WHERE e IN es`.
- **One edge and a repeated edge cannot share a name**: `((a)-[k:F]->(m)-[k:F]->{1,2}(b)){1,2}` ignored the second `k`, and `(a)-[k:F]->?(m)-[k:F]->{1,2}(b)` gave no rows; both fail now, in GQL and SQL/PGQ. Name the repeated edge `ks` and compare the two with `WHERE k IN ks`.
- **An aggregate over the nodes of such a list is an error**: `avg(y.age)`, `collect_list(y.name)` and `count(DISTINCT y)` were over the last node of every path. Write `avg(y[-1].age)`, or name that node beside the pattern and aggregate `last.age`; read one path with `[v IN y | v.age]` and `size(y)`; `count(y)` still counts the paths, and `sum(e.w)` over a repeated edge stays per path.
- **A `CAST` of text that gives no date, time or datetime raises `22007`** ([#805](https://github.com/GrafeoDB/grafeo/issues/805)), and one that gives no duration `22G0H`, where it gave null; in SQL/PGQ a field out of range (`CAST('2024-13-01' AS DATE)`) raises `22008`. `toDate(...)` and the other functions still give null.
- **A `CAST` to `LIST<type>` converts each item as a `CAST` of that item**: a text that is no number raises `22018` and a float past the integers `22003`, where the list was null and the float the largest integer. A null item stays null, and a text, a map or another temporal value is read as a date or time; before, the list was null, or held the text `NULL` in a `LIST<STRING>`.
- **A `CAST` to a list of a type that `CAST` cannot convert to raises `42000`**: `CAST([1] AS LIST<INT32>)` and `CAST([1] AS LIST<MAP>)` gave null for the whole list, so a `SET` with one removed the property. Items that are of the type already stay, `CAST([1] AS LIST<LIST>)` is `[[1]]`, where it was null, and a vector converts number by number, as it does to `LIST`.
- **A `timezone` that is no offset raises `22009`**: `datetime({year: 2024, timezone: 'Europe/Amsterdam'})` gave null in Cypher and a datetime without the zone in GQL. `'UTC'` is an offset of zero, also in Cypher, where it gave null.
- **A `duration` with an infinite or NaN part raises `22003`**, where it gave null.
- **A temporal literal whose text gives no value fails the statement**: in GQL and in the graph pattern of SQL/PGQ, `DATE '2024-13-01'` or `ZONED TIME '14:30:00'` (no offset) raises `42000` and `DURATION '1 day'` `22G0H` before anything runs, where the text became a string. A property such a literal set before stays a string: find one with `WHERE n.at IS TYPED STRING`.
- **GraphQL refuses fragments and directives it cannot follow**: a spread of a fragment that is not defined, two different fragments of one name, a root fragment on another type than `Query` or `Mutation`, `@skip` or `@include` without a boolean, and one relationship under different type conditions fail, where part of the query was dropped or ignored. So do fragments nested past 128 levels, and a query longer than `max_query_length` once its fragments, its type conditions and the columns its root fields get from each other are written out.
- **A value no longer reads an alias of its own clause** ([#859](https://github.com/GrafeoDB/grafeo/issues/859)): `RETURN 1 AS a, a + 1 AS b`, `WITH p.age AS age, age > 18 AS adult` and SQL/PGQ's `COLUMNS (p.age AS a, a + 1 AS b)` read null for the alias and now fail with `Undefined variable`, as does an unknown name in a list comprehension or in a later argument of an aggregate. Compute the alias in a `WITH` or `LET` before; `ORDER BY`, `WHERE`, `GROUP BY` and SPARQL's `SELECT` read aliases as before.
- **A variable that a subquery cannot see is an error**: a misspelled name in the body of an `EXISTS`, `COUNT` or `VALUE`, or one that only a later clause, another body or a `WITH` that dropped it has, now fails with `Undefined variable`, as does an unknown name in a list condition of a `WHERE` (`any(x IN [1] WHERE persn.age IS NULL)`) and in a repeated GQL pattern; pass the variable on in the `WITH`, or move the clause. In Cypher it was null, so `WHERE NOT EXISTS { MATCH (q:Person) WHERE q.age > persn.age } DETACH DELETE person` deleted every person.
- **A node or an edge from a stored procedure stays that node or edge**: after `CALL mine() YIELD q`, both `WHERE z <> q DETACH DELETE z` and, for a list of nodes, `WHERE NOT z IN q DETACH DELETE z` deleted every node, because `q` held maps; `labels(q)`, a `MATCH` from `q` and `SET q.n` now work too, and Cypher's `MATCH (w) CALL mine() YIELD q` without a `RETURN` gives `w` as a map instead of its bare id. `_id` and `_labels` of such a node are null from now on, also inside a list, map or path (use `id(q)` and `labels(q)`), and `SET z.x = q` is an error, but a column declared `MAP` or `RECORD` and a body that starts with `USE GRAPH` still give maps.
- **A subquery that names a variable its `WITH` dropped is refused** (GQL and Cypher): after `WITH q ORDER BY q.k` (or `SKIP`, `LIMIT`, also with `DISTINCT`), `WHERE EXISTS { (p)-->() }` took `p` for a new variable, so a `DELETE` after it removed nodes it should keep; it now fails with `Undefined variable`, as `p.k` there does. Add `p` to the `WITH`, put the `WHERE` before the `ORDER BY`, or use another name in the subquery.
- **GQL's `WHERE` after `CALL ... YIELD` reads the variables before the `CALL`**: in `MATCH (n:P) CALL grafeo.labels() YIELD label WHERE EXISTS { (n)-->() } DETACH DELETE n` the subquery took `n` for a new variable, so every `n` was deleted; it is now the `n` of the row, as in Cypher, so such a query can give other rows than in 0.6.4, and a plain `n.k > 1` works there too. For a new variable, use another name in the subquery.
- **GQL's `WHERE` after a `WITH` reads the variables from before the `WITH`, as in Cypher**: `WITH p.name AS n WHERE p.age > 40` was an error and now works, and `WITH p.name AS n WHERE EXISTS { (p)-->() }` now tests the matched `p` where it took any node, so it can give other rows, or an error if `p` is a value or a list. To test for any node, use a new name in the subquery; a `WITH` that aggregates works as before.
- **Cypher refuses a pattern in a `WHERE` that names a variable a `WITH` dropped**: after `WITH x, count(*) AS c`, in any clause after a `WITH x`, or in a `CALL (x) { ... }` that does not import `n`, `WHERE (x)-->(n)` took `n` for any node, so a `DELETE` after it could remove nodes it should keep; it now fails with `Undefined variable`. Add `n` to the `WITH`; if that aggregates, it then groups by `n` too, so its counts can change.
- **One name for a node and an edge in a subquery is an error**: `MATCH (s) WHERE NOT EXISTS { MATCH ()-[s:F]->{1,2}(b) } DETACH DELETE s` deleted every node, and a path or a value of the row used as a longer edge did the same; in an `EXISTS`, `COUNT`, `VALUE` or pattern comprehension this fails now with `GRAFEO-Q002` or `22G12`, as in a plain `MATCH`, and so does one name twice in a body, `(k)-[k:F]->{1,2}(b)` or `(a)-[f:S]->(f:P)`. Give each its own name.
- **A path and a node or edge of one name in a subquery is an error**: `EXISTS { MATCH p = (p)-[:F]->(b) }` ran, and now fails with `GRAFEO-Q002`, as in a plain `MATCH`. Give the path another name, or none.
- **A longer edge of a `CALL` or `OPTIONAL MATCH` needs a list of edges**: a name of the row that holds something else (`CALL (d) { MATCH ()-[d:F]->{1,2}() ... }`) counted 0 or gave null, also for single items of a mixed list, and fails now with `GRAFEO-Q002` or `22G12`. Put a condition in front that takes such values out, for example `FILTER NOT d IS TYPED INTEGER`, or write one edge as `[d]`.
- **A path cannot take the name of a repeated pattern's list**: `MATCH (c) ((x)-[:KNOWS]->(p)){1,2} (d) MATCH p = (a)-->(b) RETURN p` gave the path in 0.6.4 and fails now with `GRAFEO-Q002`, also in one `MATCH`, behind a `WITH *` or in a subquery. Give the path a name of its own.
- **A path search needs an edge under the name of its edge** (Cypher): `shortestPath((a)-[r]->(b))` with a node in `r`, and `shortestPath((a)-[rs*]->(b))` with a list of edges in `rs`, found nothing and fail now with `22G12` or `GRAFEO-Q002`. Give the edge a name of its own, or match a list of edges without the search, `MATCH p = (a)-[rs*]->(b)`; an edge or a null in `r` works as before.
- **A returned name in an `ORDER BY` is always the returned column, also in a subquery** (GQL, Cypher and SQL/PGQ, [#857](https://github.com/GrafeoDB/grafeo/issues/857)): `MATCH (a)-->(b) RETURN b AS a ORDER BY a.name` sorted by the `a` of the `MATCH` and now sorts by `b.name`, and `RETURN p.name AS p ORDER BY p.age` is now an error, since a text has no `age`, and so is `WITH p.name AS p ORDER BY p.age`, which left the rows unsorted. Give the column another name (`RETURN p.name AS name ORDER BY p.age`), or with `DISTINCT` or an aggregate return `p.age` too; a key that repeats a returned item, such as `ORDER BY p.name` here, sorts as before.
- **A sort by a returned map is slower when the map has the name of the variable**: `RETURN p.address AS p ORDER BY p.city` checks each row for a value. `RETURN p.address AS address ORDER BY address.city` does not, and is as fast as in 0.6.4.
- **A condition on a node beside a parenthesized union or a nested repeated pattern is refused**: in GQL and SQL/PGQ, the label in `(s:Person) ((()-[:KNOWS]->()){2}){1} (t)` was ignored, as were a property, a `WHERE` and a name used elsewhere. It is now a syntax error that says where to write the node.
- **A GraphQL mutation with several fields is refused** (`GRAFEO-Q004`): it ran the first and dropped the rest. Send one mutation per field, in one transaction if they belong together.
- **GraphQL refuses arguments that were ignored** (`GRAFEO-Q004`): `deletePerson(name: "Gus", first: 1)` deleted every Gus. A limit, an order or an operator (`age_gt: 30`) beside another argument of a delete, `where: {...}` in an update, and an object in a variable for `where` or `orderBy` now fail; write comparisons for a delete in `where: {...}`.
- **Only `count` takes a `*`** (Cypher and SQL/PGQ): `SUM(*)`, `date(*)` and `COUNT(DISTINCT *)` are syntax errors, where most of them gave null or 0.
- **Python stores a list of floats as it is**: a list of only floats became a vector of 32-bit floats, so `19.99` came back as `19.989999771118164` and `x IN $v` missed values; values stored before keep those digits, and Arrow exports give new ones as `list<double>` instead of `fixed_size_list<float>`, as they do a column with both or with vectors of several lengths. For embeddings, `grafeo.vector([...])` or a vector index on the property gives the small, fast form; such a vector holds numbers only, so one with a text, `None` or a list appended is refused where it was stored as a list.
- **A list of numbers equals the vector it would be stored as**: `=`, `<>`, `IN`, a property map in a pattern, `MERGE`, search filters and `find_nodes_by_property` compare the two that way, where a list never equalled a vector. A `UNIQUE` or `NODE KEY` rule now refuses a list beside the vector it equals, and a new rule fails on data that holds both; a file whose rule already covers both opens, and refuses a write of that value.
- **A property index finds a list and the vector it equals in one lookup**: lists whose numbers are the same as 32-bit floats share an entry and are compared one by one. Lookups, `MERGE` and `UNIQUE` checks on lists of large, consecutive ids are slower than in 0.6.4.
- **A list and a vector have no order in GQL**: `<`, `<=`, `>` and `>=` between them give null, as in Cypher and between two vectors, so `n.v > [1]` no longer returns nodes whose `v` is a vector. `ORDER BY`, `min` and `max` still put lists before vectors.
- **A `\u` escape without a character is a syntax error in GraphQL** ([#858](https://github.com/GrafeoDB/grafeo/issues/858)): `"C:\usr"`, `"\u{1F600}"` and half a surrogate pair fail, where the four characters after the `\u` were dropped, even the closing quote. Write a backslash as `\\`.
- **A SPARQL prefixed name in angle brackets is a syntax error**: `<foaf:name>` beside `PREFIX foaf:`, and `<rdf:type>` in any query, were read as `foaf:name` and `rdf:type`, though they are IRIs of their own by the standard. Write the name without the brackets; for the IRI itself, declare `PREFIX iri: <foaf:name>` and write `iri:`.
- **A comment that is not closed is a syntax error** (GQL, Cypher and SQL/PGQ, [#881](https://github.com/GrafeoDB/grafeo/issues/881)): `RETURN p.name /* LIMIT 1` ran without its `LIMIT`, as a `/*` without its `*/` hid the rest of the query.
- **Cypher refuses `(a)-[r](b)`** ([#881](https://github.com/GrafeoDB/grafeo/issues/881)): a relationship without an arrow or a second dash is a syntax error, where it matched either direction. Write `(a)-[r]-(b)` for that.
- **A subquery beside an aggregate cannot use a variable that is not grouped** (GQL and Cypher, [#860](https://github.com/GrafeoDB/grafeo/issues/860)): `RETURN p.city AS city, count(*) + COUNT { MATCH (p)-[:KNOWS]->() } AS t` gave each city the count of the whole graph and is now an error, as is the same in `HAVING`. A subquery that means a new variable, as in `count(p) + COUNT { MATCH (p:Admin) }`, needs another name for it.
- **`ORDER BY` and `WHERE` after an aggregate cannot use a variable that is gone** (GQL and Cypher, [#860](https://github.com/GrafeoDB/grafeo/issues/860)): an `ORDER BY` subquery that names only such a variable, which did not sort, is an error, also after `WITH DISTINCT`. So is a subquery in the `WHERE` of an aggregating `WITH` that reads one without binding it.
- **`ORDER BY` and `GROUP BY` repeat a returned subquery exactly** (GQL and Cypher, [#860](https://github.com/GrafeoDB/grafeo/issues/860)): after an aggregate or a `WITH DISTINCT`, `ORDER BY` must repeat it with the same inner names or use its alias, and so must `GROUP BY`; another one sorted by the wrong column, not at all, or right by chance.
- **A path name is given once**: two paths of one `MATCH` with the same name fail with `GRAFEO-Q002`, as does a path after a bound variable of that name in a Cypher `MATCH`, `CREATE` or `MERGE` and in parentheses in GQL (`(p = (a)-->(b))`); a later GQL `MATCH p = ...` keeps the rows with the same path. The last path won silently, so a `DELETE` after it removed too many nodes.
- **A value where a subquery's pattern needs a node or an edge is an error**: `MATCH (a) LET d = a.k FILTER NOT EXISTS { MATCH (d:N) } DETACH DELETE a` deleted every node, as did an edge, a path or a list in `d`, in GQL and Cypher, and the same in a `COUNT`, a `VALUE`, a `CALL` or an `OPTIONAL MATCH`; it fails with `22G12` now, or with `GRAFEO-Q002` where the kind is known before the query runs. A null still matches nothing.
- **A plain `MATCH (x)` of a value finds nothing**, as `MATCH (x:N)` always did: over three nodes, `MATCH (a:N) UNWIND [a, 5] AS x MATCH (x) RETURN count(*)` gives 3, where 0.6.4 took each 5 for a node and gave 6.
- **A list of nodes and other items needs a kind test in front of a subquery**: `WHERE EXISTS { MATCH (x:N) }`, `CALL (x) { MATCH (x:N) ... }`, `OPTIONAL MATCH (x:N)` and Cypher's `[(x:N)-->() | 1]` gave the right rows in 0.6.4 and fail at the first item that is no node. Start a `CALL` with the test, `CALL (x) { FILTER x IS LABELED N MATCH ... }`, or make the item null, which works in every form and keeps the row: `LET y = CASE WHEN x IS LABELED N THEN x END`, in Cypher `WITH CASE WHEN x:N THEN x END AS y`.
- **A count in a `CREATE` or `INSERT` leaves out what the clause itself writes** (GQL and Cypher): `MATCH (a:A) UNWIND [1, 2, 3] AS i CREATE (a)-[:R {n: COUNT { (a)-[:R]->() }}]->(:B)` stored 0, 1 and 2 and now stores 0 in all three; the same goes for `EXISTS`, and for a `SET` that also adds the label its value counts. To number the relationships, use the row's own number (`n: i`).
- **A count inside a list in a `SET` reads the labels from before the `SET`** (GQL and Cypher): `MATCH (n:A) SET n:M, n.c = [z IN [n] | COUNT { (z)-[:R]->(:M) }][0]` also counted the `M` it had just given earlier rows, and in Cypher `labels(n)` in such a `SET` now gives the old labels too. If a closed graph type declares `c` only on `M`, this `SET` is an error in Cypher and writes nothing: use `COUNT { (n)-[:R]->(:M) }` without the list, or compute the value in a `WITH` before the `SET`.

### Performance

- **Range filters on number properties run faster**: a range such as `WHERE c.length > $min` on an integer or float property held in memory is tested on the stored values without building a value per row, in range scans and in aggregates over the range. graph-bench's `scan_filter_avg` takes 31% less time than in 0.6.4, `scan_filter` 22% less and `scan_order_limit` 12% less; a property still in its on-file form is read as before.
- **The database file gives its free space back**: after most of the data changed the file held about twice its data, and `compact()` often left it so; `compact()` now leaves at most about a tenth of free space and `close()` usually at most a quarter. A `close()` after such a change writes up to about twice as much as in 0.6.4, while an ordinary checkpoint writes no more than before.
- **A checkpoint after a few new or deleted rows writes only the parts around them**: it wrote every property of the up to 65,536 nodes or edges stored together with them, so in a file with long texts or vectors a few new nodes could rewrite most of the data.
- **A full backup, a save and a first checkpoint usually need less memory**: they read 2,048 nodes or edges at a time (fewer once their values pass 4 MiB), where they copied the values of up to 65,536 before writing the first of them. The files stay the same, byte for byte.
- **A save or a full backup of a database that keeps history is faster when a property has many past values**: saving 60,000 people of whom one in ten has a past value takes 125 ms on Linux where 0.6.4 took 380, and 28% less time on Windows.
- **The first read of long texts and vectors after an open is faster**: `RETURN count(n.text)` over 2,000 texts of 45 KB takes about 90 ms, where 0.6.4 took 1.3 to 1.6 s, and one over 5,000 vectors of 3,072 numbers about 50 ms instead of 180 to 270. A batch of rows no longer starts again for every part of the file it loads.
- **`ORDER BY` a property that is not returned is faster with a `LIMIT`** ([#890](https://github.com/GrafeoDB/grafeo/issues/890), reported by Threadwise): `RETURN n.text AS text ORDER BY n.at DESC LIMIT 20` reads the texts of the 20 rows it returns, where it read every text, which took longest after a reopen. The same goes for a `SKIP` before the `LIMIT` and for a returned property without an alias.
- **A join on two or more variables is faster and takes less memory**: `MATCH (a:P)-[:F]->(b), (a)-[:G]->(b) RETURN count(*)` over 2,000 nodes runs 40% fewer instructions than in 0.6.4. An `EXISTS` that reads two variables of the row, as in `EXISTS { MATCH (a)-[:G]->(b) }`, runs 5% fewer.
- **Conditions on each edge of a repeated pattern are faster**: `MATCH (a) (()-[e:R WHERE e.w > 2]->()){1} (b) RETURN count(*)` over 500,500 edges takes about 180 ms, where 0.6.4 took 365, and longer patterns gain more, as long as nothing else reads the path or `e`. Labels inside a pattern, as in `((:P)-[:R]->(:P)){1,3}`, are now checked at every step (see Fixed), which mostly takes 6% to 17% longer than 0.6.4's check of the two ends alone, but two to four times as long after a `CALL` without `YIELD` or before a `MERGE`, a `CALL` that writes or a `DELETE` without `DETACH`.
- **`startNode(e)` and `endNode(e)` read only the ends of the edge**: `MATCH (a)-[e:R]->() RETURN count(startNode(e).name)` takes about a quarter less time than in 0.6.4, as the properties of `e` stay unread. Stores have a new `GraphStore::edge_ends` for it, with a default that reads the edge, so a store of one's own keeps working.
- **A `MERGE` of a path finds its first node through a property index**: 4,200 rows of `MERGE (a:A {k: i})-[:R]->(b:B {k: i})` over 2,100 keys take 26 ms with an index on `k`, where 0.6.4 took 2.6 s, and 0.8 s without one instead of 2.5. With a key on the last node only, it takes about as long as before.
- **`normalize()` is faster**: in a query over 20,000 texts, ASCII takes about half the time it took in 0.6.4, accented Latin 22% to 72% less, and Greek, Cyrillic, Chinese and Hangul 5% to 32% less. The first text that needs the Unicode tables unpacks them once per process (about 1.5 ms, then 244 KB of memory); the results stay those of Unicode 18.0.
- **Vectors and long lists enter a property index faster**: storing a vector of 768 numbers and adding it to its property index runs 71% fewer instructions than in 0.6.4.
- **Text indexes take less memory**: 38% less in the memory benchmark, because an entry of a word in a text takes 8 bytes instead of 16. The list of a word also grows in smaller steps, which leaves less of it empty.
- **Changing a text that has a text index is faster**: a `SET` or `REMOVE` of the text, or a `DELETE` of its node, no longer goes through every word of the index for each text. The more different words the index holds, the larger the gain.
- **A `scalar` vector index takes no more memory than one without quantization**: it kept a byte per dimension of every vector (26 MB for 68,000 vectors of 384 numbers) that no search read, and search results stay the same. A file from 0.6.4 loses those bytes at the first `compact()`, or at the first checkpoint after a search used the index.
- **The WebAssembly packages are optimized with `wasm-opt`**: `@grafeo-db/wasm-lite` and `@grafeo-db/wasm` stay within 3% of their download size in 0.6.4. Building them on a host other than x86_64 Linux needs the Binaryen release named in `scripts/binaryen.version` on the `PATH`.

### Deprecated

- **Sums of dates and durations that cannot say "out of range" are deprecated in Rust**: use `checked_add_duration`, `checked_sub_duration`, `checked_duration_since`, `checked_add` and `checked_sub` instead of the same names without `checked_` on `Date`, `Timestamp`, `ZonedDatetime` and `Duration`. Until 0.7.0 removes them, the old ones stop at the first or the last value where they wrapped.

### Fixed

- **A subquery whose pattern ends at a node of the row asks for that node** ([#869](https://github.com/GrafeoDB/grafeo/issues/869)): a GQL `EXISTS { MATCH (t)-[:ON]->(i) WHERE t.k = p.k }` matched any node for `i`, and so did, in GQL and Cypher, the second pattern of a `COUNT`, `VALUE` or `EXISTS`, or of an `OPTIONAL MATCH` with a subquery in its `WHERE`, which gave too many rows. A `DELETE` or `SET` after one changed nodes it should have kept.
- **A subquery in the `WHERE` of an `OPTIONAL MATCH` reads the row, also after a procedure call without `YIELD`**: in `CALL a() MATCH (x) CALL b() OPTIONAL MATCH (m) WHERE EXISTS { MATCH (x)-->(q) WHERE q.k = m.k }` the inner `x` was any node, in GQL and Cypher, and so it was with a shortest path, a `FOREACH` or a `CALL { ... }` in place of `CALL b()`. The rows were wrong, and a `DELETE` or `SET` after it changed the wrong nodes.
- **An `EXISTS` in one part of a `MATCH` reads the parts before it**: in `MATCH (a)-->(b), (b)-->(c WHERE EXISTS { MATCH (a)-->(c) })` the inner `a` was any node, so a `DELETE` after it removed too many nodes.
- **A condition behind a comma reads the row around it** (GQL and SQL/PGQ): in `MATCH (d) WHERE NOT EXISTS { MATCH (c), () (()-[k WHERE d.age > 30]->()-[]->()){2} (c) } DETACH DELETE d` the `d` inside was null, so every node was deleted. The same held for a union (`|`) after the comma, in a `COUNT`, a `VALUE`, an `OPTIONAL MATCH` and a subquery in a `CALL`, and where the pattern names `d` again only later.
- **Built-in embeddings give the model's own vectors** (`embed` builds only): none of the three presets could be loaded, and any other model got its text without the special tokens, with the first word's vector for the whole text where a model gives one vector per token. Such a model now needs `pooling` (`'mean'` or `'cls'`), and vectors stored from a model other than a preset have to be made again.
- **A write on a Rust `Session` shared by threads is kept**: an `INSERT` could return `Ok` and be lost when a statement on another thread failed at the same time, or go to the graph that statement used.
- **Writes after a refused or panicked one are kept**: a write on a session with an open stream (`session.execute_lazy()` in Python) was refused, and then every later write on it reported success and was lost, as after a caught panic. The write beside the stream is still refused; later ones are saved.
- **An open transaction finds its values after another write changed their type**: when every value of a property was removed and set again as another type (texts, then numbers), a transaction that began before found no node by the old value. `MATCH (q) WHERE NOT EXISTS { MATCH (p {m: 'text'}) } DELETE q` in it deleted every `q`.
- **A filter on an older version keeps its rows after a reopen**: with history kept, `p.n = 100`, `IN`, `<` or `STARTS WITH` as of an earlier epoch found nothing in a file that was closed and opened again, if the values had changed since. Files written by 0.6.4 read right without a rewrite.
- **A pattern condition reads names the pattern reaches later**: the `p.k` of `OPTIONAL MATCH (x {k: p.k})-[:R]->(p)`, and of a subquery's pattern such as a GQL `EXISTS { MATCH (t {k: p.k}) WHERE t.v > p.v }`, was read as null, so nothing matched. A `DELETE` of the rows without a match then deleted every row's node.
- **A condition in a `MATCH` pattern may read an element after it**: `MATCH (a {k: b.k})-->(b)`, and in GQL `MATCH (a WHERE b.k = 3)-->(b)`, failed with `Undefined variable` and now give the rows of the same condition in the `WHERE` of the `MATCH`.
- **A subquery inside a pattern names the elements of its whole `MATCH`**: in GQL's `(d WHERE EXISTS { MATCH (a:P) })<-[:R]-(a)`, and in a property map in GQL and Cypher, the subquery's `a` was a node of its own, so the condition held for the wrong rows, also in a `DELETE`. Where the name cannot be known yet, inside a path search, a repeated pattern or one side of a union of patterns, it is now an error (`GRAFEO-Q004`).
- **An edge in parentheses keeps its quantifier**: in GQL, `((a)-[:R]->{1,3}(b) WHERE a.k > 0)`, `(p = (a)-[:R]->{1,3}(b))` and `((a)-[:R]->{2}(b)){2}` followed the edge as if it had none, so longer paths were missing. Such an edge below a quantifier without an upper bound, or of more than 16 repetitions, is now an error (`GRAFEO-Q004`).
- **The `WHERE` of an edge with a quantifier inside a repeated part holds for each of its edges**: in GQL, `((a)-[r:R WHERE r.w > 1]->{1,2}(b)){1,2}` followed that edge once per repetition, so longer paths were missing; with another edge in the part, as in `((a)-[r:R WHERE r.w > 1]->?(m)-[:R]->(b)){1}`, so were other paths, here those without `r`. The part's own `WHERE`, as in `((a)-[r:R]->{1,2}(b) WHERE r.w > 1){1,2}`, sees `r` as the list of those edges, so reading a property of it is an error now.
- **A bound list of edges works in `*1`, `*1..1` and `*0..1`**: Cypher's `WITH a, [r] AS rs MATCH (a)-[rs*1]->(b)` was refused, while `[rs*1..2]` worked; it matches the walk over those edges now.
- **`INSERT` may use a name again that a `WITH` left out**: in GQL, `MATCH (b)-[:R]->(x) WITH b INSERT (x:Log)` was refused because of the earlier `x`, and `WITH b INSERT (x)` wrote nothing; both make a new node now, as in Cypher.
- **A property of a repeated edge is no longer null without an error**: `e.w` after `-[e:KNOWS]->{1,3}` fails in GQL and SQL/PGQ, and `INSERT (x)` after `(s) ((x)-[:KNOWS]->(y)){2} (t)`, which made a new node, does too. `sum(e.w)` over a repeated pattern of several edges was null and is now computed for each path.
- **`SAME`, `ALL_DIFFERENT` and `property_values` take what an expression gives**: `SAME(startNode(r), a)` and `property_values(es[0])` were null; only a plain name worked.
- **An edge with `{1}` of its own is also a list in the `WHERE` of its parentheses**: in GQL, `size(r)`, `r[0].w` and `ALL(x IN r WHERE x.w > 1)` in `((a)-[r:R]->{1}(b) WHERE ...)` were null, so nothing matched; they read a list of that one edge now, and `r.w` stays its property.
- **Parentheses without a quantifier change nothing**: in GQL, the `e` of `((a)-[e:R]->(b) WHERE a.k > 0)`, and every inner variable of a longer pattern, was a list, so `e.w` was null, `sum(e.w)` gave a row per edge instead of one over all rows, and a later pattern on `b` found nothing; they are the edge and the node now. `(a)((x)-[:R]->(y))` ignored the part in parentheses, so a `DELETE` after it removed nodes without such an edge and an `INSERT` wrote the first node alone; that `INSERT`, and a union of patterns in that place, are errors now.
- **The `WHERE` of parentheses also holds for the match without an optional edge**: in GQL and SQL/PGQ, `((a)-[r:R]->?(b) WHERE r.w > 2)` kept every node as a match without the edge, whatever the condition gave, so a `DELETE` after it removed too many nodes.
- **An edge in SQL/PGQ parentheses without a quantifier is one edge**: in `((a)-[r:R]->(b) WHERE a.k > 0)`, `r` was a list, so `r.w` was null in `COLUMNS`; it is the edge's value now, and `length(r)`, `size(r)`, `nodes(r)` and `edges(r)` are null, as without the parentheses, so a `WHERE` that compares them keeps no row. For those, name the path (`p = ((a)-[r:R]->(b) WHERE ...)` with `length(p)`) or give the edge `{1}` (`-[r:R]->{1}`), where `r` stays a list and `r.w` in `COLUMNS` is refused; both also work in 0.6.4.
- **A repeated pattern asks its labels and properties of every step**: in GQL, `((a:Person)-[:KNOWS]->(b {active: true})){1,3}` checked `a` at the first node of the path and `b` at the last only, so paths through other nodes matched, also before a `DELETE`; an `EXISTS` or `COUNT` on a node in its `WHERE` looked at the wrong nodes when the edge had a name. A label or condition for the ends alone goes beside the pattern, `(s:Person)((a)-[:KNOWS]->(b)){1,3}(t)`.
- **Two conditions on the edges of one path keep their names apart**: in `MATCH (f:P) MATCH p = (f)-[:R]->{1,3}(t) WHERE all(e IN edges(p) WHERE f.keep IS NULL) AND all(f IN edges(p) WHERE f.w > 2) DETACH DELETE f`, the first condition read the edge in place of the node `f`, so nodes with `keep` were deleted too. The same went for reads, in GQL and Cypher.
- **`DISTINCT` stays fast with a condition on each edge of a path**: `-[e:KNOWS WHERE e.w = 1]->{1,8}(b)` with `RETURN DISTINCT b` followed every path, and on a dense graph ran out of the memory for one search; it now visits each node once, as without the condition.
- **A name used twice in a repeated pattern is one element**: in GQL, both `x` of `((x)-[:R]->(m)-[:R]->(x)){1,2}` are one node in each repetition; they were not compared, so other paths matched, also before a `DELETE`.
- **A pattern repeated zero times asks nothing of its own nodes**: in GQL and SQL/PGQ, `(s) ((:P)-[:R]->()-[:R]->()){0,1} (t)` gave no path without a repetition for an `s` that is not a `:P`, so a `DELETE` of the nodes without a match took too many. The same pattern before `(t WHERE t.k = 1)` failed with an undefined variable.
- **`DIFFERENT EDGES` works with a repeated pattern of several edges**: `MATCH DIFFERENT EDGES ((a)-[:R]->(b)-[:R]->(c)){1,2}` matched nothing.
- **A condition on the last node of a path search may read an edge or a node of the path**: `ANY (d)-[e:R]->(b WHERE e.w = 4)` looked at one path per pair of nodes and missed the others, and `ANY SHORTEST` refused it; both now search only the paths that meet it, also in a subquery. A condition on the whole path, on a repeated edge, on two elements or in a subquery is an error (`GRAFEO-Q004`), where `ANY` answered from one path; without `ANY`, `RETURN DISTINCT` gives the pairs.
- **`ANY` compares an edge with the node it leads to in one search**: `ANY (d)-[e:R WHERE e.w = b.k]->(b)` searched once per pair of nodes, and on a large graph ran into the path expansion limit.
- **A variable may be called `a_age` beside the property `a.age`** ([#871](https://github.com/GrafeoDB/grafeo/issues/871), [#882](https://github.com/GrafeoDB/grafeo/issues/882)): a query that groups, aggregates or sorts by `a.age` read the variable or alias instead, so sums were wrong and a `DELETE` or `SET` after `ORDER BY a.age LIMIT 1` changed the wrong node. In a grouping SQL/PGQ query, `GROUP BY a.name`, `MIN(a.name)` and `ORDER BY a.name` read the column of `COLUMNS (a.name AS who)`, whatever its name and also where the `SELECT` renames it, and so does `SELECT city AS x ... GROUP BY city ORDER BY city`, which was an error; `ORDER BY` a property that is not grouped is an error, where it sorted by a column called `a_name`.
- **`percentileDisc` takes the first value that reaches the percentile, in Cypher and SQL/PGQ** ([#878](https://github.com/GrafeoDB/grafeo/issues/878)): 0.9 over the values 1 to 5 is 5, where it gave 4. GQL keeps the rule of its standard, by which it is 4, and `percentileCont` is unchanged.
- **`percentileDisc` of integers is an integer, in Cypher and SQL/PGQ**: it gives one of the values as it is, also above 2^53, where a float was another number and matched no node. In Cypher, `percentileDisc(x, 0.5) / 2` over the values 1 to 5 is now 1, where it was 1.5; `/ 2.0` still gives 1.5.
- **Cypher path lengths are integers like any other** ([#880](https://github.com/GrafeoDB/grafeo/issues/880)): `[*0x2]` is two steps, and a lower bound that does not fit in 32 bits, such as `[*4294967296]`, is an error; both were read as 1, also before a `DELETE`.
- **The alias of a pattern comprehension stays out of the items beside it** ([#876](https://github.com/GrafeoDB/grafeo/issues/876)): `RETURN COUNT { (a)-[x]->() } AS n, [(a)-->(b) | b.name] AS x` gave 0 for `n` or failed, and in a `WITH` a `DELETE` after it could take the wrong nodes. An alias with the name of a variable (`[(a)-->(b) | b.name] AS a`) works too.
- **A variable may be called `inf`, `infinity` or `nan`** ([#879](https://github.com/GrafeoDB/grafeo/issues/879)): `MATCH (inf:Person) RETURN inf` gave the number, `WITH p, p.age AS inf WHERE inf < 35` compared with it, also before a `DELETE`, and `SET p.seen = inf` stored it. Where no variable has the name, the word is still the number.
- **A name given again by `UNWIND`, `FOR`, `LET`, `FOREACH` or `LOAD DATA` means the new value everywhere**: `SET`, `REMOVE`, `DELETE`, `MERGE`, patterns and subqueries used the variable that had the name before, so `LET m = z DETACH DELETE m` deleted the old `m`.
- **An imported variable ends when its name gets a new value**: in `CALL (m) { UNWIND [7] AS m WITH 1 AS x RETURN m AS j }` the last `m` is an undefined variable, as after `WITH 7 AS m`, where it gave 7 or, after an aggregation, the imported value. A path that a GQL `CALL` without a scope clause names again (`CALL { MATCH p = ... }`) ends the import `p` too.
- **A `LET` after a `WITH` runs after its `WHERE`**: `WITH m WHERE m.i = 3 LET m = 5` gave no row, and `WITH n LET a = 1, b = a` failed. After `WITH count(*) AS c LET c = 0 - c`, `ORDER BY count(*)` is refused, where it sorted by the new `c`.
- **A label test works on edges and on any expression**: `e:KNOWS`, `e IS LABELED KNOWS` and `startNode(e):Person` were null, so neither they nor their `NOT` kept a row, and a `NOT EXISTS` with one held for every node, also before a `DELETE`. `IS SOURCE OF`, `IS DESTINATION OF`, `IS DIRECTED` and `property_exists` take an expression such as `startNode(e)` too.
- **`property_exists` and `IS DIRECTED` of a null are null**: they were false, so `OPTIONAL MATCH (a)-[e]->(b) FILTER NOT property_exists(b, 'name')` kept the rows without a `b`.
- **A `LET` may be long**: definitions that do not read one another no longer count one by one toward the plan depth limit of 128.
- **The item and the position of a `FOR` need two names**: `FOR x IN xs WITH ORDINALITY x` is a syntax error (ISO/IEC 39075 14.8), where `x` was the position.
- **Cypher's `LOAD CSV` keeps the clauses before it**: a `CREATE`, `SET` or `DELETE` before it did nothing, without an error, and the rows of a `MATCH` or `UNWIND` were dropped. The file's rows now join each row before them, as with GQL's `LOAD DATA`, and `LOAD CSV` may stand in a `CALL { }` body, where it was a syntax error.
- **A long chain of clauses or hops no longer ends the process**: 3,000 `MERGE` or `OPTIONAL MATCH` clauses, or 1,500 `UNWIND` before a `CREATE`, give the plan depth error in Cypher, and so do as many clauses in the body of a GQL `EXISTS` or `COUNT`. The same holds for 3,000 `OPTIONAL MATCH` in a SQL/PGQ `GRAPH_TABLE`, and for 3,000 patterns or hops in one `OPTIONAL MATCH`, one side of a GQL path union, one Cypher pattern comprehension or a subquery in the `WHERE` of an `OPTIONAL MATCH`, and for as many steps such as `out()` in the traversal inside a Gremlin `where()`, `not()`, `and()`, `or()` or `choose()`.
- **A very long pattern gives the plan depth error**: a path of more than 128 edges in a `MATCH` is refused at once wherever it stands, also behind a comma and in a subquery (GQL, Cypher and SQL/PGQ). `INSERT`, `CREATE` and path searches such as `ANY SHORTEST` still take a path of any length.
- **A syntax error far along a line gives its message**: an error past character 65,535 of one line, as in a generated statement, panicked while its position was drawn. It now shows the line and the place of the error like any other.
- **Thousands of conditions beside an `EXISTS` run**: a filter with about 8,000 conditions and one `EXISTS` overflowed the stack, in GQL and Cypher.
- **A filter may hold any number of `EXISTS`**: a few hundred to a thousand and more `EXISTS` or `COUNT` subqueries in one filter, result list, sort list or grouping list ended the process, in GQL, Cypher, Gremlin (`and()`) and SPARQL. `EXPLAIN` and `PROFILE` show the `EXISTS` of one filter side by side, a line each.
- **An `OPTIONAL MATCH` after a `WHERE` with a subquery finds its matches** ([#863](https://github.com/GrafeoDB/grafeo/issues/863)): a filter before it that holds an `EXISTS`, a negated pattern or `rand()` was asked of its matches too, which then came back null, in GQL and Cypher. A `SET` or `DELETE` after it wrote or kept the wrong rows.
- **A pattern comprehension reads its row inside a subquery** ([#864](https://github.com/GrafeoDB/grafeo/issues/864)): in `[(q)<-[:KNOWS]-(r) WHERE (p)-[:LIVES_IN]->(:City) | r.name]` the `p` was any node, so the list, and a `SET` or `DELETE` that reads it, was wrong.
- **An `EXISTS` that comes back to its own node finds that node** ([#865](https://github.com/GrafeoDB/grafeo/issues/865)): `EXISTS { MATCH (n)<--()-->(n) }` was true for two different nodes, so a `DELETE` or `SET` after it changed nodes it should have kept, in GQL and Cypher.
- **An `OPTIONAL MATCH` that comes back to its start finds its matches after another one** ([#866](https://github.com/GrafeoDB/grafeo/issues/866)): `OPTIONAL MATCH (p)-->(c) OPTIONAL MATCH (p)-->(q)-->(p)` gave a null `q` when `c` was bound before, and a `SET` on `q` did nothing.
- **An `EXISTS` answers for each value of the row, null included** ([#867](https://github.com/GrafeoDB/grafeo/issues/867)): `EXISTS { MATCH (:Person) WHERE x IS NULL }` was false for a null `x`, and two times or datetimes of one moment with different offsets shared one answer, in GQL and Cypher. A `DELETE` or `SET` after a `NOT EXISTS` changed nodes it should have kept.
- **The path of a subquery is its own**: after `MATCH p = ...`, an `EXISTS { MATCH p = (b)-->()-->(c) }` asked for the path of the row, so a `DELETE` after a `NOT EXISTS` removed nodes it should have kept, in GQL and Cypher. A GQL `EXISTS` whose `WHERE` reads its own path (`length(p) = 2`) no longer fails with an internal error.
- **An `EXISTS` is true for every row its body gives** ([#870](https://github.com/GrafeoDB/grafeo/issues/870)): `EXISTS { MATCH (b:Person) OPTIONAL MATCH (b)-[:KNOWS]->(a) }` was false for an `a` that nobody knows, so a `DELETE` after a `NOT EXISTS` removed nodes it should have kept, in GQL and Cypher. The same went for a GQL union of patterns with `a` on one side only, and a `COUNT` of a union that reads the row works, where it failed with an internal error.
- **A subquery with a repeated pattern of several edges reads the row around it**: in GQL, the `n` of `EXISTS { MATCH (s)((x)-[:R]->(y)-[:R]->(z)){2}(t) WHERE n.age < 30 }` was null there, also in `COUNT` and `VALUE`, so a `DELETE` with a `NOT EXISTS` took every `n`; a range such as `{1,2}` there failed with an internal error.
- **A null is no node in a pattern of that node alone**: after an `OPTIONAL MATCH` that found no `b`, `MATCH (b)` drops the row, as `MATCH (b:City)` did, and `COUNT { MATCH (b) }` is 0. It kept the row, so a `SET` after it wrote to it.
- **A `COUNT` counts a loop once**: `MATCH ()-[e]-(c)` in a `COUNT` that reads the row's `e` gave 2 for an edge from a node to itself, where the same `MATCH` gives one row, so `WHERE COUNT { ... } = 2 DELETE e` deleted it too, in GQL and Cypher.
- **A Cypher map projection of null is null** ([#861](https://github.com/GrafeoDB/grafeo/issues/861)): after an `OPTIONAL MATCH` without a match, `f {.name}` gave `{name: null}`, so `collect(f {.name})` held it, `IS NULL` missed it and `SET p += f {.name}` deleted `p.name`. A property that an existing node lacks is still a null entry.
- **`localdatetime` and `localtime` keep the local fields of a value with an offset** ([#805](https://github.com/GrafeoDB/grafeo/issues/805)): both, and `CAST` to `LOCALDATETIME` and `LOCALTIME`, give 12:00 for 12:00+01:00, where `localdatetime` gave 11:00 and `localtime` kept the offset.
- **A duration map keeps its fractions and its milliseconds** ([#805](https://github.com/GrafeoDB/grafeo/issues/805)): `duration({days: 1.5})` is `P1DT12H`, where the fraction was cut and `milliseconds` and `microseconds` were ignored. A duration that does not fit raises `22003`.
- **An offset is written with its seconds**: a time or datetime at `+02:05:59` was written with `+02:05`. In Python such a value comes back as `grafeo.Time` or `grafeo.ZonedDateTime`, which passes back unchanged.
- **`datetime` and `time` keep the offset of a map in GQL** ([#805](https://github.com/GrafeoDB/grafeo/issues/805)): `datetime({year: 2024, month: 3, day: 15, hour: 12, timezone: '+02:00'})` is the instant 10:00, as for a text, and `time({...})` keeps the offset, where both dropped it.
- **A temporal text is read to its end**: text past the value (`P1D junk`, or an offset after nine digits of a fraction) was dropped or panicked, and signs (`2024-+3-+5`) and offsets past 18 hours were taken; such a text now reads as no value.
- **The CLI's npm platform packages say Apache-2.0**: `@grafeo-db/cli-linux-x64` and the other four named AGPL-3.0-or-later as their licence in every version up to 0.6.4, while Grafeo and `@grafeo-db/cli` are Apache-2.0.
- **The packages carry the notice for Unicode's data**: every package and archive with a compiled Grafeo now ships `NOTICE` and `LICENSE-UNICODE`, for the Unicode tables `normalize()` uses.
- **The packages carry the licences of the crates in them**: every package and archive with a compiled Grafeo now ships `LICENSE-THIRD-PARTY`, with the licence and notice texts of the Rust crates and the standard library it is built from. Up to 0.6.4 these texts were missing.
- **A saved in-memory database keeps its history and its graph model** ([#854](https://github.com/GrafeoDB/grafeo/pull/854)): a file written with `save()` opened without history retention, so its past states could not be read and the next write dropped them, and an RDF database opened as a property graph, also after `to_memory()`. A database made `without_backward_edges()` stays without them in the file too.
- **A clause before a write no longer sees what the write did for earlier rows**: in GQL and Cypher, a property, label or edge read by a `WITH`, `LET` or `WHERE` before a `SET`, `REMOVE`, `DELETE`, `MERGE`, `FOREACH` or writing `CALL` has its value from before that clause in every row; with one node in several rows, or a `MERGE` over rows it changes, later rows got the new value or were lost. Such a statement now keeps its rows in memory until the write starts, within the query memory limit, and `EXPLAIN` marks it `[rows first]`; bulk loads that `MERGE` edges between nodes they look up still stream.
- **Rows kept before a write take the memory they are counted for**: a `MERGE` after a `SET`, whose rows come from a lookup per row, kept about 170 KB per row, past the query memory limit. It now keeps the rows' values only (2.2 MiB for 4,000 rows, before 689 MiB).
- **GraphQL fragments hold relationships, aggregates and other fragments**: `fragment F on Person { name knows { name } }` gives what its fields give in place, where only its plain fields were read and the rest was dropped without an error. Such a query now follows its relationships, so its columns and rows change.
- **A GraphQL fragment that includes itself is an error**: it ended the process, directly or through another fragment.
- **A GraphQL type condition leaves out fields, not rows**: `{ person { name ... on Employee { dept } } }` returns every person, with a null `dept` for the others, where it returned employees only. A named fragment now checks its type too, so it shows no `dept` of others, and one on a label no node has returns no rows; over RDF a condition still filters the rows.
- **`@skip` and `@include` read variables, and count on root fields and mutations**: `name @skip(if: $brief)` takes the parameter or its declared default, and `createCity(name: "Prague") @skip(if: true)` writes nothing. Both were ignored there.
- **A GraphQL delete follows all of its arguments**: `deletePerson(name: "Gus", age: 25)` deleted every Gus, whatever the age. `where` filters as in a query, so `deletePerson(where: {age_gt: 30})` now deletes, where it deleted nobody.
- **A variable filters in a GraphQL delete or update**: `deletePerson(name: $name)` matched nobody. Without a value for the variable the mutation fails and writes nothing.
- **GraphQL writes objects, and variables in lists and objects**: `createPerson(tags: ["new", $tag], address: {city: "Prague"})` stored a null in the list and no `address`, and `name_in: ["Alix", $name]` missed the second name.
- **GraphQL counts follow their filters**: `personCount(name: "Gus")` and `personAggregate(name: "Gus") { count }` counted every person. `person(orderBy: {name: ASC}) { _count }` no longer fails with an internal error.
- **`opt_in: true` filters on the property in GraphQL**: a name that ends in `_in` is an operator only when its value is a list, so `{ person(opt_in: true) { name } }` finds its people.
- **A null limit in a variable is no limit in GraphQL**: `person(first: $n)` with a null `$n` gives every person, where it failed. A null `where` counts as none too.
- **A GraphQL field given twice is one field**: `{ person { knows { name } knows { age } } }` follows the relationship once, where it paired every match with every match, and a repeated `name` no longer fails as a duplicate column.
- **Several GraphQL root fields line up by column name**: `{ person { name } person { age } }` returns `name` and `age`, null where a root field has no such column, where the ages stood under `name`.
- **A GraphQL root field over RDF without selections is one column**: `{ a: person(name: "Gus") }` gives the subject as `a`, where the argument added a column with its value and the alias was dropped.
- **A stored procedure that writes runs for every row**: a call of one was planned as a read, so a `LIMIT` or a `WHERE` after it could stop its writes and a later clause could read the graph before they were done. It is now planned as the same body in an inline `CALL`, and `EXPLAIN` shows the steps that adds.
- **External access holds for every procedure a statement runs**: in a session without it, a procedure that needs it fails with `42501`, and its writes are undone.
- **A property set after a map holds in GQL**: `SET n = {id: 9}, n.name = 'x'` and `SET n += {name: 'y'}, n.name = 'x'` lost the `'x'` without an error; property and map items now apply in the order written, as in Cypher, so `SET n += {k: 7}, n.y = n.k` gives 7 instead of the old `k`. A `UNIQUE` property follows that order too: `SET a = {key: 1}, b.key = 2` ran while `b` held 1 and is now refused.
- **`ORDER BY` sorts by the column it names after `DISTINCT` or an aggregate**: `RETURN DISTINCT -m AS m, m AS o ORDER BY m` sorted by `o` without an error in GQL and Cypher, and a `LIMIT` after it could return the wrong rows; a name that is a column's alias now reads that column.
- **`ORDER BY` reads a variable that `RETURN` renames** ([#857](https://github.com/GrafeoDB/grafeo/issues/857)): `RETURN x AS y ORDER BY -x` left the rows unsorted without an error, so a `LIMIT` kept the wrong ones, and `ORDER BY x` was an internal error. A key that reads a new column beside a variable of the input (`RETURN x AS y, 1 AS k ORDER BY x + k`) now sorts too.
- **`ORDER BY` a subquery sorts by this row's answer** ([#868](https://github.com/GrafeoDB/grafeo/issues/868), [#857](https://github.com/GrafeoDB/grafeo/issues/857)): with a key such as `COUNT { (p)-->() }`, or a computed key before one that is not returned (`ORDER BY abs(d) DESC, p.g`), a `LIMIT` kept the wrong rows, and a `WITH` that renames `p` or leaves it out did not sort at all, in GQL and Cypher. A `DELETE` or `SET` after such a `LIMIT` changed the wrong nodes.
- **`ORDER BY m._id` with a `LIMIT` keeps the right rows** ([#882](https://github.com/GrafeoDB/grafeo/issues/882)): `MATCH (n) RETURN n AS m, n.text AS text ORDER BY m._id DESC LIMIT 1` did not sort when it also returned a property, and gave any row. The same holds for `_source` and `_target` of an edge, and for a `CALL { ... }` that returns `m` under such an `ORDER BY`, with or without a `LIMIT`, and for a GQL `RETURN` before `NEXT`, where a `DELETE` took the wrong node.
- **`ORDER BY` before `NEXT` reads the new columns** (GQL): over one that hides a variable (`RETURN p.meta AS p ORDER BY p.rank LIMIT 1 NEXT ...`) it sorted by the hidden variable, so a `DELETE` after the `NEXT` could take the wrong node. A key over an alias of `rand()` was not sorted there, and a `CASE` over a new column beside a variable the `RETURN` leaves out was an error; both sort now.
- **`RETURN DISTINCT` gives a row once whatever its `ORDER BY` reads**: in GQL and Cypher, `RETURN DISTINCT q.k AS k ORDER BY COUNT { (p)-->() }` gave a `k` once for each count, and `RETURN DISTINCT q ORDER BY q.k, rand()` a `q` for each match, so a `CREATE` after a `CALL { ... }` with it ran too often. Each row now comes at its first place in the order.
- **`WITH DISTINCT *` gives each row once** ([#873](https://github.com/GrafeoDB/grafeo/issues/873)): `MATCH (a)-->() WITH DISTINCT * RETURN a.name` gave `a` once per edge in GQL and Cypher, as the unnamed node and edge were compared too, and so did GQL's `RETURN DISTINCT * NEXT`. A write after it now runs once per different row, and a count or a `SKIP` sees fewer rows.
- **`RETURN *` returns a variable whose name starts with `_`**: in GQL and Cypher, `UNWIND [1, 2] AS _x RETURN *` gave rows without a column, also for a column of a procedure, and Cypher's `WITH *` beside an aggregate dropped it too. A write after such a star ran too few times: `CALL { UNWIND [1, 2, 2] AS _x RETURN DISTINCT * } CREATE (:Log)` created one node, not two.
- **`RETURN *` returns the columns a `CALL { ... }` gives without an alias**: in GQL and Cypher, `CALL { CALL { MATCH (n) RETURN n.age } RETURN DISTINCT * } CREATE (:Log)` created one node instead of one per age, and Cypher's `WITH *` beside an aggregate dropped the column too. Where two `CALL`s in a body give such columns of one name, a `*` that compares its rows (`RETURN DISTINCT *`, a side of a `UNION`, `WITH *, count(*)`) is now an error instead of a wrong count.
- **A `CALL { ... }` runs for each row that has no column**: in GQL, and with Cypher's `CALL (*) { ... }`, `CALL { MATCH (:W) RETURN * } CALL { CREATE (:Log) }` created nothing, and a body's rows were missing.
- **A node or an edge from a sorted `CALL { ... }` stays that node or edge** ([#886](https://github.com/GrafeoDB/grafeo/issues/886)): in GQL and Cypher, `CALL { MATCH (p)-[r]->(q) RETURN q ORDER BY r.since LIMIT 1 }` returned `q` as a map, because the `ORDER BY` reads what the `RETURN` leaves out. `q IN list` was then false and `labels(q)` null, and `WHERE NOT z IN collect(q) DETACH DELETE z` deleted the nodes to keep.
- **A Cypher `UNION` in a `CALL { ... }` needs a `RETURN` on every side or on none**: `CALL { MATCH (q:P {k: 1}) RETURN q UNION ALL MATCH (q:P) SET q.x = 1 } RETURN q` ran and gave every `P` of the second side too; it is now the error the same `UNION` gives outside a `CALL`. Without a `RETURN` on any side, or with a side that is only `CALL p() YIELD x`, it runs; after another clause or in a `CALL (w) { ... }` that side needs `RETURN x`, where the other side's values were lost.
- **A Cypher list of nodes or edges in a `WHERE` holds those nodes and edges**: `WHERE NOT z IN [(w)-->(x) | x] DETACH DELETE z` deleted every node, also the listed ones, because the list held maps. The same list in a `WITH` or `RETURN` was right.
- **A node or an edge from a GQL `VALUE { ... }` is that node or edge**: after `LET q = VALUE { MATCH (x:Person) RETURN x ORDER BY x.age LIMIT 1 }`, `z = q` was false for every node and `MATCH (q)-->()` an error, so `WHERE z <> q DETACH DELETE z` deleted `q` too. As for a matched node, and also after a sorted `CALL { ... }`, `q._id` is now null (use `id(q)`), and `SET z.n = q` fails with `GRAFEO-Q006` where it stored a map.
- **A name that `CALL ... YIELD` binds is not bound again**: after `MATCH (n) CALL grafeo.labels() YIELD label AS m`, `CREATE (m:Q)` and `MERGE (m:Q)` fail with `GRAFEO-Q002`, and `MATCH (n)-->(m)` with `22G12`, where each replaced the yielded value. Give the new node a name of its own.
- **Cypher's `WITH *` and `RETURN *` beside an aggregate keep a yielded name**: `CALL ... YIELD label AS m WITH *, count(*) AS c` groups by `m` too, where the name was left out; the same holds for an unnamed `n.i` that an inline `CALL` returns, and for a `RETURN *` that ends a subquery, also in GQL. A name given again beside the `*`, such as `WITH *, 5 AS m`, is refused as for any other variable.
- **An `EXISTS` in Cypher reads a yielded name**: in a `WHERE` after `CALL ... YIELD m MATCH ...`, `EXISTS { ... WHERE m = 'W' }` was false for every row and `NOT EXISTS` true, without an error.
- **A GQL `MERGE` of a path no longer makes a second node for a bound name with a label or a property**: `MATCH (n:City {id: 1}), (a:City {id: 2}) MERGE (n)-[:R]->(a:City)` fails with `GRAFEO-Q002`, as in Cypher, and so does a bound name for the edge. Write the bound node's name alone, `MERGE (n)-[:R]->(a)`.
- **GQL's `GROUP BY` takes a `RETURN` alias also when a variable has its name**: `MATCH (p:Person) RETURN p.gender AS p, count(*) AS n GROUP BY p` groups by gender, where it was refused as ambiguous. It is refused when another item that is not a grouping key reads that name, as in `RETURN m % 2 AS m, sum(m) AS s GROUP BY m`, which ran after a `CALL ... YIELD m` that follows another clause.
- **A node takes its own `UNIQUE` value in another form**: `SET n.k = 1.0` on the node that holds 1 failed as a duplicate of itself.
- **An `EXISTS` after a union of path patterns reads the nodes of every side**: in `MATCH (d)-[:R]->(b) |+| (d)-[:S]->(a) WHERE NOT EXISTS { MATCH (a:P) }` no `a` was found because the first side does not bind it, so a `DELETE` removed the wrong nodes and some queries failed with `GRAFEO-Q006`. With the sides the other way round it was right.
- **Two `\u` escapes that hold a surrogate pair are one character** ([#858](https://github.com/GrafeoDB/grafeo/issues/858)): `'\ud83d\ude00'` is 😀 in GQL, Cypher and SQL/PGQ, where it stayed text (a value stored that way keeps the text), and in GraphQL, where it was dropped. Gremlin reads `\u` escapes too: `'\u00e9'` is `é`, where it gave `u00e9`.
- **A `WHERE` after an aggregating `WITH` may compare a column with the aggregate**: in GQL, `WITH a.k AS k, count(*) AS c WHERE k < c` gave no rows and a condition over swapped names (`WITH a AS b, b AS a, count(*) AS c`) read the old ones, so a `DELETE` after it took nothing or the wrong nodes. `WHERE a.k < c`, which gave no rows, and `WHERE a.k = 1 OR c > 2`, which could lose some, are now errors: use the column `k`.
- **An aggregate may have the name of a variable or a grouping key** ([#877](https://github.com/GrafeoDB/grafeo/issues/877)): in GQL, Cypher and SQL/PGQ, `RETURN x AS y, count(*) AS x` and ``RETURN n.city AS c, count(*) AS `n.city` `` gave the other column the count, and a write after such a `WITH` used it. Beside `count(*) AS x`, an item such as `x + count(*)` now reads the variable `x`, so it is an error unless `x` is a grouping key.
- **Two subqueries beside an aggregate keep their own values** ([#860](https://github.com/GrafeoDB/grafeo/issues/860), [#862](https://github.com/GrafeoDB/grafeo/issues/862)): in GQL and Cypher, `RETURN COUNT { ... } AS a, COUNT { ... } AS b, count(*)` gave `a` the value of `b`, and `GROUP BY` and `ORDER BY` took one subquery (`EXISTS`, `VALUE` and pattern comprehensions too) for another.
- **`(a + b)[0]` and `a + b[0]` are two values beside an aggregate**: in GQL and Cypher, `RETURN (a + b)[0] AS x, a + b[0] AS y, count(*)` gave both columns the same value, and a `CREATE` after a `WITH` like it stored the wrong one.
- **A count in a GQL `VALUE { }` keeps its `GROUP BY`, `SKIP` and `LIMIT`**: `VALUE { MATCH (p:Person) RETURN count(*) AS n GROUP BY p.city ORDER BY n DESC LIMIT 1 }` gave the count of all people, and now that of the largest city. In a `SET`, `INSERT` or `MERGE`, in a `FOR` list or in a list comprehension, such a count now fails, where it could give the count of all rows; put it in a `LET` before the clause.
- **`HAVING` in a `CALL` body reads the variables the body imports**: `CALL (n) { ... HAVING count(*) > n.min }`, or a subquery over `n` there or in the `WHERE` of a GQL `WITH` with an aggregate, did not find `n` and kept the wrong groups.
- **The `MATCH` clauses in a GQL `VALUE { }` share their variables**: `VALUE { MATCH (a {k: 1}) MATCH (a)-->(b) RETURN max(b.k) }` read the edges of every node, so a `DELETE` with such a condition could remove the wrong nodes.
- **A `WHERE` after the `OPTIONAL MATCH` of a GQL subquery keeps the rows before it**: `COUNT { MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE b.k = 2 }` counts a node without such a `b` once, as in Cypher and in the statement, so counts can go up and an `EXISTS` can become true. It dropped the row, and a `DELETE` after `NOT EXISTS { ... }` removed too many nodes.
- **`DROP CONSTRAINT` removes the whole rule after several types changed in one transaction**: each type after the first held the rule of its `UNIQUE`, `NODE KEY` or `NOT NULL` constraint three times, so writes were still refused once it was dropped. Dropping it in a file that holds such copies removes them all; where an earlier version dropped it already, create it again and drop it.
- **Cypher's `ALTER CURRENT GRAPH TYPE` keeps the types written in it**: `SET { (:Stop {name STRING})-[:LEG]->(:Halt) }` lost both node types, and `ADD { (:Stop {name STRING}) }` stored nothing; writes that break these rules are refused now, and so is a `SET` or `ADD` that gives other properties to a type that exists, also one that only a constraint made, while `-[:LEG]-` allows both directions. Run the statement again on an existing database.
- **A type declared again keeps its constraints**: after `CREATE OR REPLACE NODE TYPE`, `CREATE GRAPH TYPE`, Cypher's `ALTER CURRENT GRAPH TYPE SET` or `CREATE OR REPLACE PROPERTY GRAPH`, a `UNIQUE`, `NODE KEY` or `NOT NULL` constraint on the type was still listed but no longer checked. Where that happened, drop the constraint and create it again; if data that breaks it got in, creating it fails and names that data, which has to be corrected first.
- **A node type with a constraint on it is not dropped**: `DROP NODE TYPE`, and SQL/PGQ's `DROP PROPERTY GRAPH` or a `CREATE OR REPLACE PROPERTY GRAPH` without its table, fail with `42000` and say to drop the constraint first. Before, the constraint stayed listed and was no longer checked.
- **A constraint made in a schema is checked there**: after `SESSION SET SCHEMA`, a `UNIQUE`, `NODE KEY` or `NOT NULL` constraint was checked only outside the schemas, so duplicates were stored; an existing one still is, so make it again in its schema. A `/` in a constraint's name is now refused, and within a schema also in its label: write `Stop`, not `s/Stop`.
- **A constraint on a label that a graph type declares holds in every graph again**: since 0.6.2, a `UNIQUE`, `NODE KEY` or `NOT NULL` constraint on it was checked only in the graphs of that graph type, so writes elsewhere that break it are refused now. In an existing database, duplicates may have got in, and each insert in those other graphs reads the whole label (24 ms at 100,000 nodes) until `CREATE INDEX` is run there on the constraint's first property: the upgrade guide has the steps.
- **A schema change in a transaction holds beside other commits**: a transaction undid what another commit had changed in the same type since its first schema statement, and one that dropped a type or schema another commit had begun to use left a graph without the rules of its type, or a type in a schema that was gone. Such a commit now fails with `GRAFEO-T001` (run the transaction again), and `DROP SCHEMA` in a transaction counts the graphs that transaction made or dropped.
- **A SPARQL `FILTER` reads the joined row after a sub-`SELECT`, a `UNION` or `VALUES`**: it could read a variable the sub-`SELECT` does not return, or take one for unbound that another part of the group binds, so rows were missing or too many. `DELETE { ?s :k 1 } WHERE { { SELECT ?s WHERE { ?s :p ?x } } FILTER(?x > 1) }` matches nothing, and removed triples.
- **A SPARQL IRI whose scheme is also a prefix is that IRI**: beside `PREFIX http: <http://x.org/>`, `<http://ex.org/a>` was read as `http://x.org///ex.org/a`, and a number got such a datatype, so a query found nothing and an update stored or deleted another triple. Data written that way keeps those terms: `FILTER(STRSTARTS(STR(?s), "http://x.org///"))` finds them, with `?p`, `?o` or `DATATYPE(?o)` in place of `?s` too.
- **A SPARQL prefixed name ends before the dot of its statement**: `INSERT DATA { ex:s ex:p ex:o.}` stored `ex:o.` with the dot, and a query or `DELETE` written that way matched nothing. Names stored with the dot stay, and only `<http://ex.org/o.>` still names one: `FILTER(STRENDS(STR(?o), "."))` finds them, with `?s`, `?p` or `DATATYPE(?o)` in place of `?o` too.
- **A SPARQL prefixed name may hold a colon**: `VALUES ?x { ex:a:b }` was read as the two names `ex:a` and `:b`, so a `DELETE` with it removed the triples of those. Names written without a space between them are one name now, so `:s:p :o` is a syntax error; write `:s :p :o`.
- **A non-breaking space ends a SPARQL prefixed name**: the character (`U+00A0`, often copied from a web page) became a part of the name before it, so a `DELETE` with `FILTER NOT EXISTS { ?s ex:p ex:o }` and one after `ex:o` removed every triple. `FILTER(CONTAINS(STR(?o), "\u00A0"))` finds names stored with one.
- **An escape in a Turtle name is read**: `ex:Foo_\(bar\)` was loaded as `Foo_\(bar\)`, with the backslashes, and is `Foo_(bar)`; `ex:a% .` took the space into the name. A name loaded before keeps its backslash, so a file loaded again adds the right name beside it: `FILTER(CONTAINS(STR(?s), "\\"))` finds the old ones, also for a `DELETE`.
- **A non-breaking space or an unknown escape in a Turtle name is a syntax error**: `U+00A0` and any other white space outside ASCII was loaded as a part of the name or the blank node label before it, and `ex:Krak\u00F3w` with its backslash (`\u` stands in IRIs and strings only). `FILTER(REGEX(STR(?s), "[\\s\u00A0\u3000]"))` finds names loaded with white space.
- **A SPARQL string with a `\u` escape that spells no character is a syntax error**: `"x\uD83Dy"` and `"\u12"` were stored without the escape. A character past `U+FFFF` is written as one escape, `\U0001F600`; two `\u` escapes for it are refused too.
- **A string in a SHACL `sh:sparql` constraint keeps `$this` as text**: only the variable `$this` is the checked node, where `"Node $this is too old"` got the node's IRI, and a node that is a string could break the query. Write `CONCAT("Node ", STR($this), " is too old")` for a message that names the node.
- **A datetime past the last one is refused** (`294247-01-10T04:00:54.775807Z`): Python's `grafeo.ZonedDateTime("300000-01-01T00:00:00Z")` and a CSV file with typed columns stored one as another instant, here the year -284555. In SPARQL such an `xsd:dateTime` keeps its text and has no value, so a `DELETE` with a `FILTER` for earlier dates no longer removes it.
- **A date, datetime or duration out of range is an error in a sum or difference**: past the last datetime (year 294247) `+` and `-` gave another instant (`22008` now), a date stayed at its last day, and a duration that does not fit was one below zero (`22003`); a time of day plus a very long duration is the right time now, and a datetime minus the longest negative one the right datetime. Two datetimes more than about 292 years apart are among those: `duration.between` gives such a duration, and so do two dates.
- **A GQL sort in a `WITH` right before the `RETURN` spills to disk**: `WITH n.name AS name ORDER BY name RETURN upper(name)` over many rows failed at the query memory limit (`GRAFEO-S001`) with a spill path set, where the same sort in a `RETURN` spilled. With a grouping or `DISTINCT` in the same `WITH`, or a `WHERE`, `MATCH` or `NEXT` after it, it still fails there.
- **A merged path reads the nodes it makes**: `MERGE (a:P {k: 1})-[:R]->(b:Q {k: a.k})` stored null for `b.k` and made the path again on every run. It now stores the value, and the next run finds the path.
- **A relationship type new to the database is found in any letter case by the statement that creates it**: after `CREATE (a)-[:Likes]->(b)`, `MERGE (a)-[:LIKES]->(b)` in the same statement made a second relationship, and a `MATCH` with `DELETE` or `SET` found none.
- **A random value in a merged path is worked out once a row**: `MERGE (a)-[:R]->(:V {k: toInteger(rand() * 2)})` looked for one value and created another, so repeating it made more than two nodes. A `rand()` in a subquery, or in the body of a list that reads a new node of the path, or the row beside an `ON CREATE SET` or `ON MATCH SET`, is still worked out twice: work it out before the `MERGE`, as in `WITH a, toInteger(rand() * 2) AS r`.
- **One relationship is not matched twice when its type is written in two letter cases**: `MATCH (x)-[:KNOWS]->(y)<-[:knows]-(z)` matched one relationship for both hops, so a `DELETE` after it deleted too much, and a `MERGE` of such a path did not create it. In GQL, `MATCH DIFFERENT EDGES` over two patterns did the same.
- **An `ORDER BY` with a `LIMIT` fails less often at a query memory limit**: with a spill path set, one whose rows outgrew the limit went on sorting on disk but kept the memory of its rows, so at some sizes it still failed with `GRAFEO-S001`. A few sizes still do.
- **A name used again after a `CALL` without `YIELD` is the same node, edge or path**: in a statement that starts with such a call, `CALL mine() MATCH (a)-[e:KNOWS]->(b) MATCH (c)-[e:KNOWS]->(d)` matched every pair of edges, so a write after it wrote or deleted too much. Cypher refuses a path name used again there, as it does without the call.
- **A procedure's column does not replace a variable of its name**: after `MATCH (n) CALL mine()`, where `mine` returns an `n`, `SET n.c = n.k`, `WHERE n.k = 3 DETACH DELETE n` and `RETURN n` used the procedure's value; `n` is now the matched node, and a `MATCH` of `n` after the call finds its nodes. `YIELD n AS m` gives the procedure's value under another name.
- **A pattern in a `CALL (*)` body reads a procedure's node**: in Cypher, after `MATCH (x) CALL mine()`, where `mine` returns a node `n`, `CALL (*) { WITH x WHERE (x)-[:KNOWS]->(n) ... }` took any node for `n`, so a `DELETE` after it deleted too much.
- **A name `*` in backquotes is only that name**: a variable, column, property or map key called `*` stood for all of them: in Cypher, ``MATCH (x:P), (`*`:P {k: 2}) WHERE size([(x)-[:F]->(`*`) | 1]) > 0 DETACH DELETE x`` deleted every node with an edge, ``SET x.`*` = {k: 99}`` wrote `k`, and ``RETURN `*` AS s`` gave a column named `*`. `set_node_property(id, "*", map)` and `set_edge_property` still set every entry of the map.
- **A name `*` that nothing gives is an error**: it was null, so ``MATCH (x:P) WHERE EXISTS { MATCH (y:P) WHERE `*` IS NULL } DETACH DELETE x`` deleted every `P`, and after a `CALL` without `YIELD`, ``SET x.k = `*` `` removed `k`. A procedure's own column `*` can no longer be read by its name after such a `CALL`, as no other column can; ``CALL mine() YIELD `*` AS name`` gives it.
- **A subquery's pattern that names a column of a `CALL` without `YIELD` is an error**: where `mine` returns `n`, `CALL mine() MATCH (a) WITH a WHERE EXISTS { MATCH (a)-->(n) } DETACH DELETE a` took any node as `n` in 0.6.4 and deleted too many; `YIELD n` makes the pattern read the column, and `YIELD n AS other` keeps `n` a new variable. The same holds in `COUNT`, `VALUE` and pattern comprehensions, and beside such a `CALL` for any variable that the `WITH` drops and a repeated part in its `WHERE` names (use `YIELD` or another name); the column's name stays a new variable as a node of a repeated part of one edge, as in `((x)-->(n)){1,2}`, and in the `WHERE` of an `OPTIONAL MATCH` that reads only what that pattern matches.
- **An unknown name in a subquery after a `CALL` without `YIELD` is an error**: `WHERE NOT EXISTS { ... WHERE y.k > typo }` read it as null, so a `DETACH DELETE` after it deleted every matched node. The same holds for a name that an earlier `WITH` left out; carry the name through that `WITH`, as in `WITH x, low`.
- **A `CREATE` cannot read a procedure's column by the name it creates**: `CALL mine() CREATE (n:Q {v: n})` is an error now. `CALL mine() YIELD n AS m CREATE (n:Q {v: m})` does what it did.
- **`memory_usage()` gives the items of a text or vector index before its first search**: after an open, `item_count` was 0 until a search used the index. The first call counts them, which reads the property of a text index from the file; until the first search the number may be older than the last writes.
- **Parquet files with extreme date keys load**: `LOAD DATA ... FORMAT PARQUET` stopped with a panic on a map whose key is a date or timestamp far outside the usual years.
- **An `ORDER BY` after a `WITH` keeps the imports of a `CALL` body**: in GQL and Cypher, `CALL (a) { MATCH (a)-[:R]->(m) WITH m.name AS name ORDER BY m.k LIMIT 1 MATCH (a)-[:S]->(x) DETACH DELETE x ... }` took any node for the last `a`, so it deleted too much; a `RETURN` of `a` there was "Undefined variable". It happened where the sort reads a variable that the `WITH` leaves out.
- **An `ORDER BY` right after `NEXT` sorts the columns before it**: `WITH p.name AS n, p.age AS a RETURN a AS x NEXT ORDER BY x` failed with "Undefined variable", or lost the columns that the `WITH` did not have.
- **A `FILTER` after an `EXISTS` reads only the rows the `EXISTS` keeps**: `FILTER EXISTS { MATCH (a)-[:R]->()-[:R]->() } FILTER 100 / a.k > 1` failed with a division by zero from a row the first filter drops.
- **A write after a `text_score` reaches every row**: `MATCH (n:Doc) WHERE text_score(n.body, 'lisbon') < 0.5 SET n.body = 'porto'` scored the rows after the first 2,048 against the texts it had just written, so some were left out without an error. The same held for an `INSERT` of texts. Such a write now reads its rows first.
- **A `WHERE` inside the pattern of an `INSERT` or a `MERGE` of one node is an error**: it was ignored, so `MERGE (n:P WHERE n.age > 30)` found a node of any age. Put the condition in a `WHERE` before the write.
- **A datetime from the epoch whose local time is out of range is an error**: `datetime({epochMillis: 9223372036854775, timezone: '+02:00'})` was in the year -290308; it is `22008` now, as from other fields.

### Contributors

- Thanks to [temporaryfix](https://github.com/temporaryfix) for the graph model a saved or copied in-memory database keeps ([#854](https://github.com/GrafeoDB/grafeo/pull/854)).

## [0.6.4] - 2026-12-20

Correctness, memory and performance release: a node, an edge and an id are kept apart in every value, queries stay within the memory limits, deleted data leaves memory and the file, and vector indexes reopen from the file instead of being built again. A file 0.6.4 has written opens in 0.6.4 or later only (its first checkpoint keeps the old file as `<name>.grafeo.pre-0.6.4` for 0.6.3), the C# package needs .NET 10, and the Rust crate's default features now write a WAL beside the file. Some queries that ran on 0.6.3 now fail or answer differently, listed at the start of Changed; the most common are `||` with a value that is not a string (`CAST(x AS STRING)` keeps the text) and a value where a pattern needs a node (write `MATCH (x) WHERE id(x) = 1`).

### Added

- **WebAssembly has a smaller SPARQL-only build**: the new `rdf-lite` feature of `grafeo-wasm` has RDF and SPARQL without GQL or GraphQL, and a build without `gql` no longer compiles GQL in.
- **`CREATE OR REPLACE GRAPH` replaces a graph in one statement** (ISO/IEC 39075 12.4): the old graph is dropped and the new one created in one change, where it was a syntax error. Like `DROP GRAPH`, it is refused while another open transaction has changes in the graph.
- **Results say where their nodes and edges are** (Experimental): `QueryResult::cell_types` (also in Python, Node.js, WebAssembly and C) gives the type each value was built with, so a map is a node or an edge exactly where its type says so.
- **The openCypher TCK runs in every binding's spec tests**: 3,927 scenarios of openCypher 2024.3; the ones Grafeo does not pass yet are listed with their target release in `tests/spec/lpg/cypher/tck/known_failures.toml`.
- **Python has types for the temporals its standard library cannot hold** (Experimental): `grafeo.Time`, `Duration`, `Date`, `Timestamp` and `ZonedDateTime` hold nanoseconds, durations with months and dates outside years 1 to 9999. Each compares, hashes and converts with `to_native()`.
- **A property can hold a point** (Experimental, [#534](https://github.com/GrafeoDB/grafeo/issues/534)): WGS84 and Cartesian points, with an optional third coordinate, are stored, returned, compared with `=`, sorted and grouped in every build, and `IS TYPED POINT` checks for one. They go in as parameters: `{"$point": {...}}`, or the binding's point type.
- **Points have functions** (Experimental, [#534](https://github.com/GrafeoDB/grafeo/issues/534)): `point()`, `distance()` (metres on WGS84) and `withinBBox()` in GQL and Cypher, and a component reads like a property (`p.latitude`). The functions need the `spatial` feature, in every package but `@grafeo-db/wasm-lite`; there is no point index yet.
- **A database says whether it is closed**: `GrafeoDB::is_closed()` is true once `close()` has completed, and false after a `close()` that failed.
- **The plan cache's counts are read from the database** (Rust): `GrafeoDB::plan_cache_stats()` returns the cached plans, hits and misses of each stage and the invalidations as a `CacheStats` value, and fails after `close()`. It replaces `query_cache().stats()`.
- **A Cypher CALL on its own takes `YIELD *`**: it yields every output of the procedure.
- **Deleting data is documented**: the "Deleting Data" section of the security guide says what a delete removes from the file and from memory, when, and what stays while a database is open.
- **History can be bounded in bytes**: `Config::with_history_retention_limit`, in every binding, caps the replaced data kept in memory and in the file, on top of the time window. There is no limit by default, and the setting is passed at every open.
- **The search procedures take filters** ([#742](https://github.com/GrafeoDB/grafeo/issues/742)): `grafeo.search.text`, `grafeo.search.vector` and `grafeo.search.mmr` take an optional `filters` map, with the search API's rules, and return `k` matching nodes; inside a transaction they see its own writes.
- **A statement's path searches have a work limit** ([#492](https://github.com/GrafeoDB/grafeo/issues/492)): `Config::with_path_expansion_limit` (100 million by default, in every binding) bounds the edges and path elements one statement's path searches handle. Past it the statement fails with the new `GRAFEO-Q009` (GQLSTATUS `22000`).
- **Statements and the names in them have a size limit** ([#492](https://github.com/GrafeoDB/grafeo/issues/492)): `Config::with_max_query_length` (16 MiB) and `Config::with_max_identifier_length` (16 KiB), in every binding, refuse a longer statement or name with `GRAFEO-Q002` before it runs. Values passed as parameters do not count.
- **The change data capture setting is stored with the database** ([#679](https://github.com/GrafeoDB/grafeo/issues/679)): `GrafeoDB::set_cdc(enabled)`, in every binding but WebAssembly, stores it so a reopen keeps it, and fails when it cannot store it. It is refused on a read-only open or without a file or WAL, and while it is on, a writable open without a WAL is refused (`GRAFEO-V001`).
- **A durable change feed resumes where it stopped** (Experimental, [#679](https://github.com/GrafeoDB/grafeo/issues/679)): with change data capture on, `GrafeoDB::read_cdc_feed(limit)` returns each commit's events since the last acknowledged one, also after a crash, and `acknowledge_cdc_feed(position)` moves past them. Rust only in 0.6.4.
- **`GRAFEO-S007` and `GRAFEO-S008` are new storage errors**: S007 reports a change data capture cursor that could not be removed (the next open removes it), and S008 a checkpoint whose outcome is unknown, after which checkpoints and settings are refused until a reopen; neither is retryable.
- **Selective path patterns over several edge patterns run** ([#788](https://github.com/GrafeoDB/grafeo/issues/788)): `ANY`, `ANY SHORTEST`, `SHORTEST k`, `ALL SHORTEST` and the other selectors apply to a whole path of fixed and quantified edge patterns in GQL and SQL/PGQ (ISO/IEC 39075 16.6). Parenthesized or alternated path patterns, `->?` and a few rarer forms are still refused (`GRAFEO-Q004`).
- **The plan cache limit can be set in every binding** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): each binding now takes `Config::with_plan_cache_limit`, and `memory_usage()` reports it as `caches.plan_cache_limit_bytes`; 0 turns the plan cache off.
- **The in-memory change log is bounded in bytes** ([#679](https://github.com/GrafeoDB/grafeo/issues/679)): `Config::with_cdc_memory_limit`, in every binding but WebAssembly (by default a sixteenth of the memory limit), drops the oldest whole commits past the bound, never the newest. The memory report's `cdc` section is always present and shows it as `limit_bytes`.
- **`memory_usage()` says what the database file holds too** ([#713](https://github.com/GrafeoDB/grafeo/issues/713)): `store.clean_bytes` counts the data in memory that the file also holds, and `store.pinned_bytes` what only memory holds. With a file, a call takes longer on a larger database: about 3 µs at 2 million nodes.
- **Stores take a prepared edge type filter**: `GraphStore::edge_type_filter` lets the built-in store resolve edge type names once per operator; it has a default, so a store of one's own keeps working.
- **Vector indexes reopen from the database file** ([#711](https://github.com/GrafeoDB/grafeo/issues/711)): a checkpoint saves each vector index and an open restores it: opening 100,000 vectors of 128 dimensions and searching takes 111 ms instead of 87.5 s. An index the file lacks in this form is built at the open and saved by the next read-write checkpoint (a read-only database needs one `wal_checkpoint()` from a read-write open).
- **The demo dataset ships with its vocabulary and as import payloads**: `grafeo-datasets` and `@grafeo-db/datasets` add the Turtle with an RDFS or OWL vocabulary, and the payloads `importLpg` and `importRdf` of `@grafeo-db/wasm` take. Every domain and range in the vocabulary is the one the data uses.
- **Deleted rows may wait for their reclamation, up to a limit**: `Config::with_reclaim_limit` sets how many bytes deleted rows may hold before a commit reclaims them (a sixteenth of the memory limit, 4 to 64 MiB; 0 reclaims at every commit, as 0.6.3 did). `memory_usage()` reports the limit and what waits.
- **RDF triples are inserted and deleted by value in a session** (Experimental, Rust, [#834](https://github.com/GrafeoDB/grafeo/issues/834)): `Session::insert_triples` and `Session::delete_triples` take `grafeo::rdf::Triple` values for the default or a named graph and return how many changed. Blank-node labels are kept, so a stored blank node can be deleted by its label.
- **A query in a Python transaction takes a timeout**: `Transaction.execute(query, params, timeout=5)` limits one query in seconds, as `GrafeoDB.execute` does.
- **Hybrid search takes `ef` in Python, Node.js and WebAssembly**: it sets the beam width of the vector half, as in vector search.
- **Procedures of one's own can be registered** (Experimental, Rust, [#802](https://github.com/GrafeoDB/grafeo/issues/802)): `Config::with_procedure` registers a `Procedure` from `grafeo::procedures`, which every query language calls by its whole name (`CALL myapp.score(...)`). The names `grafeo`, `db` and `search` are reserved, and a broken registration fails the open with `ConfigError::RegisteredProcedure`.
- **Cypher has the dotted temporal functions** ([#804](https://github.com/GrafeoDB/grafeo/issues/804)): `date.truncate` and the other truncations, `duration.between`, `duration.inMonths` and its siblings, `datetime.fromepoch` and the `statement()`, `transaction()` and `realtime()` clocks. A field outside its range in a truncation's map raises `22008`.

### Changed

Most entries change what 0.6.3 did: queries that now fail or answer differently, limits that now apply, and code and files that need a change.

- **`||` joins only strings, and a list with a list**: in GQL and SQL/PGQ, a string joined with any other kind of value raises `22G12`, where 0.6.3 wrote the value as text. `CAST(n.age AS STRING) || ' years'` keeps the text.
- **A value where a pattern needs a node or an edge is refused**: in GQL and Cypher, `UNWIND [1] AS x MATCH (x)-->(y)`, or a value from `WITH`, `LET` or a parameter, fails with `GRAFEO-Q002` (or `22G12` when found as it runs), where 0.6.3 read the integer as an id. To find a node by its id, write `MATCH (x) WHERE id(x) = 1`.
- **A node, an edge or a path is refused as a property value**: in GQL and Cypher, `SET a.friend = b`, also in a list, a map or a create, raises `22G12` and writes nothing, where 0.6.3 stored the id. Write `id(b)`, or `[x IN collect(b) | id(x)]` for a list; `[x IN nodes(p) | properties(x)]` stores a path's nodes as maps.
- **Computing with a node or an edge no longer uses its id**: in GQL and Cypher, arithmetic, indexing and `toString()` on a node or edge raise `22G12`, `sum` and `avg` raise `22G03`, and numeric functions give null, as for a string. Write `id(b)` for the number.
- **A questioned edge also gives the match without the edge**: in GQL and SQL/PGQ, `(a)-[e]->?(b)` also gives the match without the edge (`a` as `b`, `e` null) wherever `a` matches `b`'s pattern, as `->{0,1}` does (ISO/IEC 39075 22.3), and a write before the pattern runs once. 0.6.3 gave a null `b` only where no edge matched, as `OPTIONAL MATCH` does; `->?{1,2}` is a syntax error.
- **`<` orders a node or an edge against any other value**: in GQL, `<`, `<=`, `>` and `>=` between a node or edge and a value of another type follow the order ORDER BY uses, where 0.6.3 raised `22G04`. Cypher still gives null and SQL/PGQ `22G04`.
- **SHACL `conforms` is false for a result of any severity**: as SHACL 1.0 defines it, an `sh:Warning` or `sh:Info` result now makes `conforms` false, also inside `sh:node`, `sh:not` and the other logical shapes. To accept them, check `results` for a `Violation`.
- **A temporal field outside its range raises `22008`**: temporals built from a map refuse a field such as `month 13`, where they gave null or carried it into the next field. `millisecond` and `microsecond` are now read beside `nanosecond`.
- **`USING BTREE` is refused**: `CREATE INDEX ... USING BTREE` fails as not supported and creates nothing, where 0.6.3 built an equality-only index. Create the index without `USING`; a file holding such an index still opens.
- **A path variable keeps its kind** ([#795](https://github.com/GrafeoDB/grafeo/issues/795)): a name bound to a path is refused as a node or an edge, and the other way round (`MATCH p = (p)-->()`), where it matched nothing. A path's property (`p.name`) is refused too.
- **A node, an edge or a path is no condition** ([#795](https://github.com/GrafeoDB/grafeo/issues/795)): `WHERE n` is refused in Cypher and GQL, also under `NOT`, `AND`, `OR` or `XOR`.
- **MERGE and CREATE do not make a bound node again** ([#795](https://github.com/GrafeoDB/grafeo/issues/795)): `MATCH (a) MERGE (a)`, a bound node given labels or properties in a Cypher CREATE, and a variable-length relationship in CREATE are refused, as in openCypher. `MATCH (a) CREATE (a)` still runs, and is refused from 0.7.0.
- **`size()` of a Cypher pattern is refused** ([#795](https://github.com/GrafeoDB/grafeo/issues/795)): `size((n)-->())` is refused, as openCypher does. A pattern condition that names a new variable, and a pattern used as a value, still run and are refused from 0.7.0.
- **A statement repeated in one session skips the shared plan cache** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): a session reuses its own plans, in at most a sixteenth of the plan cache limit, reported as `memory_usage().caches.session_plan_cache_bytes`; a limit of 0 turns it off.
- **Path searches count all the memory they hold**: the path search budget (`Config::with_path_search_budget`, a quarter of the memory limit, at most 256 MiB) and the query memory limit count every path and node a search keeps; past either it fails with `GRAFEO-S001`. Path-following searches hold 9% more paths than 0.6.3 at two hops, 18% fewer at three and 45% fewer at five, and a shortest-path search may refuse where 0.6.3 answered.
- **Distinct reachability has a limit**: a variable-length pattern returned or counted distinct reaches at most about 4.2 million targets from one source row at a 256 MiB path search budget; past it the query fails with `GRAFEO-S001`.
- **GQL and SQL/PGQ refuse a path pattern that can match without end**: an unbounded quantifier needs a path mode (`TRAIL`, `ACYCLIC`, `SIMPLE`) or a selector, as ISO GQL requires, and fails with `42001` without one. Add `TRAIL` or an upper bound, as the 0.6 upgrade guide shows; Cypher is unchanged.
- **An idle interval writes no checkpoint, with or without a WAL**: with `Config::with_checkpoint_interval` set, a database with a WAL checkpoints only when something changed since the last checkpoint, as one without a WAL already did.
- **The Rust crate's default features include `storage`**: `grafeo` with its default features now logs each commit beside the file (`<path>.wal/`), so commits survive a crash, and enforces the query memory limit, as the other packages do. Each commit pays the log's write (batched as `Config::with_wal_durability` sets); `default-features = false` without `storage` keeps the old behaviour.
- **The query memory limit holds in every build**: without disk spilling (the `edge` profile, WebAssembly, or no `spill` feature), a query past the query memory limit or the memory limit fails with `GRAFEO-S001`, where it ran unbounded.
- **A SPARQL `ORDER BY` spills to disk past the query memory limit**: with a spill path set, it spills and answers, where it failed with `GRAFEO-S001`.
- **A label scan holds one page of node ids at a time**: about 2,000 ids (16.5 KiB) count against the query memory limit, where 0.6.3 listed every id of the label, so `MATCH (n:Person) RETURN n LIMIT 10` answers under a tight limit.
- **A query's result counts against the memory limit while it is produced** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): a result larger than the query memory limit (the memory limit when none is set) now fails with `GRAFEO-S001`, where 0.6.3 answered it whole. Raise the limit, or stream it with `execute_streaming` (GQL, Experimental); results already returned count nothing.
- **The demo dataset links Son of Anton to Anton and dates Hooli's CEOs**: a `TRAINED_ON` edge, and dated `CEO` periods for Gavin Belson and Jack Barker.
- **The demo dataset records that Raviga owns Fiona**: an `OWNS` edge from Raviga Capital to Fiona, 153 edges in all.
- **The demo dataset's RDF namespaces move to docs.grafeo.dev**: `sv:` is `https://docs.grafeo.dev/datasets/silicon-valley/vocab#` and `svr:` `https://docs.grafeo.dev/datasets/silicon-valley/id#` (a resource was `.../id/<key>`), so every IRI opens a page that describes it. Data that stored the 0.6.3 IRIs needs them rewritten.
- **A database that holds a point needs 0.6.4 or later**: 0.6.0 to 0.6.3 refuse its file, log and backups, also after the point is deleted, and a snapshot is refused while it holds a point. Without a point, all of them are written as before.
- **A Python aware `datetime` parameter is a zoned datetime**: it keeps its offset and comes back aware, where it was stored as a local datetime of its UTC instant and came back naive. `IS TYPED TIMESTAMP` and a property typed `LOCAL DATETIME` see the other type.
- **A Python duration comes back as a `timedelta`, or as `grafeo.Duration`**: `grafeo.Duration` when a `timedelta` cannot hold it exactly; it was a dict. Dataframes keep the dict.
- **An offset that is not whole minutes is refused with `22009`**: a Python `datetime` or a Go `time.Time` with such an offset (Europe/Amsterdam before 1937) fails the statement or the write.
- **`close()` releases everything and every later call fails** ([#712](https://github.com/GrafeoDB/grafeo/issues/712)): after `close()`, every call on the database and on what it handed out fails with `GRAFEO-T007` in every binding, reads included; calls that cannot fail answer an empty value until 0.7.0. Snapshots and node or edge iterators taken before `close()` read on until they drop.
- **A failed `close()` keeps the data**: reads answer, writes fail with `GRAFEO-T007`, and a later `close()` or the drop persists.
- **Dropping a persistent database without `close()` refuses writes through what it handed out**: it persists as before; a session, stream or view still held reads on until it drops.
- **A handle held past a drop keeps the database file locked**: a snapshot, iterator or `store()` clone held past a drop or `close()`, and a session held past a drop without `close()`, keep the file locked until they drop, so a second open fails as locked. Drop such handles before a reopen.
- **The vector indexes that `store()` hands out are read-only**: they search as before but have no public write methods, so no write skips the WAL and transactions. Write through a session and create indexes with `CREATE VECTOR INDEX`; grafeo-core code uses `VectorIndexBuilder`.
- **The C# package needs .NET 10**: it targets `net10.0`, the current long-term release, where it was `net8.0`, out of support since 2026-11-10. Projects on .NET 8 or 9 stay on 0.6.3.
- **C# throws `ObjectDisposedException` after `Dispose()`**: with the `GRAFEO-T007` text; what the database handed out throws `GrafeoException` with `GRAFEO-T007`, as do C#'s `AsOfView.Epoch` and Dart's `AsOfView.epoch`.
- **C functions without an error return report a closed database**: `grafeo_current_epoch` and nine more (listed in `grafeo.h`) return their neutral value after `close()`, with `GRAFEO-T007` as the last error.
- **A GQL `^` chain needs parentheses**: `RETURN 2 ^ 3 ^ 2` is a syntax error that names `POWER(x, y)`, where it was read from the right. A single `^` is unchanged, and Cypher reads a chain from the left.
- **A SPARQL query that groups projects only its group keys and aggregates**: a projected variable that is neither, or `SELECT *`, fails with `GRAFEO-Q002` naming it, where 0.6.3 left the column out. Add it to `GROUP BY`, or project `SAMPLE(?x)`.
- **`SET x += <value>` and `SET x = <value>` refuse a value that is neither a map nor null**: `SET n += 5` and the like raise `22G12` in GQL and Cypher, where they succeeded and set nothing.
- **An open transaction's snapshot is bounded**: once data a transaction can still read, but later commits replaced, passes `Config::with_snapshot_retention_limit` (a quarter of the memory limit by default), its next call fails with the retryable `GRAFEO-T012` and rolls it back. The setting is in every binding; snapshots and views are not failed.
- **A transaction that lost a key or MERGE claim is rolled back at its next call**: once an older transaction takes a UNIQUE key or MERGE pattern from it, its next call fails with `GRAFEO-T001` until `ROLLBACK` or `COMMIT`. Before, its reads went on and its writes held other writers off.
- **Long statements and names fail at the defaults** ([#492](https://github.com/GrafeoDB/grafeo/issues/492)): a statement over 16 MiB or a name over 16 KiB now fails with `GRAFEO-Q002`, and a statement's path searches fail with `GRAFEO-Q009` past 100 million expansions. Pass large values as parameters, or raise `Config::with_max_query_length`, `Config::with_max_identifier_length` or `Config::with_path_expansion_limit`.
- **Change events give RDF triples stable ids**: a triple's `entity_id` comes from a SHA-256 of its terms and graph, the same in every process, so it differs from earlier releases.
- **A graph name must not be empty**: creating a graph named `""` is refused in every language and API; a file that holds one stays readable and writable.
- **The triple helpers record the normalised terms**: `CdcLog::record_triple_insert` and `record_triple_delete` record the parsed terms with the commit's id; a line that is not one triple is counted in `CdcLog::dropped_lines()`.
- **Change data capture keeps more of the WAL** ([#679](https://github.com/GrafeoDB/grafeo/issues/679)): while it is on, checkpoints keep the log from its cursor up to `wal_retention_limit`, `<path>.wal` stays after `close()`, and updates and deletes also log what they replaced. With it off the WAL is unchanged.
- **Commits are refused after a checkpoint of unknown outcome or a failed restore**: they fail with `GRAFEO-S008` or `GRAFEO-T008` until a reopen; reads go on.
- **`CdcRetentionConfig::unlimited()` keeps the byte bound**: the change log drops its oldest commits past `Config::with_cdc_memory_limit`, where it grew without bound.
- **Change data capture folds creates and deletes within a transaction** ([#679](https://github.com/GrafeoDB/grafeo/issues/679)): an entity created and deleted in one transaction produces no events, and one changed then deleted reports its delete alone, where 0.6.3 reported each write. One that exists before and after still reports each update.
- **A database file that 0.6.4 has written opens in 0.6.4 or later only**: 0.6.0 to 0.6.3 refuse it with `GRAFEO-X002`. The first checkpoint on a 0.6.3 file keeps it as `<name>.grafeo.pre-0.6.4` (with its WAL), which 0.6.3 opens, without the changes made since.
- **`compact()` collects before it writes its checkpoint**: deleted nodes that no open transaction can see are gone from the vector indexes it saves.
- **HNSW node levels no longer depend on insert order**: a level comes from the index's seed and the node, and survives a reopen. Approximate searches may return other near neighbours than 0.6.3 for the same data.
- **Deleted rows are reclaimed off the commit path**: a commit marks its deletes and the rows go later: past half the reclaim limit, at a checkpoint, `gc()`, `compact()` or `close()`, or before a write would pass the memory limit. The file never holds a row deleted before its checkpoint.
- **Text, lists and mixed columns are compressed and spilled**: `compact()` and memory-pressure spills now encode them as they encode numbers, and reads use the encoded form. A reopened database keeps its columns encoded until they are written.
- **A document's blank nodes are new nodes on every load, in N-Triples too**: as Turtle loads already did, so `_:alix` in two loads names two nodes. Find a loaded blank node by a query, not by its label in the document.
- **SPARQL's `STRLANG()` with a malformed language tag is unbound**: it gave a literal whose tag no loader reads back.
- **Cypher writes temporals as openCypher does**: `toString()` leaves out zero seconds (`12:00`), writes fractions in groups of three digits and signs each part of a duration (`PT-1M-0.5S`). GQL and SQL/PGQ are unchanged.
- **A database file larger than the memory limit is read up to the limit** ([#713](https://github.com/GrafeoDB/grafeo/issues/713)): what queries read stays in memory until close, so once memory reaches the limit, statements that need memory fail with `GRAFEO-S001` (0.6.3 kept answering reads). The open warns `MEMORY_LIMIT_PASSED` as in 0.6.3; raise `Config::with_memory_limit` or reopen the database.

### Performance

The graph-bench timings are at medium scale, on one thread.

- **SPARQL cycles through a bound node run faster** ([#792](https://github.com/GrafeoDB/grafeo/issues/792)): graph-bench's triangle through a person takes 99 ms instead of 3.8 s and its 4-cycle 380 ms instead of 10.6 s. PROFILE and EXPLAIN show the cheaper plan.
- **`ORDER BY ... LIMIT` keeps only its top rows for any input**: SQL/PGQ's outer `ORDER BY ... LIMIT` and a sort on a property the `RETURN` leaves out no longer sort every row; graph-bench's SQL/PGQ order plus limit takes 16 ms instead of 43.
- **A SQL/PGQ hop to a node its key pins reads that node by the key**: as GQL and Cypher do, when the property holds one kind of value; graph-bench's SQL/PGQ common friends takes 1.0 ms instead of 20.
- **Weakly connected components read each edge once**: `connected_components` and its procedure no longer read each edge from both ends; graph-bench's Graphalytics WCC takes 11 ms instead of 21.
- **A call with an empty parameter map reuses its cached plan without parsing**: `execute_with_params` and its siblings, and a binding's call with `{}`, no longer parse the statement again.
- **A range filter on a label reads only that label's nodes**: `MATCH (n:L) WHERE n.p > $v` no longer visits every node in the database; graph-bench's filtered comment scan takes 23 ms instead of 38, and its order plus limit 14 ms instead of 18.
- **An aggregate over a label's range reads each value once**: `MATCH (n:L) WHERE n.p > $v RETURN count(*), avg(n.p)` takes one pass; graph-bench's filter plus average takes 7.3 ms instead of 18.5.
- **An `ORDER BY ... LIMIT` reads the returned properties for the rows it keeps**: in GQL and Cypher, a property no sort key reads is read after the top-k instead of for every row; graph-bench's order plus limit takes 12.6 ms instead of 14.4.
- **Pattern steps skip checks that are already guaranteed**: a label a scan already checked and a cycle's closing node are not checked again; graph-bench's `pattern_join` takes 3.4 ms instead of 4.8 and `pattern_square` 40 ms instead of 227.
- **Short adjacency lists intersect faster**: graph-bench's join and triangle lists intersect in 17 to 25% less time (per intersection, i7-8700K), and the SNB median square runs 21% fewer instructions. `rows_scanned` counts the merge's probes, so it can be higher than before.
- **SPARQL `REGEX` and `REPLACE` compile their pattern once per query**: as `=~` and `LIKE` already do; a `REGEX` filter over 6,000 literals takes 7 ms instead of 1.7 s.
- **Pattern steps resolve their edge types once**: per operator instead of per row, so graph-bench's `pattern_join` runs 12.7% fewer instructions (Callgrind).
- **A bulk load builds its edges into sorted adjacency at load**: graph-bench's `pattern_triangle_hub` runs in 80.6 ms instead of 136.2 and a Graphalytics load in 184 ms instead of 212. Memory after the load is lower (SNB 37.0 MiB instead of 40.5), and the peak during it rises by 2 to 4 MiB.
- **A check over two hops of a cycle runs as soon as both are matched**: a `WHERE` such as `b.id < d.id` runs once its hops are matched instead of after the whole pattern; graph-bench's median-degree square runs 75% fewer instructions (Callgrind).
- **A prepared statement with a pinned start skips physical planning**: a cached statement such as `MATCH (p:Person {id: $id})-[:KNOWS]->(f) RETURN f.name` reuses its plan on every call. Graph-bench's IS1- to IS3-shaped statements run 12 to 15% fewer instructions per call, and its triangle count 24% (Callgrind).
- **A quantized vector index keeps no copy of its vectors**: it reads the full vectors from the nodes' properties. At 20,000 nodes of 64 values the index takes 10.3 MB instead of 15.4 (scalar), and a search runs 54 to 69% fewer instructions (Callgrind).
- **A `DISTINCT` on nodes holds less memory**: a distinct on one node column keeps 9 bytes per node instead of 120 against the query memory limit.
- **A `STARTS WITH` on a property without an index reads its column**: `MATCH (n:L) WHERE n.p STARTS WITH 'text'` reads only the nodes whose value may match, as an equality already did; a prefix count over 20,000 reopened nodes runs 87% fewer instructions.
- **Filters and projections read properties a chunk at a time** ([#654](https://github.com/GrafeoDB/grafeo/issues/654), [#833](https://github.com/GrafeoDB/grafeo/pull/833)): no store lock per row; `query_bench`'s lookup by property takes 5.59 µs instead of 8.53 and its two-hop pattern 12.36 µs instead of 28.31. The new batch reads of `GraphStore` have defaults, so a store of one's own keeps working.
- **A database without backward edges reads incoming edges faster**: with `Config::without_backward_edges()`, a node's incoming edges and its in-degree take 60% and 63% fewer instructions than in 0.6.3.
- **A null bound node or edge no longer scans the graph**: after an `OPTIONAL MATCH` leaves a variable null, a later `MATCH` from it reads nothing for that row; 1,000 null rows against 1,000 people read 2,500 rows instead of 502,500.

### Deprecated

- **`buffer_manager()`, `query_cache()`, `wal()` and `file_manager()` are deprecated**: `memory_usage()`, `plan_cache_stats()`, `clear_plan_cache()`, `wal_status()`, `wal_checkpoint()` and `checkpoint_status()` reach the same data. Removed in 0.7.0; a consumer registered through `buffer_manager()` is held weakly, so its caller keeps it alive.
- **`GrafeoDB::set_cdc_enabled`, C `grafeo_set_cdc_enabled` and Go `SetCDCEnabled` are deprecated**: use `set_cdc`, `grafeo_set_cdc` and `SetCDC`, which store the setting and report a failure. Removed in 0.7.0.
- **`GraphBackend::apply_bulk_row` is deprecated**: bulk writes now use `GraphBackend::apply_chunk`, whose default still calls a store's own `apply_bulk_row`. Removed in 0.7.0.
- **`GrafeoDB::hybrid_search` is deprecated in Rust**: use `hybrid_search_with` with `HybridSearchOptions`, which also takes `ef`. Removed in 0.7.0; the bindings' methods stay.

### Fixed

- **A database that keeps history opens again after its history moves past a delete**: with `Config::with_history_retention` set, a file could be refused as damaged (`GRAFEO-S002`) once a deleted edge, or a node deleted with its edges, had left the history.
- **History turned on while the database is open is whole after a reopen**: time travel to before a checkpoint taken beside an open reader could give wrong values after a reopen, or the file was refused as damaged (`GRAFEO-S002`). A file already written that way opens and reports its repair in `open_warnings()`, but keeps those wrong answers.
- **A failed open writes nothing**: an open that failed after it had read the WAL wrote the file and removed the WAL as it gave up. Both now stay as they were, and the next open reads them.
- **A file refused for a deleted edge written in part opens again**: a file 0.6.0 to 0.6.3 refuse for this (`GRAFEO-S002`) opens with all its data and reports `DELETED_EDGES_LEFT_OUT` in `open_warnings()`; the next checkpoint writes it whole.
- **Write clauses finish one after the other** ([#808](https://github.com/GrafeoDB/grafeo/issues/808)): where one write clause reads or changes what another writes, the first finishes for every row before the second starts, so `SET a.old = b.v SET b.v = 0` no longer mixes old and new values. Each such step counts toward the plan depth limit of 128.
- **A write after `WITH DISTINCT` does not read its own writes**: `MATCH (a)-[:R]->(b) WITH DISTINCT b CREATE (b)-[:R]->(:Q)` could follow the edges it had just made and create too many.
- **GQL reads a property or key named `offset`**: `n.offset` and `n.meta.offset` were a syntax error, as `limit` and `skip` were not.
- **An index created through the API holds what is written meanwhile**: a node written while `create_vector_index`, `create_text_index` or a rebuild ran could stay out of search results until written again.
- **A vector of another size no longer commits past a new vector index**: a write that held one while the index was created committed silently and was never found; it is now refused, as after the creation.
- **A list written while a vector index is created becomes a vector**: it stayed a list, out of search results; one an open transaction holds is a write conflict that names `rebuild_vector_index`.
- **A field reads from a temporal function's result**: `date('2020-05-25').year` in GQL and Cypher, and `duration.between(a, b).days` in Cypher, read their field, where they were refused.
- **`db.info()` reports the database's graph model and compiled `gql` feature**: `DatabaseInfo::mode` returns `DatabaseMode::Rdf` for RDF databases, and `features` lists `"gql"` only when it is compiled in.
- **A write to an integer no longer changes the node or edge with that id**: `UNWIND [0] AS x DETACH DELETE x` deleted node 0 in 0.6.3; such writes now fail with `22G12` and write nothing.
- **A write to a node no longer goes to an edge when its variable reuses an edge's name**: after `WITH`, `MATCH (x:City) DETACH DELETE x` could delete the edges an earlier `x` named, in GQL and Cypher. A reused name now holds only what it is bound to there.
- **The sides of a pattern union are combined by name**: `MATCH (x:Person) | (y:City) RETURN x, y` gives null for a variable a side does not bind, where 0.6.3 gave the cities as `x`. A name that is a node on one side and an edge on the other fails with `GRAFEO-Q002`.
- **`|` between path patterns removes duplicate matches**: so a query may give fewer rows than in 0.6.3; `|+|` keeps every match.
- **A write before a pattern union or a repeated path pattern runs once**: it ran once per side or per repetition count.
- **A single node is a path of length 0**: `MATCH p = (a:Person) RETURN length(p)` gives 0, where it failed with an undefined variable, and null in a pattern union.
- **An incremental backup no longer continues a chain the log does not cover**: after `restore_snapshot` or a session with the WAL off, it could succeed with a chain that restored another graph; it now fails with `GRAFEO-S005` until a new full backup. Take a new full backup if a chain was continued after either.
- **A salvaged log ends the backup chain and restarts the change feed**: after `Config::with_wal_salvage` sets part of the WAL aside, the next incremental backup fails with `GRAFEO-S005` until a full backup, and the change feed reports `GRAFEO-S006` once.
- **Rows cleared between live ones give their memory back**: where 0.6.3 freed only the rows below the first live one. Clearing and rewriting 2,400 nodes and 4,800 edges ten times keeps the edge ends at 320 KiB and the adjacency at 359 KiB, where they grew to 1.25 MiB and 692 KiB.
- **Rows deleted and written again give their label and value marks back** ([#450](https://github.com/GrafeoDB/grafeo/issues/450)): a table rewritten under new ids grew by a bit per label and property per row each round; the marks now shrink with the rows.
- **A checkpoint reports success once its header is durable**: a failed cleanup after the image was safely written reported an error, and the next checkpoint could then write over that image's header.
- **A large `LIMIT` over a large grouped or sorted result returns its rows**: above 65,535 rows it panicked in 0.6.3.
- **A WebAssembly snapshot over 128 MiB imports again**: `importSnapshot` and `importSnapshotSigned` take snapshots up to the memory limit, and `maxSnapshotBytes` sets another cap.
- **WebAssembly hybrid search uses its vector half**: `hybridSearch` ranked by text alone; its options now take `queryVector`, `fusion` and `weights`, as in Node.js and Python.
- **WebAssembly `executeAsOf` declares its parameters as optional**: TypeScript callers without parameters got `TS2554`.
- **A damaged spill file fails the statement instead of aborting the process**: a cut or overwritten spill file, or one nesting values deeper than 130 levels, fails with an error.
- **A stream ends at its first error**: `ResultStream::next_chunk` returns no more rows after a statement failed partway, where it went on with rows its operators still held. The Python, Node.js and C streams already stopped.
- **A snapshot restore refuses while other work is open**: `restore_snapshot` fails with `GRAFEO-T004` while a transaction, stream, iterator, view or query is open.
- **An open transaction no longer slows every commit** ([#673](https://github.com/GrafeoDB/grafeo/issues/673)): with 20,000 commits behind an open reader, an update took 374,834 instructions and now takes 61,243, as many as with none behind.
- **Deleted values leave memory at `compact()`** ([#712](https://github.com/GrafeoDB/grafeo/issues/712)): no deleted, overwritten or rolled-back text, list or map stays in memory in the reported scenario. The first range filter after a column's bounds changed reads that column in full.
- **A delete no longer decodes a compacted property column**: after `compact()`, a delete's collect decoded each whole column the row held, so memory grew by its decoded size; the value now stays encoded until the next `compact()`.
- **Deleting many relationships of one node no longer costs the square of their number**: 8,000 relationships walked 32 million entries; each list is now walked once.
- **A quantized vector index trains on live vectors only**: a vector deleted or replaced before training no longer trains the quantizer or stays in memory.
- **A closed database lets go of its file** ([#712](https://github.com/GrafeoDB/grafeo/issues/712)): on Windows the file can be replaced after `close()` while the closed object is still held; it failed with "access denied" until the drop.
- **A database whose commit did not complete is freed once dropped**: after a commit with an unknown outcome (`GRAFEO-T010`), the store stayed in memory for the rest of the process.
- **A grow-only counter prints its whole total**: a `GCounter` whose replicas add up past 2^64 printed a wrapped total, or panicked in a debug build.
- **`compact()` and `close()` empty the plan cache**: a deleted value a statement named as a literal no longer stays in memory there.
- **GraphQL over RDF finds types and fields in any namespace**: `{ Person { name } }` matches `schema:Person` and `schema:name`, or any namespace the data uses, where only `http://example.org/` was searched. A name two IRIs share is an error naming both.
- **GraphQL over RDF names nested columns as over a property graph**: `{ person { name knows { name } } }` gives `name` and `knows_name`, where repeated names were refused.
- **GraphQL `EXPLAIN` returns the plan**: `EXPLAIN { ... }` ran the query in GraphQL over a property graph and was a syntax error in GraphQL over RDF.
- **Cypher binds a path variable on a node alone** ([#798](https://github.com/GrafeoDB/grafeo/issues/798)): `MATCH p = (a)` and `MERGE p = (a)` bind a path of no relationships, where `p` was undefined (openCypher TCK: Match6 [1], Merge1 [13]).
- **An aggregate may read a grouping key inside a map** ([#798](https://github.com/GrafeoDB/grafeo/issues/798)): `RETURN a.name, {foo: a.name = 'A', kids: collect(c.name)}` runs (openCypher TCK: With1 [4]).
- **A chain of CREATE clauses no longer reaches the plan depth limit** ([#798](https://github.com/GrafeoDB/grafeo/issues/798)): more than about 120 consecutive Cypher CREATE clauses now run; the limit stays at 128 (openCypher TCK: Create4 [1] [2]).
- **`text_match` and `text_score` run on a store of one's own** ([#809](https://github.com/GrafeoDB/grafeo/issues/809)): with `GrafeoDB::with_read_store` or `with_store`, they use the store's text index, where they were refused.
- **Small named graphs, stores, transactions and query operators count what they hold**: each counts at most about twice its own size against the memory limit (at least 4 KiB).
- **A long transaction's conflict sets count against the memory limit** ([#450](https://github.com/GrafeoDB/grafeo/issues/450)): a write past the limit now fails with `GRAFEO-S001` while the transaction can still roll back. `memory_usage()` reports them as `mvcc.transaction_sets_bytes`.
- **A statement of only deletes is not refused for what its deletes take** ([#450](https://github.com/GrafeoDB/grafeo/issues/450)): at the memory limit, a statement of only `DELETE` or `DETACH DELETE` clauses still runs. A sort, `DISTINCT` or read after the first delete can still fail with `GRAFEO-S001`.
- **A CSV load holds a chunk of rows, not every row of its file** ([#450](https://github.com/GrafeoDB/grafeo/issues/450)): `load_nodes_csv`, `load_edges_csv` and their procedures write 16,384 rows at a time in the call's transaction, still all or nothing. The file's text is still read whole, and with a WAL or change data capture the rows are held until the commit.
- **A SPARQL CONSTRUCT applies its solution modifiers before its template**: `ORDER BY`, `OFFSET`, `GROUP BY` and `HAVING` shape the solutions, as SPARQL 1.1 section 15 has it, where only `LIMIT` applied, so `ORDER BY ... LIMIT n` kept an arbitrary n triples.
- **A SPARQL `HAVING` alone groups the solutions**: without `GROUP BY`, the solutions form one group, kept only when the condition holds (SPARQL 1.1 section 18.2.4.1); the `HAVING` was ignored. The same holds in a `CONSTRUCT`.
- **A SPARQL join in `GRAPH <iri>`, `GRAPH ?g` or after `FROM <iri>` reads only the matching subjects** ([#810](https://github.com/GrafeoDB/grafeo/issues/810)): as on the default graph; with 3 matching subjects among 200, a two-pattern join scans 6 rows instead of 206.
- **SPARQL `SELECT *` gives the query's own variables** ([#792](https://github.com/GrafeoDB/grafeo/issues/792)): property-path middle nodes, negated-set predicates and blank nodes no longer show as extra columns or extra `DISTINCT` rows.
- **SPARQL's `xsd:string` of a double or a float has no exponent between 0.000001 and 1,000,000**: `xsd:string(1.25e0)` is `"1.25"` and `xsd:string(1e0)` is `"1"`, as XPath casts them, where it was `"1.25E0"`.
- **A grouped SPARQL `SELECT` returns what it lists**: the result has only the selected columns, in their order.
- **A SPARQL `SELECT` expression reads an alias defined before it**: `SELECT (?x + 1 AS ?next) (?next * 2 AS ?doubled)` gives both, where `?doubled` was unbound.
- **SPARQL's `COUNT(DISTINCT *)` counts the distinct solutions**: it gave 0.
- **SPARQL's `MINUS` compares the variables both solutions bind**: an unbound variable no longer decides the match.
- **SPARQL's `HAVING` takes several conditions, and `GROUP BY` a bare function call**: `HAVING (COUNT(*) > 1) (SUM(?n) < 9)`, `GROUP BY LCASE(?city)`, and a call of an IRI function in `FILTER` and `HAVING` were syntax errors.
- **SPARQL's `BASE` resolves relative IRIs**: in patterns, updates, `PREFIX` and `IRI()`, as RFC 3986 defines it, where it had no effect. Turtle's `@base` resolves `../cities`, `/cities` and `?sort=name` the same way.
- **A SPARQL query with several `FROM` graphs reads a shared triple once**: a triple in two of them gave its solutions twice, so `COUNT` and `SUM` were too high.
- **SPARQL names take letters outside ASCII, and a dot after a blank node label ends the triple**: `?naïef` and `_:één` were syntax errors, and in `_:a <p> _:b. _:b <q> 1` the first `_:b.` was another node.
- **Blank nodes made in a later process stay new nodes**: after a reopen, a new blank node from a Turtle load, `INSERT DATA` or `BNODE()` could take a stored one's label and merge with it.
- **SPARQL's `BNODE(text)` gives one blank node per text and solution**: the same text gave the same node in every row and every query.
- **SPARQL `INSERT ... WHERE` writes the triples of its template that hold a blank node**: each solution now writes them with new blank nodes; they were skipped.
- **SPARQL `VALUES` with `UNDEF` after a pattern joins as when written first**: it could give no rows, and an entry matched by value (`7.0` against a stored `7`) where it should match by term.
- **SPARQL keeps the sign of a number written with one**: `+3.5` is a term of its own, so a pattern with it matches only that term, not `3.5`; `=` still compares the values.
- **SHACL's `sh:not`, `sh:and`, `sh:or` and `sh:xone` in a property shape test each value**: every value node the path reaches is tested and a failing one is reported with its `sh:value`, as SHACL 1.0 specifies.
- **A query error's markers stay on its line**: the carets under the shown line stop at its end, and rendering takes room in proportion to that line.
- **One long path search stops at the query timeout**: shortest-path and selective path searches check `Config::with_query_timeout` as they go.
- **A questioned edge pattern in a selective path pattern is refused**: `MATCH ANY SHORTEST (a)-[:R]->?(b)` fails with `GRAFEO-Q004`, where it took `->?` as exactly one edge.
- **A C# result stream that is never disposed is freed**: streams, nodes, edges, results and options are released by their finalizer, so an undisposed stream no longer keeps the database open.
- **A map with the keys of a node is no longer taken for one**: `nodes()` and `edges()` in the bindings list what the engine returned, by type, so `RETURN {_id: 1, _labels: []}` is no node. C# and Dart now also list those inside returned lists, maps and paths.
- **An item of `nodes(p)` keeps the node's id under `_id`**: a property named `_id` or `_labels` no longer shadows it; `n._id` still reads the property.
- **An item of `nodes(p)` and `relationships(p)` is the node or the edge**: `nodes(p)[0] = a` and `a IN nodes(p)` are true in GQL and Cypher. Write `labels(nodes(p)[0])` for its labels.
- **A node or edge never equals an integer a variable holds**: `UNWIND [0] AS x MATCH (n) WHERE n = x` found node 0 in 0.6.3; in GQL and Cypher `=` is now false and `<>` true.
- **A node or edge taken through `CASE` or `coalesce` is still one**: `id()`, `labels()` and `properties()` of `coalesce(n, 1)` gave null, and `IS TYPED NODE` false.
- **Lists and maps with a node and an edge of the same id are not equal**: `[a] = [r]` and `{k: a} = {k: r}` are false in GQL and Cypher, where the ids decided.
- **Go, C# and Dart report the columns of a result without rows**: an empty result had no column names; the new C function `grafeo_result_columns_json` gives them.
- **A node or edge built into a value is the node or edge**: list comprehensions, `CASE`, `coalesce`, list concatenation, `reduce` and Gremlin's `group()` return it, where they returned its id.
- **A Python time keeps its nanoseconds**: it comes back as `grafeo.Time` where `datetime.time` cut them to microseconds.
- **Python takes a `timedelta` as a duration parameter**: it was refused.
- **A Python date or datetime outside years 1 to 9999 comes back**: as a Grafeo type; it came back as `None`.
- **The Node.js types declare the language methods again**: `executeCypher`, `executeSql` and the other language methods were missing from the TypeScript declarations of 0.6.2 and 0.6.3.
- **A Node.js timestamp keeps its microseconds**: it comes back as `{ $timestamp_us: n }` where a `Date` cut it to milliseconds.
- **An aggregating RETURN without aliases returns nodes and edges**: `MATCH (n) RETURN n, count(n)` gives the nodes, in GQL and Cypher, where it gave their ids.
- **`SET x = e` and `SET x += e` copy the properties of a node or relationship `e`**: in GQL and Cypher, also in MERGE's `ON CREATE` and `ON MATCH`; nothing was set.
- **MERGE's `ON MATCH` and `ON CREATE` read the merged node**: `ON MATCH SET m.seen = m.name` sets what the merged node holds, where it wrote null and so removed the property.
- **Quantifiers follow three-valued logic**: `all`, `any`, `none` and `single` give null where a null item could decide them; they counted it as false.
- **`IN` an empty list is false**: `null IN []` gave null.
- **A list slice with a null bound is null**: `list[null..2]` and `list[1..null]` gave the list as if the bound were left out.
- **A DELETE may name a node and its edges together**: `MATCH (a)-[r]-(b) DELETE a, r, b` deletes them in any order over any rows, and fails with `G1001` only for an edge the clause leaves.
- **A SET, REMOVE or DELETE of a null target does nothing**: `OPTIONAL MATCH (a:Missing) SET a.x = 1`, and the same with REMOVE or DELETE, change nothing, where they failed with a type error.
- **`nodes()` and `relationships()` take any path expression**: `nodes(null)` is null; any argument but a variable was refused.
- **The percentile of `percentileDisc` and `percentileCont` may be a parameter or an expression of constants**: `percentileDisc(n.price, $p)` reads `$p`; anything but a number literal was read as 0.5.
- **A percentile outside 0 to 1 fails the statement**: with GQLSTATUS `22003` (`22G03` for a null or a non-number), where it was moved to the nearest end.
- **Cypher's `^` is left associative**: `2 ^ 3 ^ 2` is 64, as openCypher defines it; it was 512.
- **A stored procedure is called by its whole name**: `CALL test.doNothing()` calls `test.doNothing`, where a dotted name was looked up by its last part.
- **A procedure that returns nothing keeps the rows of the query that calls it**: `MATCH (n) CALL test.doNothing() RETURN n` returns every `n`; it returned none.
- **A stored procedure's arguments are checked against its parameter types**: an argument converts as a property of that type would, and one the type does not take fails the statement with a GQLSTATUS of class `42`.
- **YIELD refuses a name twice or a name already bound**: `YIELD a, b AS a` and an output named like an earlier variable fail; the second won silently.
- **The WHERE of a Cypher WITH reads the variables bound before it**: `MATCH (a) WITH a.name AS name WHERE a.age > 30` filters by `a`, where it failed with an undefined variable.
- **Cypher takes reserved words as labels, relationship types and property keys**: `(:Order)-[:CONTAINS]->(n {end: 1})` needs no backticks, as in openCypher. A reserved word as a variable fails with an error that says to write it in backticks.
- **A Cypher parameter may be named by a number**: `$1` is a parameter; it was a syntax error.
- **A Cypher pattern comprehension runs in a WHERE**: `MATCH (n) WHERE size([(n)-->(m) | m]) > 0` runs, where it failed with an internal error. Elsewhere, such as in ORDER BY or SET, it fails as unsupported (`GRAFEO-Q004`) until 0.6.5.
- **A Cypher pattern comprehension keeps a match whose projection is null**: `[(n)-[:T]->(b) | b.name]` is `[null]` for a `b` without a name; the match was dropped.
- **A Cypher pattern comprehension starts from an `UNWIND` item**: `UNWIND nodes AS x RETURN [(x)-->(y) | y]` runs for a list of nodes, where it was refused.
- **Read-only opens remove the spill directories of crashed processes**: the first read-only open of a process removes its user's spill directories left by crashed read-only opens. Directories left by 0.6.3 and earlier stay, with one warning giving their count and size.
- **`SET x = null` and `SET x += null` no longer lock what they set**: they change nothing, and two transactions running one on the same node both commit, where the second hit a write conflict.
- **A long explicit transaction keeps one copy of its write claims**: with no savepoint open, a bulk update no longer holds a second copy of every claim until the commit.
- **The CLI writes engine warnings to standard error**: with `--format json` or `csv`, standard output now holds only the result.
- **A RETURN value that is a node in some rows and a plain value in others comes back as the node**: `CASE WHEN c THEN n ELSE 1 END` and similar gave the id; each row now has the type of the part it took.
- **SPARQL `DELETE/INSERT ... WHERE` holds its input once, under the query memory limit**: it kept a copy per solution, without bound; past the limit it now fails with `GRAFEO-S001` before writing.
- **SPARQL's leapfrog join and a per-row `EXISTS` stay within the query memory limit**: past it they fail with `GRAFEO-S001`, where their state grew without bound.
- **`KEEP DIFFERENT EDGES` ends on a cycle**: it is searched as a trail, as `MATCH DIFFERENT EDGES` is, where it ran until the query timeout.
- **`$ne` and `$nin` keep a node without the property** ([#742](https://github.com/GrafeoDB/grafeo/issues/742)): in the search `filters`, `{"deleted": {"$ne": true}}` now keeps nodes without `deleted`.
- **A null or malformed search filter is refused**: an unknown operator, a null value or a wrongly typed operand is an invalid-value error (`GRAFEO-V001`) naming the key, where it matched no node, or every node.
- **EXPLAIN and PROFILE answer for a SPARQL query on the compact triple index**: with the `ring-index` feature, they failed with an internal error; the plan now shows the leapfrog join.
- **A GQL `LIMIT` keeps its rows before a `DISTINCT`, a grouping, a `WHERE` or an `ORDER BY`**: `MATCH (n:Person) WITH n.age AS a LIMIT 10 RETURN DISTINCT a` returned no rows in 0.6.3.
- **A spilled sort holds the memory limit to the end**: a GQL sort that spilled read every run back at once to finish, and now merges them within the limit; under a query memory limit below 16 KiB it fails with `GRAFEO-S001`.
- **A sort under `SKIP` spills**: `ORDER BY ... SKIP n` past the query memory limit spills and answers, where 0.6.3 failed with `GRAFEO-S001`.
- **Change events keep rising timestamps past 65,535 in one millisecond**: no timestamp repeats, and a commit's events take consecutive ones in write order.
- **Change data capture timestamps keep rising across reopens**: a reopen never hands out a timestamp below one already given; 0.6.3 started again from the wall clock.
- **A count of a variable from before a chain of hops skips its nulls**: after an `OPTIONAL MATCH` and a chain of hops, GQL's `count(t)` counted the paths where `t` is null.
- **A Gremlin `.limit()` after a range `has` and a traversal keeps every row it should**: it often returned fewer rows than it should, or none.
- **Gremlin `path()` lists every element of the path**: each vertex and edge in order, and `path().by('name')` their names, where it gave the last vertex. A `path()` after `values()`, `select()` or `repeat()` fails as unsupported.
- **Gremlin `drop()` returns nothing**: as in TinkerPop, where it returned a row per dropped element.
- **Gremlin `select()` of `as()` labels and `project()` apply their `by()` modulators to their keys in turn**: `select('a', 'b').by('name')` gives both names, as in TinkerPop.
- **SQL/PGQ compares values of two kinds where the statement does**: a comparison that can fail with `22G04` no longer runs before a condition written ahead of it, so `WHERE b.active = 1 AND b.code = 5` skips inactive nodes' string codes. A join on values of two kinds now fails with `22G04` in every plan.
- **A check that can fail waits for the conditions written before it on other nodes**: `MATCH (a)-[:KNOWS]->(b {active: 1}) WHERE 10 / a.k > 0` no longer divides by a zero `k` when no friend is active.
- **A property is read from any expression that can hold a node, an edge or a map**: `coalesce(a, b).name` and `([a] || [r])[0].name` work, where they were refused.
- **A node or edge taken from a list of mixed items keeps its kind**: after `UNWIND [a, r, b] AS x`, `x.name`, patterns and writes take that node or edge, where they could take another with the same id. `RETURN x` gives the elements, not their ids, and an item of the wrong kind for its place raises `22G12`.
- **`RETURN n ORDER BY n` sorts nodes and edges by id**: it sorted by the number of properties, so `LIMIT` could keep other rows.
- **Each branch of a set operation in a `CALL` keeps the kind of its values**: after a `UNION`, `EXCEPT`, `INTERSECT` or `OTHERWISE` in a `CALL`, each row keeps its branch's types, where a list of edges could come back as the nodes with those ids.
- **Nodes and edges of a mixed list sort in openCypher's order**: after maps and before lists, each by id, in `ORDER BY`, `min` and `max`.
- **`keys()` reads a node or an edge taken from a list**: `keys(ns[0])`, `head` and `last` give its property names; it was null.
- **`min` and `max` of nodes or edges give a node or edge**: where 0.6.3 returned the id. `max(id(n))` gives the integer.
- **A `UNION` in a `CALL` keeps nodes, edges and integers with the same id apart**: each has its own row, where one was dropped.
- **`SAME` and `ALL_DIFFERENT` tell a node from an edge**: `SAME(a, r)` of a node and an edge is false and `ALL_DIFFERENT(a, r)` true, where they compared the ids alone.
- **A group variable keeps its edges through a second quantified edge pattern**: in `(a)-[x:R]->{0,10}(m)-[y:S]->{1,10}(c)`, `x` holds its edges, where reading them gave the node with the same id, or null.
- **PROFILE shows the top-k that runs**: an `ORDER BY ... LIMIT` is one `TopK` line, where PROFILE showed a full sort.
- **`PROFILE` of a GQL query runs the plan the query runs**: its lines show the operators that execute, and a sort that spills spills under `PROFILE` too.
- **The Python package carries its license**: the source distribution and the wheels include `LICENSE`, listed as `License-File` in their metadata.
- **The Linux Python wheels name their commit**: `build_info()["commit"]` gives the commit the wheel was built from; it was `None`.
- **A read of text past the memory limit reads one value, not its whole chunk**: a point read under a tight limit takes 119 thousand instructions where it took 28 million (Callgrind, 20,000 rows).
- **A refused SPARQL delete gives its memory back at once**: its reservation stayed until the transaction ended, so later writes in it could be refused.
- **RDF exports load back as the same graph**: Turtle, N-Quads and N-Triples exports and RDF change events escape characters a document cannot hold and relabel blank nodes the format does not allow. 0.6.3 wrote such terms as stored, so they could not be read back.
- **Turtle names take letters outside ASCII**: `ex:Kraków` and the blank node `_:één` failed to load.
- **An offset without a colon is read**: a time or datetime in text may end in `+0100`, ISO 8601's basic form, as well as `+01:00`.
- **A year beyond the range of a date is no value**: `date('+999999999-12-31')` gave a wrong date; such years are now null, and raise `22008` in a map.
- **The cloud deployment guides keep the database on a disk**: the Azure, AWS and Google Cloud guides use a data disk or a `ReadWriteOnce` volume with one instance. Deployments that followed the earlier guides should run one instance and move the file to a disk.

### Security

- **`compact()` overwrites the file's unused pages** ([#712](https://github.com/GrafeoDB/grafeo/issues/712)): after `compact()` the database file holds no deleted value in pages left over from an earlier checkpoint.
- **A crafted snapshot or database file cannot exhaust memory**: a snapshot, database file or WAL whose lengths do not match its data is refused before anything is allocated for it.

### Contributors

- Thanks to [teipsum](https://github.com/teipsum) for inserting and deleting RDF triples by value ([#834](https://github.com/GrafeoDB/grafeo/issues/834), [#844](https://github.com/GrafeoDB/grafeo/pull/844)).
- Thanks to [1pxone](https://github.com/1pxone) for procedures of one's own ([#802](https://github.com/GrafeoDB/grafeo/issues/802), [#846](https://github.com/GrafeoDB/grafeo/pull/846)), Cypher's dotted temporal functions ([#804](https://github.com/GrafeoDB/grafeo/issues/804), [#847](https://github.com/GrafeoDB/grafeo/pull/847)) and the refused rebinding of variables ([#795](https://github.com/GrafeoDB/grafeo/issues/795), [#845](https://github.com/GrafeoDB/grafeo/pull/845)).
- Thanks to [temporaryfix](https://github.com/temporaryfix) for the SPARQL-only WebAssembly build ([#830](https://github.com/GrafeoDB/grafeo/pull/830)), the graph model and features `db.info()` reports ([#831](https://github.com/GrafeoDB/grafeo/pull/831)), SPARQL joins inside named graphs ([#810](https://github.com/GrafeoDB/grafeo/issues/810), [#832](https://github.com/GrafeoDB/grafeo/pull/832)) and filters that read properties per chunk ([#654](https://github.com/GrafeoDB/grafeo/issues/654), [#833](https://github.com/GrafeoDB/grafeo/pull/833)).
- Thanks to [TimoCDV](https://github.com/TimoCDV) for points as property values and their functions ([#534](https://github.com/GrafeoDB/grafeo/issues/534), [#840](https://github.com/GrafeoDB/grafeo/pull/840), [#841](https://github.com/GrafeoDB/grafeo/pull/841)).

## [0.6.3] - 2026-11-15

SPARQL transactions release: SPARQL in a transaction reads one snapshot, conflicting updates fail at commit and graph operations run inside transactions; the plan cache, the per-query memory limit and path searches are bounded. Results that change on upgrade: a statement over the per-query memory limit fails with `GRAFEO-S001` in builds with disk spilling, a path search over its budget fails with `GRAFEO-S001` instead of `GRAFEO-Q006`, the second of two transactions that write one SPARQL triple, one of them deleting it, fails with `GRAFEO-T001`, SPARQL at a viewing epoch fails with `GRAFEO-Q004`, a standalone type that a graph type lists keeps applying in the default graph, `CLEAR GRAPH` of a missing graph fails unless `SILENT`, a SPARQL `MINUS` after another one or after a sub-SELECT removes its solutions, a time-travel read before a snapshot import or restore fails with `GRAFEO-V001`, a MERGE of a pattern another open transaction is creating now fails with the retryable `GRAFEO-T001` instead of creating a duplicate (the application retries the statement or the transaction), and reported RDF memory rises to what the store holds, so an RDF database near its memory limit reaches it sooner. Building from source needs Rust 1.100 or later.

### Added

- **`Config::with_path_search_budget`** ([#492](https://github.com/GrafeoDB/grafeo/issues/492)): sets the bytes the paths of one variable-length or shortest-path search, or one RDF property path search, may hold, never above the memory limit; the nodes an `ANY SHORTEST` or `shortestPath` search visits are not counted yet. In the bindings it is `path_search_budget` (Python), `pathSearchBudget` (Node, WASM, Dart), `SetPathSearchBudget` (C#), `PathSearchBudget` (Go) and `grafeo_options_set_path_search_budget` (C).
- **`Config::with_plan_cache_limit`** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): bounds the plan cache in bytes, by a deep estimate of each plan. The default is a sixty-fourth of the memory limit, at least 4 MiB and at most 64 MiB; 0 turns the cache off.
- **`validate()` names the nodes a listed type would refuse** ([#764](https://github.com/GrafeoDB/grafeo/issues/764)): the warning `LISTED_TYPE_ROWS` gives, per node type and graph not bound to a graph type that lists it, the count and the first ids of the nodes that break the type, with the steps to make it a type of its own again. Run it after upgrading a file in which 0.6.2 took a standalone type over.
- **Hybrid search takes a beam width** ([grafeo-server#85](https://github.com/GrafeoDB/grafeo-server/issues/85)): `GrafeoDB::hybrid_search_with` with `HybridSearchOptions` sets the vector half's `ef`, as `vector_search` does, and `grafeo::FusionMethod` names the fusion both take; `hybrid_search` is unchanged.
- **A Silicon Valley demo dataset ships on npm and PyPI**: `@grafeo-db/datasets` and `grafeo-datasets` hold one 64-node graph after the HBO series Silicon Valley, as nodes and edges, a timeline, GQL, Cypher, Turtle and MiniLM vectors (384 dimensions). Both follow the engine's version.

### Changed

- **Rust 1.100 or later is required**: the minimum supported Rust version is 1.100.0 (was 1.99.0).
- **The documentation moves to docs.grafeo.dev with a new structure**: its pages are grouped in seven sections, and every old link redirects to its new page.
- **A path search over its budget fails with `GRAFEO-S001`** ([#492](https://github.com/GrafeoDB/grafeo/issues/492)): it names the path search budget and its setting, in GQL, Cypher and SPARQL; it was `GRAFEO-Q006`. An RDF property path reads the same budget as the others, no longer narrowed to the memory free when it was planned.
- **The plan cache is bounded in bytes and reported in full** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): it held 1,000 plans whatever their size, and `memory_usage()` counted only its map. Now one byte bound holds parsed and optimized plans, a plan larger than the bound runs uncached, a repeated statement shares the cached plan instead of copying it, and `memory_usage().caches` reports what the plans hold plus `plan_cache_limit_bytes`.
- **A standalone type a graph type lists stays in force** ([#764](https://github.com/GrafeoDB/grafeo/issues/764)): a type made with `CREATE NODE TYPE` or `CREATE EDGE TYPE` keeps applying by its label in every graph once a graph type lists it, and also in that graph type's graphs, which reverses 0.6.2 for this case; `DROP GRAPH TYPE` leaves it, `DROP NODE TYPE` of it is refused while a graph type lists it, and a pattern may name it only as it is. Types a graph type declares itself, and files in which 0.6.2 already took a type over, keep the 0.6.2 rule.
- **Conflicting SPARQL triple updates fail at commit** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): when two transactions write the same triple in one graph and one of them deletes it, the second to commit fails with `GRAFEO-T001` and is rolled back; both committed before, so a delete could silently undo the other's insert. Two inserts of one triple both commit, and a transaction also conflicts with a bulk load (`load_rdf_text`, `load_rdf_into`, `batch_insert_rdf`) that commits while it is open; the load itself is never refused.
- **SPARQL graph operations run inside a transaction** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): `CREATE`, `DROP`, `CLEAR`, `COPY`, `MOVE` and `ADD` apply at the commit in order with the transaction's triple updates, and its later statements see them; 0.6.2 refused any SPARQL statement after one with `GRAFEO-T004`. Graph operations on different graphs, or a graph operation and a triple update in one graph, no longer conflict; two transactions changing one graph still fail with `GRAFEO-T001`.
- **The per-query memory limit covers every operator that holds rows** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): `Config::with_query_memory_limit` now caps what one statement's sorts, groupings, hash and nested-loop joins, distincts, set operations, top-k heaps, correlated subqueries, eager reads and stored procedure results hold together, strings and lists included, where it covered sorts and groupings only; at the cap a GQL sort spills first and the others fail with `GRAFEO-S001` naming the limit, changing nothing. It holds in builds with disk spilling (the Python, Node, C, C#, Go and Dart packages, grafeo-server and the CLI); the default `grafeo` crate and the `edge` and WebAssembly builds do not enforce it yet.
- **A SPARQL `ORDER BY` past the per-query memory limit fails** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): a full sort over `Config::with_query_memory_limit` fails with `GRAFEO-S001` naming the limit in the builds that enforce it, since SPARQL sorts do not spill yet; `ORDER BY ... LIMIT` keeps only the rows it returns and answers.
- **SPARQL reads at a viewing epoch are refused** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): with `set_viewing_epoch` set, a SPARQL query or SHACL validation fails with `GRAFEO-Q004` (RDF data keeps no history) instead of reading the present.

### Deprecated

- **`GrafeoDB::rdf_store()` is deprecated**: writes through the RDF store bypass transactions and snapshot reads; use SPARQL updates in a session or transaction, or `batch_insert_rdf`. Removed in 0.7.0.

### Fixed

- **Index names across graphs** ([#723](https://github.com/GrafeoDB/grafeo/issues/723)): `DROP INDEX` in one graph keeps the name of the same index in other graphs, `SHOW INDEXES` lists only the current graph's indexes, and the direct index drops and `DROP GRAPH` remove a name no graph uses any more.
- **`CLEAR GRAPH` of a missing graph fails unless `SILENT`** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): as `DROP GRAPH` does (SPARQL 1.1 Update 3.1.5), in a transaction or not. Inside a transaction a `CLEAR` no longer makes a missing or dropped graph exist until the commit, so a later `CREATE GRAPH` of it succeeds and a later `DROP GRAPH` fails, as when run one by one.
- **The memory limit counts label and edge-type names in full** ([#751](https://github.com/GrafeoDB/grafeo/issues/751)): `memory_usage()` and the limit's account missed about 41 bytes per label and 27 per edge type (1.35 MB at 20,000 of each), so a database with many labels held more than the limit saw.
- **The memory limit counts RDF term text, and holds each term once** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): `memory_usage()` and the limit's account missed the text of every IRI, literal and blank node and each stored triple's allocation, so a stored triple held 761.6 B against 549.1 B counted. A term repeated across triples is now held once, 113 B less per triple in the test data (648.3 B held, 647.2 B counted), and reported RDF memory rises to what is held.
- **What a transaction at an older snapshot keeps is counted and freed when it ends** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): the triples later commits deleted, the graphs they cleared or dropped, and the writes kept for conflict checks are in `memory_usage().rdf.snapshot_bytes` and the memory limit, and are freed when the last reader that needs them ends.
- **A plan chosen on an empty graph replans after a bulk load** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): a cached plan is made again once a count the planner reads (nodes, edges, a label's nodes, an edge type's edges) doubles or halves by at least 1,000 rows.
- **A plan built before a schema change is no longer cached after it** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): a statement planned while an index, constraint, type or graph changed runs once and is planned again next time; a schema change queued in an open transaction no longer drops other sessions' plans, and a rollback keeps them.
- **The default path search budget is at most 256 MiB** ([#492](https://github.com/GrafeoDB/grafeo/issues/492)): a quarter of the memory limit, so a 64 GiB limit let one search hold 16 GiB before it failed.
- **A SPARQL `MINUS` after another `MINUS`, a `VALUES` block or a sub-SELECT removes its solutions**: such a `MINUS` (after a sub-SELECT with `DISTINCT`, `ORDER BY`, `LIMIT`, `OFFSET`, `GROUP BY` or a renamed variable) was skipped and kept every solution, also in 0.6.2. Such queries now return fewer rows.
- **A read before a snapshot import is refused**: after `import_snapshot` or `restore_snapshot`, a time-travel read before the snapshot's epoch, or before the restore by time, fails with `GRAFEO-V001` ("history before epoch ... is not retained") under every history retention, where with retention on it answered with the imported data.
- **Concurrent MERGEs of one pattern create it once**: two transactions that MERGE the same pattern no longer both create it; the second fails with the retryable `GRAFEO-T001`, its retry of the statement or transaction matches, `INSERT` or `CREATE` still add an element each time, and a `UNIQUE` or `NODE KEY` constraint covers every writer. A bulk MERGE that creates new keys costs about 3% more per statement.
- **A MERGE that only matches no longer conflicts**: two transactions that MERGE the same existing node without `ON MATCH SET` both commit; before, the second failed with `GRAFEO-T001`.
- **Concurrent inserts under a key constraint make progress**: when open transactions claim each other's key values in a cycle, the one that began first commits and the others fail with the retryable `GRAFEO-T001`; before, all of them could fail on every retry. Updates of existing nodes in overlapping orders (`MERGE ... ON MATCH SET`, `SET n += ...`, `upsert_nodes`) can still fail on every retry until 0.6.4.
- **SPARQL reads in a transaction are snapshot isolated** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): every SPARQL query in a transaction reads the triples and named graphs as they were when the transaction began, with its own updates, at the same point as its GQL and Cypher reads; an auto-commit query reads one committed state for its whole run. It saw triples, graphs and clears that other sessions committed meanwhile.
- **Checkpoints, copies and exports write the RDF data of one epoch** ([#718](https://github.com/GrafeoDB/grafeo/issues/718)): a checkpoint, `save`, a copy or `export_snapshot` that runs while SPARQL updates commit writes the RDF triples and named graphs as of its epoch, with commits going on while it writes. `rdf_schema()` lists the named graphs (it returned an empty list) and reads at one epoch.
- **The CLI opens every database the default `grafeo` build writes** ([#763](https://github.com/GrafeoDB/grafeo/issues/763)): `cargo install grafeo-cli` and the pre-built binaries now have the same features, vector, text and hybrid search, change data capture and graph algorithms included, so a file with a vector or text index opens. A database holding data the build cannot read, such as RDF triples, is refused with the `cargo install grafeo-cli --features ...` line that adds the feature.
- **SQL/PGQ ranges on one-kind columns use the range scan again**: a `<`, `<=`, `>`, `>=` or `BETWEEN` on a property whose values are all of the bound's kind reads its index by range and skips chunks by their stored bounds, as in 0.6.1. A column holding values of several kinds still scans and raises 22G04.
- **Concurrent sorts and groupings keep their memory consumers** ([#674](https://github.com/GrafeoDB/grafeo/issues/674)): each spillable sort and aggregate registers under a name of its own and unregisters only that one when it finishes or fails.

## [0.6.2] - 2026-11-08

Correctness release: comparisons, nulls and operands of the wrong kind follow ISO GQL and openCypher more closely, a refused permission has its own code, a session can be kept from reading local files, and a graph cleared and written back keeps its size. Results that change on upgrade: a string never equals a number, `{k: NULL}` in a pattern finds nothing, an operator given a value of the wrong kind raises 22G12 where it answered null, and a file database checkpoints by itself (Changed lists each). Plus join orders from sampled degrees, cycles closed by intersection and lookups that need no index.

### Performance

- **Planner**: comma patterns pick their join order from sampled degrees, cycles close by lookup or intersection, and same-type chains up to 6 hops count without listing paths. Common queries stay at their speed; the first plan of a comma pattern costs a little more.
- **Pinned far nodes and `IN`**: a hop to a pinned node starts at that end when it costs less, a key on several nodes reads the shorter side, and a long constant `IN` list is a set.
- **Lookups with no index**: an equality on a property reads its column directly, a `LIMIT` stops early, and reopened columns skip chunks by their stored bounds.
- **Typed graphs**: a read no longer pays for a graph type's checks, which only a write needs.
- **Constraints**: `UNIQUE` and `NODE KEY` build an index on their first property, so an insert under one no longer reads the whole label.
- **Weighted algorithms**: Dijkstra, SSSP, A*, Bellman-Ford, Floyd-Warshall, Kruskal, Prim, `max_flow` and `min_cost_max_flow` read each edge's weight directly instead of loading the whole edge; Dijkstra takes about a third fewer instructions.
- **Smaller default builds**: the `wal` feature no longer pulls in tokio; only `async-storage` and `server` do.

### Changed

Queries that ran in 0.6.1 and now fail or behave differently.

- **`CREATE INDEX`** holds its label only: writes on other labels no longer pay for it. A query on another label scans, with the same rows and a note in `EXPLAIN`; a query with no label reads the label indexes and scans only the rows they do not cover. Existing indexes stay as they are, and `create_property_index` still covers every label. A 0.6.1 release opens such a file with the same rows, without those indexes, and a checkpoint there drops them.
- **Closed graph types**: `REMOVE` fails with `G2000` when it would take a node's last label or the label that declares a property it holds, and so does removing a label an edge type's endpoints need, wherever that rule applies. `import_tsv`, `import_tsv_str` and `import_mmio` fail the same way when the graph's rules refuse `_Imported` nodes or the edge, as does dropping or replacing a property that nodes or edges still hold. `DROP NODE TYPE` and `DROP EDGE TYPE` are refused while a closed graph type bound to a graph lists the type. Files already holding such data still open.
- **Writes**: `|`, `!`, `%` and parentheses in the labels of an `INSERT` or a single-node `MERGE` are an error naming the statement, as they name no labels.
- **Rules**: a rule added over data that breaks it fails with `GRAFEO-V001`, and so does a commit whose writes break a rule added since the transaction began.
- **Graph types**: a type a graph type lists applies only in graphs bound to it, so its rules and defaults no longer reach other graphs; `validate()` reports affected types, and Python warns at open. Dropping a graph type drops the types only it listed, and a second, different declaration of a type is refused. See the upgrade note.
- **Transactions**: `START TRANSACTION`, `COMMIT` and `ROLLBACK` on a per-call `execute` are refused, `CREATE GRAPH ... AS COPY OF` is refused in a transaction, and no SPARQL statement runs after a SPARQL graph operation until the commit.
- **A string and a number** are never equal: `'5' = 5` is false and `'5' <> 5` true, in GQL and Cypher, also in indexes, joins, `IN`, `MERGE` and upserts; `id(n) = '5'` finds nothing. In GQL, a node compared with `=` to another kind of value is false instead of an error.
- **Lists and records containing a null** can compare as unknown: `[null] = [null]` and `[1] = [null]` drop the row in a `WHERE`, while a definite mismatch such as `[1, 2] = [null, 3]` is false. A value containing a null matches nothing in a join or a lookup. `DISTINCT`, grouping and `UNIQUE` still treat nulls as one value.
- **Comparing values of two kinds** with `<`, `<=`, `>` and `>=`: GQL orders them as ORDER BY does (a string before every number, a boolean before every number), with or without an index; Cypher and Gremlin answer null; SQL/PGQ raises 22G04, as do its `=`, `<>` and `IN`, whichever plan reads them (an index or key-column read returned rows where the scan raised).
- **Wrong kinds**: an operator or list index given an operand of a kind it does not take (`true + 1`, `-'a'`, `[1, 2, 3][1.5]`) raises invalid value type (22G12) instead of answering null; a sign on a non-number reports 22G12 rather than 22G03. A null operand still gives null.
- **`+` of a string and another kind** in GQL raises invalid value type (22G12) in either order, for any non-null value that is not a string (`'x' + 3` gave `'x3'`, `'is:' + true` gave `'is:true'`).
- **Procedure arguments**: a value outside what an argument allows raises invalid parameter value (22023), in CALL (the load procedures included) and in the Python `db.algorithms` methods; `grafeo.pagerank(2.0)`, a negative `max_iterations`, a NaN tolerance or a negative `k` ran with meaningless results or clamped values (in Python, `pagerank(damping=2.0)` returned scores like 39,602,142,754). A missing required argument, or null for it, raises 22023 too, naming the argument and its type (it raised 22000). In the Python algorithm methods, `None` for an optional argument means its default, and `None` for a required one raises `GrafeoError` 22023 instead of `TypeError`. The load procedures take their arguments in the map or the positional form (`path`, then `labels`, or `type`, `source` and `target`), raise 22023 for a delimiter that is not one character, an unknown column type, a wrong key in `source` or `target` (an unknown key was ignored) or a `projection` (it was ignored), and 22G03 for an argument of the wrong type.
- **Edge weights**: weighted algorithms refuse an edge value they cannot use and name the edge and property: a non-number raises 22G12 (it read as 1.0); NaN, an infinity, or a negative weight in Dijkstra, A*, SSSP or a flow capacity raises 22023.
- **Procedure timeouts**: graph algorithm, search, schema and CSV load procedures, and the Python algorithm methods, stop at the query timeout with the usual timeout error, never a partial answer; a run used to hold its thread until it ended.
- **`grafeo.max_flow` and `grafeo.min_cost_max_flow` rows**: one row per edge that carries flow, so parallel edges each get a row; they gave one row per node pair.
- **`grafeo.topological_sort` on a graph with a cycle** raises a data exception (22000) naming one cycle, such as `3 -> 5 -> 8 -> 3`; it returned a row in an undocumented `error` column. The Python method still returns `None` for a cycle.
- **Minimum spanning trees of equal weight**: `grafeo.kruskal` and `grafeo.prim` return the one with the lowest edge ids (it depended on the order edges were read).
- **A WAL with an empty segment**, which a crash in 0.6.1 could leave while starting one, is refused at open with an error naming `wal_salvage`: reopen it once with `wal_salvage`, which sets the empty file aside and loses no commit (#725).
- **Incremental backups that cannot continue their chain** fail with `GRAFEO-S005`, naming the cause: no backup cursor, a chain behind the cursor, or log that was removed. Some of these raised an invalid-input error. A new full backup starts a new chain (#673).
- **Automatic checkpoints are on**: a file database checkpoints by itself once its WAL holds 256 MiB past the last checkpoint, on a background thread that starts when it first has work; turn it off with `checkpoint_wal_size=None` (Python), `checkpointWalSize: null` (Node.js) or `Config::without_checkpoint_wal_size()`. The WAL's segment size is a setting (`wal_segment_size`, 1 MiB to 1 GiB, 64 MiB by default), and a checkpoint size below 1 MiB is refused.
- **The default memory limit follows the process's real ceiling** ([#751](https://github.com/GrafeoDB/grafeo/issues/751)): 75% of the smaller of the machine's memory and any cgroup (Linux, at the process's cgroup or a parent) or job-object (Windows) limit. Windows and macOS now read their memory instead of assuming 1 GiB; WASM keeps 768 MiB.
- **`Config::with_memory_limit` is enforced** ([#751](https://github.com/GrafeoDB/grafeo/issues/751)): every write that grows the store (a node, edge or value write in GQL, Cypher, the direct API, a bulk load or a CALL, an RDF triple in each form, a property, text or vector index build) is granted against the limit, with an eviction pass that spills what it can first, and one that passes it is refused with `GRAFEO-S001`; reads that fit their query-memory budget still run. A database file above its limit opens with a warning (`MEMORY_LIMIT_PASSED`) and replays regardless of it, so its first write is refused. Under pressure a file database spills its older row groups' indexed embedding columns and keeps the newest's; a write into a spilled column needs no room for it.
- **A per-query memory limit, `Config::with_query_memory_limit`** ([#751](https://github.com/GrafeoDB/grafeo/issues/751)): it caps what one statement's operators hold, defaults to the memory limit and never exceeds it; a sort or grouping past it spills first and, where it cannot spill, fails with `GRAFEO-S001` naming the limit and changes nothing. `memory_usage()` reports it as `query_limit_bytes`, in every binding.
- **`Config::with_memory_fraction` applies per open**: it is taken of the memory detected when the database opens, and a database file no longer stores its bytes; `with_memory_limit` is stored as before.
- **`file:` URLs follow RFC 8089**: in `LOAD CSV`, `LOAD DATA` and the load procedures, `file:///srv/data.csv` and `file://localhost/srv/data.csv` name the absolute path `/srv/data.csv` (`file:///` was stripped and the rest read as a relative path), and a `file:` URL with another host is refused.
- **Permission refusals have their own codes**: GQLSTATUS `42501`, with `GRAFEO-Q007` for a write, DDL or writing procedure that the session's role or graph grants refuse and `GRAFEO-Q008` for a statement that reaches outside the database on a session without external access; both were `GRAFEO-Q002` with `42000`. Python raises `GrafeoPermissionError`, a subclass of `GrafeoError`.
- **`memory_usage()` reports what the store holds**: its store, index, version and string-pool figures are the counted bytes, kept as each write grows them, instead of estimates.
- **A negative `SKIP` or `LIMIT` after a GQL `CALL`** raises 22G02, as in every other `RETURN`; 0.6.1 ignored the count.
- **`TierOverride::ForceDisk` is refused on sections that cannot spill**: only `VectorStore` can move to disk, so `ForceDisk` on another section (`TextIndex`, `PropertyIndex`, `LpgStore`, `RdfRing`, `CompactStore` and the rest) now fails `Config::validate`, where it was accepted and did nothing.
- **Temporal literal cleanup**: a `LOCAL DATETIME` property refuses `DATETIME '...'` with an offset, and a schema error names the value as the query writes it (`DATETIME '...'`, offset kept).

### Added

- **Graph procedures**: `CALL grafeo.ktruss()` and `grafeo.ktruss(k)`, `grafeo.total_triangles()` and `grafeo.subgraph_isomorphism(pattern_edges, pattern_nodes)`, and the Python methods `ktruss(k=None)` and `subgraph_isomorphism_count(pattern_edges, pattern_nodes)`.
- **Query warnings**: a statement that uses a deprecated form or has something worth knowing returns its rows with warnings, each with a GQLSTATUS code (class 01), a kind and a message. They are on `QueryResult::warnings` and on streaming results, in every binding (Python also raises them through `warnings.warn`), and the CLI prints them on stderr. Experimental.
- **SQL/PGQ `||`** concatenates strings and lists.
- **Procedures in every build**: `CALL grafeo.procedures()` and the CSV load procedures are listed in every build, with each argument's type, default and allowed values where it declares them. A call of a procedure this build leaves out fails with `GRAFEO-Q004`, naming the feature that brings it, instead of as an unknown name.
- **Sessions without external access**: `Identity::with_external_access(false)` refuses every statement that reads or writes outside the database, such as the CSV loads, before it runs.
- **The memory limit and spill settings at open, from every binding** ([#751](https://github.com/GrafeoDB/grafeo/issues/751)): C (`GrafeoOptions` with `grafeo_open_with_options`), Node.js, Python, Go, C# and Dart take the settings `Config` takes, and WASM takes `DatabaseOptions.memoryLimit` and `historyRetention`; `memory_usage()` reads them back in each binding (C reports them and the open's warnings as JSON, `MEMORY_LIMIT_PASSED` among them), an open past the limit warns and still reads, and a snapshot import takes them too (`Database.importSnapshot(data, options)` in WASM, `GrafeoDB::import_snapshot_with_config` in Rust).
- **Sessions in the bindings**: `db.session(read_only=..., external_access=...)` in Python, `db.session({ readOnly, externalAccess })` in Node.js and `grafeo_session_open` in C run queries with those limits; `external_access=False` refuses every statement that reads or writes outside the database.
- **The procedure listing says what each procedure does**: `CALL grafeo.procedures()` lists whether it writes the graph (`writes`, a BOOLEAN) and what it reaches outside the database (`external_access`: `'none'`, `'reads'` or `'writes'`).
- **`grafeo.pagerank`** warns (01Y01) when it runs out of iterations before its scores settle within `tolerance`.
- **WAL retention limit**: after a backup, checkpoints keep the WAL the next incremental backup needs, up to `Config::with_wal_retention_limit` (1 GiB by default; Python `wal_retention_limit`, Node `walRetentionLimit`). Past the limit the oldest log is removed with a warning, and the next incremental backup fails with `GRAFEO-S005`. `release_backup_cursor()` (Rust, Python, Node, C, C#) stops keeping log for backups (#673).

### Deprecated

- **`ZONED DATETIME '...'` and `ZONED TIME '...'` literals**: write `DATETIME '...'` or `TIME '...'` with an offset. They warn with 01X01 and 01X03, and 0.7.0 refuses them.
- **`+` on two lists** in GQL and SQL/PGQ: use `||`. It warns with 01X02, and 0.7.0 refuses it.

### Fixed

- **Label expressions on a path's first node**: `IS`, `&`, `|`, `!`, `%` and parentheses were ignored there, so `MATCH (x IS A)-[:R]->(t)` also matched nodes without `A`, and a `SET`, `REMOVE` or `DELETE` after it changed them. All GQL and SQL/PGQ path patterns now check them (#736).
- **Label expressions in writes**: `INSERT (n IS Person)`, `INSERT (n:A&B)` and `MERGE (n IS Person)` created a node with no labels; `IS A` and `A & B` now set those labels. Databases written before this may hold such nodes, and nodes changed or deleted by the query above, which no fix can recover: find unlabelled nodes with `MATCH (n) WHERE size(labels(n)) = 0 RETURN n`.
- **`UNIQUE`** refuses `0.0` and `-0.0` as duplicates whether or not the property has an index.
- **`UNIQUE`, `NODE KEY` and `MERGE`** treat `1`, `1.0e0` and the decimal `1.0`, and `[1]` and `[1.0]`, as one value, and `UNIQUE` and `NODE KEY` count every NaN, of either sign, as one value.
- **SPARQL joins**: fixed a slowdown in multi-way joins from 0.6.1.
- **SPARQL parsing**: a `.` after a `FILTER`, `OPTIONAL`, `MINUS`, `GRAPH` or nested group parses again (#737).
- **SPARQL subqueries and paths**: a sub-select inside `GRAPH ?g` binds `?g` (#739), `BIND(EXISTS {...} AS ?v)` evaluates (#740), and `EXISTS` and `NOT EXISTS` read each row's values, as the SPARQL 1.2 draft says. `?s :p? :o` with a constant object returns `:o` and the subjects that reach it, each once (it returned every subject of `:p`, repeated), a subquery with an aggregate gives all its rows, and nested groups keep their rows.
- **SPARQL graphs**: inside `GRAPH ?g { ... }`, `?g` is bound only after the group, as SPARQL says: a `FILTER` on `?g`, `?g` used as a term, and a nested `GRAPH ?g` inside `EXISTS`, `NOT EXISTS`, `OPTIONAL` or `MINUS` no longer see it bound early, which gave missing or extra rows. `GRAPH <iri>` over a graph the dataset does not hold gives no row (#738), `FROM` over two graphs returns a shared triple once, and `FROM` without `FROM NAMED` exposes no named graphs. A variable repeated within one triple pattern holds the same term in each position (`?x :r ?x`, `?g ?p ?g` inside `GRAPH ?g`, any pairing of subject, predicate, object and graph, also inside `OPTIONAL`); every matching triple was returned, and `COUNT(*)` counted them all.
- **Booleans**: `<`, `<=`, `>` and `>=` order false below true in every plan; they could return null and lose rows.
- **Comparing lists**: `<`, `<=`, `>` and `>=` on two lists or two paths compare element by element in GQL and Cypher; `[1] < [1]` is false (it was null).
- **Lists**: GQL `||` concatenates lists, and Cypher `+` appends or prepends a single value to a list, a null included (`[1, 2] + 3`, `[1, 2] + null`); both gave null before.
- **`+` with a string** in Cypher: a number and a string join in either order (`1 + 'a'` is `'1a'`, written as `toString()` writes it; it was null).
- **Grouping by a parameter**: a grouping key built from a parameter (`RETURN $p + 1 AS x, count(*)`, `$m.k`, `$list[0]`, `size($list)`) no longer fails with an undefined variable.
- **Schema statements** roll back with their transaction, also across a crash (#727).
- **Conditions that can fail**, such as `100 / n.age > 0`, no longer fail on rows a label or an earlier condition rejects.
- **Graph type patterns**: naming an existing type no longer wipes its properties, and several patterns of one edge type no longer lose all but the last.
- **Closed graph types in a schema**: a node or edge type added with `ALTER GRAPH TYPE ... ADD` is held like one listed by `CREATE GRAPH TYPE`, so `DROP NODE TYPE` and `DROP EDGE TYPE` refuse it while listed, and `ALTER GRAPH TYPE ... DROP` takes it out, in files written by 0.6.1 too.
- **Backups**: a restore checks the full backup's checksum, as it does an incremental backup's, and refuses a damaged file by name before it writes anything (#744); incremental backups and restores of a large WAL stream the log a segment and a frame at a time instead of reading it into memory (#673).
- **A null optional procedure argument**, however computed, takes the parameter's default instead of failing.
- **`grafeo.min_cost_max_flow`** gives each parallel edge its own capacity and cost (two edges costing 1 and 5 reported 50 where 30 is right), and refuses a negative-cost cycle the source reaches (22023), where the call never returned.
- **`grafeo.kruskal` and `grafeo.prim`** take the lightest of the edges between two nodes, in either direction, and `grafeo.prim` from a start node returns the whole tree; Kruskal kept the first edge it met and Prim missed a lighter edge pointing back, both reporting a heavier tree, and Prim followed only outgoing edges.
- **`grafeo.topological_sort`** gives the same order on every run (the lexicographically smallest by node id).
- **GQL statements after `CALL ... YIELD`**: a statement that starts with a procedure call goes on with any clause, `MATCH`, `OPTIONAL MATCH`, `FILTER`, `LET`, `FOR`, `ORDER BY`, another `CALL`, `SET` or `INSERT`, as ISO GQL allows (14.3); only `RETURN` was accepted, and a following `MATCH` was a syntax error.
- **GQL `NEXT` then `CALL`**: a procedure call after `NEXT` kept the earlier statement's columns, grouping the result by them; it now returns only its own columns, and the incoming fields stay in scope.
- **`SKIP` and `LIMIT` after a GQL `CALL`**: `SKIP $n` and `LIMIT $n` in the `RETURN` after a procedure call take effect; they were ignored.
- **`HAVING` and `FINISH` after a GQL `CALL`** are accepted; they were a syntax error.
- **SQL/PGQ `CALL ... LIMIT $n`** takes its limit; it was ignored.
- **Stored procedures** run in builds without the graph algorithms (the `lpg` and `edge` profiles, the CLI): `CREATE PROCEDURE` succeeded there and its `CALL` said the procedure was unknown.
- **A null in a property map** (`MATCH (n {k: NULL})`, also on an edge, in GQL, Cypher and SQL/PGQ) finds nothing, as an equality with null does; it found the elements without the key. A null in a `MERGE` pattern still matches an absent property.
- **A `DATETIME` literal keeps its offset**: `DATETIME '2024-01-01T10:00:00+01:00'` is a ZONED DATETIME at `+01:00` and `Z` is `+00:00`, as the `ZONED DATETIME '...'` deprecation names it; 0.6.1 gave the UTC time without the offset. Without an offset it stays a local datetime.
- **SQL/PGQ `EXPLAIN`** returns the plan; it ran the statement and returned its rows, in Python's `explain_sql` too.
- **`INTERSECT` and `EXCEPT` inside `CALL { }`**: the columns they return are visible after the call, as with `UNION` and `OTHERWISE`; reading them raised "Undefined variable".
- **A `MERGE` after an `OTHERWISE` body in `CALL { }`** uses the node the body returns; it raised "Variable already declared outside the CALL subquery".
- **`YIELD`**: a column a procedure does not have is refused when the call is planned, naming its columns; it failed only after the algorithm had run (4.5 s on 4,000 nodes).
- **WAL segments**: a panic while the WAL started a new segment no longer makes every later checkpoint fail until a reopen (#725).
- **Checkpoints** check free disk space first and fail with a clear error naming the space needed and available, changing nothing; a checkpoint that fails partway gives back the disk space it took (#726).
- **Go and C# bindings**: a database, transaction, graph, stream or point-in-time view could be freed by the garbage collector while a call on it was still running, which could crash the process (for example on the last `Next` of a stream in Go); every native call now keeps its handle alive. In C#, an async call on a database disposed meanwhile throws `ObjectDisposedException`.
- **WASM `importRdf`** is in every build with the RDF store, the `full` package (`@grafeo-db/wasm`) included; it was missing there.
- **Vector search with a filter on a quantized index** could return fewer than `k` results, or none, when the allowed nodes lay far from the query; it now searches among the allowed nodes.
- **Opening and closing without writes leaves the file unchanged**: `close()` checkpoints only when something changed since the last checkpoint, so a database opened only for reads keeps its file byte for byte (its header was rewritten on every close).
- **The C header declares the backup functions**: `grafeo_backup_full`, `grafeo_backup_incremental`, `grafeo_restore_to_epoch` and `grafeo_clear_plan_cache`, exported since earlier releases, are now declared in `grafeo.h`.
- **A crashed query's spill files are removed at open**: the next read-write open deletes the `<file>.spill/query_*` directories a crash left, with the vector cache, before it measures the spill volume.
- **A graph cleared and written back keeps its size**: the slots of deleted rows (edge ends, property values, adjacency offsets) go back once a whole vector of 2,048 rows below the live ones is gone, in a session and across reopens. In 0.6.1 each clear and rewrite of 2,400 nodes and 4,800 edges added about 500 KB within a session.

### Security

- **Queries can be kept from reading local files**: a session without external access refuses `LOAD CSV`, `LOAD DATA`, the CSV load procedures and SPARQL `LOAD` before any file is opened; through a server, give remote sessions none.

### Contributors

- Thanks to [atontini](https://github.com/atontini) for correcting the read-only docs and pinning the lock behind them ([#734](https://github.com/GrafeoDB/grafeo/pull/734), [#735](https://github.com/GrafeoDB/grafeo/pull/735)).

## [0.6.1] - 2026-11-01

Correctness and speed release. Backups and restores survive a crash, stored procedure bodies run as their statements do, SPARQL follows SPARQL 1.1 in `OPTIONAL`, `MINUS`, `BIND` and `FILTER EXISTS`, GQL quantified patterns repeat as ISO GQL defines them, the query timeout stops every query, and dates, times, bytes and NaN keep their type through every binding. Plus a CSV and an RDF file loader, `schema()` with value types, and faster SPARQL lookups, Cypher multi-hop patterns, degree counts and bulk updates by key.

### Changed

Queries and calls that ran in 0.6.0 and now fail or return another type (each fix is under Fixed). Results that change because a wrong answer was fixed are under Fixed only; every one in the differential test corpus is listed, with its reason, in `scripts/difftest/reviewed/0.6.1.txt`.

- **Casts**: `CAST` of text that is no number fails with `22018`, to a `DECIMAL(p, s)` that is too small with `22003`, and a float outside the integer range, an infinity or NaN to an integer with `22003`; they gave null, the largest integer or 0. `toInteger` and `toFloat` of text that is no number still give null.
- **GQL patterns**: a quantified pattern of more than one edge without an upper bound or over 16 repetitions fails, an unbounded walk around a cycle fails at the path budget instead of stopping at 100 hops, and `{3,1}`, `*3..1` or a quantifier both inside and after an edge's brackets is a syntax error.
- **SPARQL**: an undeclared prefix other than `rdf`, `rdfs`, `xsd`, `owl` and `fn`, a variable or quoted triple in `INSERT DATA` or `DELETE DATA`, and `BIND` to a variable in scope are syntax errors; N-Triples, `INSERT DATA` and `batch_insert_rdf` refuse a literal subject or a predicate that is not an IRI.
- **Indexes**: `CREATE INDEX` with a name another index has fails (`IF NOT EXISTS` keeps the existing one). A file with a named vector index cannot be opened by 0.6.0.
- **Transactions**: `SERIALIZABLE` is refused with `GRAFEO-Q004` (it ran as snapshot isolation); `START TRANSACTION`, `COMMIT` and `ROLLBACK` through a transaction object's `execute` fail with `25000`; in C#, `Rollback()` after a commit throws.
- **Files and backups**: a file already open fails with `GRAFEO-S004` (`08000`) and a restore without its manifest, cursor or full backup with `GRAFEO-V001`; an incremental backup into another directory, a snapshot whose catalog does not apply and a parameter nested over 128 levels are refused; `hybrid_search` without an index it can read fails.
- **Calls and config**: a procedure call with an unknown map key or an extra positional argument fails naming the parameters; `TierOverride::ForceDisk` for a section that cannot move to disk is refused by `Config::validate`.
- **Bindings**: Python `node["k"]` and `node.get("k")` return native values. In Go, C# and Dart a DATE, TIME, DURATION or ZONED DATETIME result is a typed value, and in Node.js its tag object (`{ $time: '12:30:00+02:00' }`); they were strings or maps. A C# `DateTimeOffset` parameter is a ZONED DATETIME and a Go `time.Duration` a DURATION.

### WASM: faster (and larger)

- **Built for speed**: queries run about 1.6 times and inserts about 4.8 times as fast as in 0.6.0; `@grafeo-db/wasm-lite` grows from about 940 KB to 1.1 MB gzipped and `@grafeo-db/wasm` from 1.6 to 1.7 MB.
- **The full package uses the lightweight regex engine**, as lite does, about 260 KB smaller; `=~` and SPARQL `REGEX` run about as fast as in 0.6.0.

### Added

- **`schema()` describes the data's shape**: each label and edge type with its properties and their value types, and each edge type with the labels it connects, in Rust and every binding.
- **A native CSV loader**: `load_nodes_csv` and `load_edges_csv` (Python, Rust, sessions) and the `grafeo.load_nodes_csv` and `grafeo.load_edges_csv` procedures load a typed CSV file in one transaction, checking its keys, about 2.7 times as fast as batch inserts. Experimental.
- **Loading RDF files and text**: `load_rdf(path)` and `load_rdf_text(text, format)` in Python and Rust load Turtle or N-Triples into the default or a named graph as one bulk write, about three times as fast as a batch insert in 0.6.0.
- **Query timeouts in Python and Node.js**: `query_timeout` and `execute(..., timeout=)` in Python, `queryTimeout` in Node.js.
- **Errors say what to do in every binding**: Python raises `GrafeoLockedError` for a database open elsewhere, Node.js errors carry `errorCode`, `gqlStatus` and `isRetryable`, WASM errors their GQLSTATUS, and a Node.js `Transaction` rolls back when disposed.
- **SQL/PGQ graph patterns are GQL's**: label expressions, an element's own `WHERE`, quantifiers, `ANY SHORTEST` and `ALL SHORTEST`, path modes and path variables with `PATH_LENGTH`, `NODES` and `EDGES` inside `GRAPH_TABLE`. A shortest path over more than one edge pattern is not supported yet.
- **SPARQL looks triples up from bound terms**: a pattern, an `OPTIONAL`, an alternative path or a `UNION` on a bound subject or object finds its triples through the indexes, a group starts at its most selective pattern, and a property path from bound terms searches from them. LDBC IS1 on RDF runs about 7 times and IS4 about 24 times as fast, IC13 in under a millisecond (it took 6 s), and `?s (v:KNOWS|^v:KNOWS) ?f` from a bound `?s` in about 0.04 ms (it took 80 ms).
- **SPARQL keeps its statistics across small writes**: a query after a write or a load no longer reads the whole store (an `INSERT DATA` and a query: 1.4 ms, was 178 ms), and the RDF store's indexes are keyed by term ids, for 27 to 31% less memory ([#659](https://github.com/GrafeoDB/grafeo/issues/659)).
- **Faster queries**: multi-hop patterns stream (`LIMIT 10` over two hops in under a millisecond and no memory, was 0.4 s and 440 MB), Cypher patterns over several relationships are 2 to 4 times as fast, degree counts read the adjacency (about 3.5 times as fast grouped, 2 to 2.8 times without grouping), property reads, filters and grouping 1.1 to 1.3 times, and a shortest path between two nodes stops sooner (LDBC IC13 about 0.25 ms per pair, was 6.3).

### Deriva

Changes for [Deriva](https://github.com/StevenBtw/deriva), which keeps its graph in an embedded Grafeo database through the Python binding.

- **Bulk updates and reads**: `update_nodes(labels, rows, key="id")` updates existing nodes by key in one call (about 6 ms for 1,500 rows, where the same query took 500 ms; through an index on the key, 0.25 ms for 40 rows), and `get_properties_batch(ids, keys)` reads several properties of many nodes, also in Rust.
- **`grafeo[arrow]`**: the extra that installs pyarrow for `nodes_to_arrow()`, `edges_to_arrow()` and `to_arrow()`.
- **Updates and merges by key without an index join once**: `UNWIND $rows AS r MATCH (n:Method {id: r.id}) SET ...` is about 60 times as fast, and `MERGE` (with `upsert_nodes`) of 1,500 rows takes about 20 ms (it took 5 s).
- **Faster label queries**: grouping by `labels(n)` about 27 times as fast, `count(*)` of a label from the store's count, an `OR` of labels reads only those labels (about 2.5 times), an edge check of one type stops at the first edge (about 200 times on busy nodes), an index lookup looks past label checks (about 45 times), and a lookup by an indexed key on two labels checks both in the lookup.
- **`EXISTS` runs once over the rows it checks**, also inside `OR` and `NOT` (about 3 times as fast), and an `OPTIONAL MATCH` from bound nodes reads only their edges (LDBC IC13 under a millisecond, where it took over 30 s).
- **Whole nodes from Python queries cost less**: about 1.4 times `get_nodes_by_label`, was 1.8 times.

### Fixed

Every query result in the differential test corpus that differs from 0.6.0 is listed, with its reason, in `scripts/difftest/reviewed/0.6.1.txt`.

- **Backups and restores survive a crash** ([#667](https://github.com/GrafeoDB/grafeo/issues/667), [#677](https://github.com/GrafeoDB/grafeo/issues/677)): a restore is on disk before it returns, so commits after it no longer replay onto the old data, and a failed one can be retried; a backup is durable before the log it covers is let go; backups run one at a time; an incremental backup with nothing new succeeds, and a broken chain fails with the new `GRAFEO-S005`.
- **A restore replaces the catalog**, and a restore that fails changes nothing.
- **Transactions** ([#670](https://github.com/GrafeoDB/grafeo/issues/670)): a failed commit ends the transaction in every binding; rolled-back writes no longer block others; a direct call that fails partway leaves nothing; checkpoints and copies keep raw store writes; time travel never sees a commit in progress, and inside a transaction checks the retained history.
- **A write above a join reads the data as the statement started** ([#677](https://github.com/GrafeoDB/grafeo/issues/677)), so it no longer changes a row twice or matches what it just created.
- **Vector and text indexes, searches and edge-list imports follow the selected graph** ([#677](https://github.com/GrafeoDB/grafeo/issues/677)).
- **Migrating a 0.5.x file keeps its indexes**, and compares the new file with the old database before replacing anything.
- **No more aborts**: `PROFILE` of a count over a multi-hop pattern and of a SPARQL `DELETE WHERE` without variables, a SPARQL syntax error that looped until memory ran out, a parameter nested over 128 levels, thousands of conditions on a path or Gremlin branches ([#668](https://github.com/GrafeoDB/grafeo/issues/668)), a two-hop pattern through a node with over 65,536 paths, and values that wrapped around (the largest id, a WAL record over 4 GiB, an RDF ring over 2^32 terms).
- **GQL quantified patterns** ([#678](https://github.com/GrafeoDB/grafeo/issues/678)): a `WHERE` inside holds for each step, a segment of several edges repeats within its bounds, an unbounded walk is no longer cut at 100 hops, `{,2}` starts at 0, and `(n:%)` matches only labeled nodes.
- **`OPTIONAL MATCH` and `EXISTS`**: an `OPTIONAL MATCH` keeps its rows when its `WHERE` holds a subquery, and an `EXISTS` with a condition no longer runs over nodes the query never asked about.
- **Procedures** ([#678](https://github.com/GrafeoDB/grafeo/issues/678)): `OPTIONAL CALL` keeps the row with nulls; a stored procedure returns as many values as it declares, and a `YIELD` in another order picks by name; procedure columns follow the arguments; a body runs with the schema and constraint checks of its statements, `USE GRAPH` with its grant checks, and a limit of 16 nested calls.
- **Expressions**: aggregates inside other expressions and `LET` variables inside lists, maps and `CASE` ([#539](https://github.com/GrafeoDB/grafeo/issues/539)), several `LET` definitions in order, negative list slices, `IS TYPED LIST<NODE>`, `size()` and `toList()` of a vector ([#585](https://github.com/GrafeoDB/grafeo/issues/585)), `all_different` and `same` by value, `Infinity` in text, a float `%` by zero is NaN, and Cypher `sum()` of no values is 0.
- **Numbers**: `toInteger(' 42 ')` is 42 and `toInteger('4.2')` 4, a float to an integer no longer wraps around, and decimal `sum` and `avg` no longer depend on the order of the rows, nor do products and remainders that fit fail ([#669](https://github.com/GrafeoDB/grafeo/issues/669)).
- **Ordering and grouping**: a TIMESTAMP and a ZONED DATETIME of one instant order and group together in GQL and SQL/PGQ, `GROUP BY` without `ORDER BY` gives its groups in first-row order on every run and every database, also when they spill, and aggregates over a chain of edges read the variable they name.
- **Syntax**: GQL `//` comments, non-reserved words and double-quoted names as names, a later `INSERT` creating its new nodes, doubled backticks in Cypher names ([#579](https://github.com/GrafeoDB/grafeo/issues/579)), and compound types in Cypher DDL ([#678](https://github.com/GrafeoDB/grafeo/issues/678)).
- **Cypher and Gremlin**: `shortestPath` from a node to itself is no path, a variable-length relationship whose upper bound is below its lower bound (`*3..1`) matches nothing, as in openCypher, undirected variable-length counts no longer fail on the path budget, and Gremlin `coalesce()` and `optional()` choose a branch per traverser ([#668](https://github.com/GrafeoDB/grafeo/issues/668)).
- **SQL/PGQ**: `NODES(p)` and `EDGES(p)` return nodes and edges ([#678](https://github.com/GrafeoDB/grafeo/issues/678)), `ORDER BY` an outer alias, parameters named after keywords, and `LIMIT $n` and `OFFSET $n`, with errors that name their clause.
- **A subquery that returns an edge in one part and a node in another** returns each as what it is.
- **The query timeout stops every query**, also sorts, aggregates, joins and large `UNWIND`s; `range()` near the largest integer stops at its end.
- **Vector search**: the most similar rows above a threshold come first, a similarity filter gives the same rows with and without the index, embeddings written as lists are indexed ([#587](https://github.com/GrafeoDB/grafeo/issues/587)), and typed arrays are vectors in Node.js and WASM ([#586](https://github.com/GrafeoDB/grafeo/issues/586)).
- **Indexes** ([#678](https://github.com/GrafeoDB/grafeo/issues/678)): a name stands for one index, vector indexes keep their name, a text index drops as itself, names with a colon no longer collide, a multi-property index drops whole, `CREATE VECTOR INDEX` takes `IF NOT EXISTS`, and `SHOW INDEXES` and `list_indexes()` also list the indexes made through the API.
- **Graph types**: a node type takes every occurrence's properties, a graph typed by another schema's type is checked against it, `DROP GRAPH` forgets its type, `LIKE` an untyped graph is the open type, and `SHOW NODE TYPES` writes DDL.
- **Introspection**: `schema()` and `db.labels()` list only what is in use, stored procedure errors say "Procedure", and EXPLAIN and PROFILE show the whole plan as it runs, with each operator's numbers on its own line, also with subqueries and index pushdowns.
- **SPARQL 1.1** ([#701](https://github.com/GrafeoDB/grafeo/issues/701), [#702](https://github.com/GrafeoDB/grafeo/issues/702), [#703](https://github.com/GrafeoDB/grafeo/issues/703)): a `FILTER` inside `OPTIONAL` reads the whole solution, a group that opens with `OPTIONAL` or `MINUS` starts from one empty solution, `FILTER EXISTS` and `NOT EXISTS` only filter, `BIND` to a variable in scope is refused, an unbound variable joins with what follows, and `GRAPH ?g` over a pattern without `?g` gives a row per named graph.
- **SPARQL `DELETE WHERE` deletes only what a match of its whole pattern holds**: without a match it no longer deletes its triples without variables, and every triple of a match goes, not only the first.
- **SPARQL syntax**: the standard prefixes are predefined, `[]` is a blank node, `VALUES` after the query and `ORDER BY` a function call parse, `EXPLAIN`, `EXPLAIN ANALYZE` and `PROFILE` work after the prologue, IRIs with `\u` escapes match, alternative paths with an inverse branch run, `xsd:float` stays a float, and `LOAD` says it is not supported. N-Triples and Turtle read a dot right after a blank node or language tag and `\u`, `\U`, `\b` and `\f` escapes.
- **Durations with a negative fraction of a second**: `DURATION 'PT-1.5S'` is minus one and a half seconds (it read as -0.5 s), and a duration of mixed signs is written `P1MT-1.5S` (it was `P1MT-1.-5S`) and reads back in every binding; a duration part past 64 bits or a signed time offset (`12:00+-1:00`) is refused instead of wrapping around.
- **Dates, times and durations keep their GQL type** both ways in Go, C#, Dart and Node.js: Go `time.Time` and the new `grafeo.Date`, `Time` and `Duration`; C# microseconds, `DateOnly`, `TimeOnly`, `DateTimeOffset`, and the new `GrafeoTime` and `GrafeoDuration`; Dart's new `GrafeoDate`, `GrafeoTime`, `GrafeoDuration` and `GrafeoZonedDateTime`; Node.js the tag objects.
- **Bytes, NaN and infinities** travel as `$bytes` and `$float` tags in the C, Go, C# and Dart bindings and arrive as native values; Go decodes tags in nodes, edges, streams and AsOf reads, and its streams give numbers as `json.Number`.
- **Parquet**: `LOAD DATA FORMAT PARQUET` reads DATE, TIMESTAMP, TIME and DECIMAL columns as their types, the Python wheel loads Parquet (uncompressed or Snappy), and another codec is named in the error.
- **Bindings**: Node.js ES module imports name every export, Go frees finished transactions, Dart `rollback()` after a failed commit does nothing, and WASM has `detachDeleteNode` ([#678](https://github.com/GrafeoDB/grafeo/issues/678)).
- **Data**: decimal weights in graph algorithms ([#678](https://github.com/GrafeoDB/grafeo/issues/678)) and CSV imports with quoted line breaks ([#678](https://github.com/GrafeoDB/grafeo/issues/678)).
- **Smaller fixes**: a write conflict says so once; a procedure argument that fails keeps its GQLSTATUS; a damaged incremental backup is `GRAFEO-S002`; `PreparedCommit::commit` returns its own epoch; CDC events of named-graph triples name the graph; `list_graphs` is sorted; a JSON parameter with a tag beside other keys is a map; builds with `triple-store` alone compile.
- **Docs**: SPARQL reads in a transaction are not yet snapshot isolated ([#718](https://github.com/GrafeoDB/grafeo/issues/718), planned for 0.6.2).

### Deprecated

- **`GrafeoDB::store()`**: its writes skip the write-ahead log, transactions and change capture. Write through a session or the direct API, and read through `snapshot()`.
- **The `async-storage` feature**, with `GrafeoDB::async_wal_checkpoint` and `async_write_snapshot`, which only wrapped a blocking call: call `wal_checkpoint()` from `tokio::task::spawn_blocking`. From 0.7.0 the `enterprise` profile is metrics and tracing.
- **`Config::with_threads`, `with_query_logging`, `with_schema_constraints`, `without_schema_constraints`** and their getters, which never had an effect.
- **`RdfStore::copy_graph`**: use SPARQL `COPY` in a session, which is logged.
- **`CatalogError::InvalidCheck`**: nothing returns it; CHECK constraints come back later as DDL.

All are removed in 0.7.0.

### Contributors

- Thanks to [teipsum](https://github.com/teipsum) for reporting the SPARQL `OPTIONAL`, `MINUS` and `BIND` bugs ([#701](https://github.com/GrafeoDB/grafeo/issues/701), [#702](https://github.com/GrafeoDB/grafeo/issues/702), [#703](https://github.com/GrafeoDB/grafeo/issues/703)), each with its measurements and the section of the spec.
- Thanks to [temporaryfix](https://github.com/temporaryfix) for decimal weights in the graph algorithms ([#681](https://github.com/GrafeoDB/grafeo/pull/681)), the test of a failed RDF commit ([#683](https://github.com/GrafeoDB/grafeo/pull/683)), the refusal of an incremental backup with a gap ([#684](https://github.com/GrafeoDB/grafeo/pull/684)), crash-safe backups ([#685](https://github.com/GrafeoDB/grafeo/pull/685)) and restores ([#687](https://github.com/GrafeoDB/grafeo/pull/687), [#689](https://github.com/GrafeoDB/grafeo/pull/689)), backups that run one at a time ([#690](https://github.com/GrafeoDB/grafeo/pull/690)), time-travel reads that never see a commit in progress ([#686](https://github.com/GrafeoDB/grafeo/pull/686)), claims released after a rollback ([#693](https://github.com/GrafeoDB/grafeo/pull/693)) and time travel inside a transaction that checks retained history ([#695](https://github.com/GrafeoDB/grafeo/pull/695)), CSV fields with line breaks ([#692](https://github.com/GrafeoDB/grafeo/pull/692)), aggregates inside other expressions ([#682](https://github.com/GrafeoDB/grafeo/pull/682)), `OPTIONAL MATCH` patterns that read the rows before them ([#698](https://github.com/GrafeoDB/grafeo/pull/698)), `OPTIONAL CALL` of a procedure ([#699](https://github.com/GrafeoDB/grafeo/pull/699)), stored procedure results that fit their columns ([#700](https://github.com/GrafeoDB/grafeo/pull/700)), index lists with the indexes made through the API ([#704](https://github.com/GrafeoDB/grafeo/pull/704)), decimal products and remainders that fit ([#691](https://github.com/GrafeoDB/grafeo/pull/691)), test fixtures that build with any feature set ([#694](https://github.com/GrafeoDB/grafeo/pull/694)), direct calls that leave nothing when they fail, with raw store writes that checkpoints keep ([#696](https://github.com/GrafeoDB/grafeo/pull/696)), SQL/PGQ path nodes and edges ([#705](https://github.com/GrafeoDB/grafeo/pull/705)), compound types in Cypher type DDL ([#706](https://github.com/GrafeoDB/grafeo/pull/706)), and `detachDeleteNode` in WASM ([#708](https://github.com/GrafeoDB/grafeo/pull/708)).

## [0.6.0] - 2026-10-23

Storage release: a new single-file format on a new storage engine, with online checkpoints and backups, snapshot isolation on every read path and time travel over a retained history. Plus exact decimals, a store contract for backends of your own, binding parity across C, Go, C#, Dart, Node.js and WASM, and a large round of correctness fixes in GQL, Cypher, SQL/PGQ and SPARQL.

0.6.0-beta.1 (2026-10-11) was a preview of this release; this section covers everything since 0.5.44.

**Breaking release.** As a minor release before 1.0, 0.6.0 breaks things (see [Versioning](https://grafeo.dev/versioning/)). Before you upgrade:

- **Database files are migrated on first open**: the first read-write open converts a 0.5.x database to the new format and keeps the old files as `.pre-0.6`. 0.5.x cannot open the result, so stop every 0.5.x process first; 0.7.0 will not read 0.5.x files. Backups and snapshots have new versions: take a full backup after the upgrade.
- **Minimum Rust version 1.99.0** (was 1.91.1).
- **Some query results change**: a GQL or SQL/PGQ number with a point is an exact decimal, overflow and division by zero are errors, GQL sorts nulls last, SPARQL returns RDF terms, and some statements that gave a wrong answer now fail. See the Breaking entries under Changed, and Result changes.
- **Rust API**: a new store contract (`ReadView`, `GraphBackend`, `Snapshot`, the row-group store in place of `LpgStore`), direct reads that return `Result`, and `#[non_exhaustive]` configuration and result types.
- **Bindings**: a read that fails is an error, never an empty answer; some C, Go, C#, Dart and Python signatures change, and Python RDF terms no longer equal plain strings.
- **CLI**: standard output holds only results, and `--quiet` hides only status lines.
- **Deprecations**: what 0.6.0 replaces is deprecated and removed in 0.7.0 (see Deprecated).

[Upgrading to 0.6](https://grafeo.dev/upgrading/0.6/) lists every breaking change and what to change.

### Added

- **Time travel**: a database can keep its history for a retention window (`Config::with_history_retention`: `HistoryRetention::Duration(..)` or `Forever`; off by default and free when off), stored in the file and kept through checkpoints, crashes and reopens. `GrafeoDB::as_of(point)` gives a read-only `AsOfView` as of an epoch, a time, a GQL `ZONED DATETIME` or `TimePoint::ago(duration)`, with `execute_as_of` and `epoch_as_of`; a point older than the retained history fails with "history before ... is not retained". Python, Node.js, WASM, C, C#, Go and Dart set the retention at open and have `as_of`, `execute_as_of` and `epoch_as_of`; a point is never guessed from a bare number (Python: an `int` epoch, an aware `datetime` or a `timedelta`; Node.js and WASM: a `bigint`, a `Date` or `{ ago: milliseconds }`; C: `GRAFEO_POINT_*`; C#, Go and Dart: `TimePoint`).
- **Exact decimals** ([#610](https://github.com/GrafeoDB/grafeo/issues/610)): up to 38 digits with their scale (`1.50`), exact in arithmetic, comparison, grouping and aggregates. GQL `CAST(x AS DECIMAL(10, 2))` and `DEC`, `toDecimal(x[, precision, scale])` in GQL, Cypher and SQL/PGQ, `DECIMAL(p, s)` property types in type DDL, and SQL/PGQ `CAST(x AS type)` for every SQL type it knows, with `DECIMAL`, `NUMERIC`, `DATE` and `TIME` columns in `CREATE PROPERTY GRAPH`. Python reads and writes `decimal.Decimal`, Node.js and WASM `{"$decimal": "1.50"}`, C#, Dart and Go a decimal type of their own, and the Arrow export `Decimal128`.
- **Backends of your own** ([#416](https://github.com/GrafeoDB/grafeo/issues/416)): `GrafeoDB::with_store(backend, Config::persistent(path))` runs the database's transactions in a `GraphBackend` of your own, with rollbacks, savepoints and change data capture, and is durable through its own WAL, `<path>.wal`, replayed after a crash from the epoch the backend reports durable. `grafeo::store` holds the contract, and the `conformance` feature publishes the test suite the built-in store passes (`conformance_suite!(MyStore, make, GAPS)`); the `grafeo` crate's tests hold a complete example backend. Implementing the contract is experimental through 0.6.x.
- **API stability levels and an upgrade guide** ([#493](https://github.com/GrafeoDB/grafeo/issues/493)): every public API is Stable unless its documentation marks it `# Stability: Experimental`, in Rust and in the binding docs that wrap it; [API Stability](https://grafeo.dev/stability/) lists them and CI keeps both in step. [Upgrading to 0.6](https://grafeo.dev/upgrading/0.6/) lists every breaking change from 0.5.x.
- **The GQLSTATUS of every error** ([#639](https://github.com/GrafeoDB/grafeo/issues/639), [#643](https://github.com/GrafeoDB/grafeo/issues/643)): Python `GrafeoError.gql_status`, Node.js and WASM `gqlStatus` (TypeScript `GrafeoError`), C `grafeo_last_error_gql_status()`, Go's new `*grafeo.Error` (still matching `ErrDatabase`), C# `GrafeoException.GqlStatus` and Dart `GrafeoException.gqlStatus` give the ISO GQL status (`22003`, `22012`, `42001`, ...) next to the Grafeo code. The Node.js package's entry module is now `grafeo.js` (types `grafeo.d.ts`).
- **New error codes**: `GRAFEO-S002` for a damaged file or WAL, naming the file and offset (Python `GrafeoCorruptionError`, Rust `Error::Corruption`, which replaces `StorageError::Corruption`); `GRAFEO-T008` after a commit that panicked midway, until the database is reopened ([#412](https://github.com/GrafeoDB/grafeo/issues/412)); `GRAFEO-T009` and `GRAFEO-T010` for a commit whose WAL write failed (see Fixed); and `GRAFEO-Q004` for what the build or database cannot run.
- **GQL `USE g <statement>`** ([grafeo-web#55](https://github.com/GrafeoDB/grafeo-web/issues/55)): a query or write after `USE [GRAPH] g` runs on graph g, in a transaction or outside, and leaves the session's graph as it is; each operand of a `UNION` or `NEXT` chain may repeat it.
- **Query language additions**: GQL `=~` regular expression match (a Grafeo extension, see [Conformance](https://grafeo.dev/user-guide/gql/conformance/#operators)); GQL `GROUP BY` on a `RETURN` alias, with items computed from the keys; Cypher `RETURN *, r.years AS y`; Gremlin anonymous traversals `__.` ([#631](https://github.com/GrafeoDB/grafeo/pull/631)); SQL/PGQ `DROP PROPERTY GRAPH`; and the numbers `.5`, `5.` and `1_000`.
- **Binding parity** ([#441](https://github.com/GrafeoDB/grafeo/issues/441)): C gets node and edge batches with properties, batch vector search, write counters, change history, upserts with their summary and graph handles (`grafeo_graph(db, name)`), and Go, C# and Dart wrap all of it. Node.js gets graph handles (`db.graph(name)`). WASM gets write `counters`, batch vector search and, in the `lpg` and `full` builds, node and edge batches, upserts and `db.graph(name)`; `executeRawWithParams` and `executeRawWithLanguageAndParams` ([#574](https://github.com/GrafeoDB/grafeo/issues/574)); and `executionTimeMs` on raw results.
- **A node's edges without a query** ([#402](https://github.com/GrafeoDB/grafeo/issues/402)): `get_node_edges(node, direction, edge_types)` returns `(neighbor, edge)` pairs, in Rust, Python, Node.js, C (typed id arrays), Go, C#, Dart and every WASM build. **`detach_delete_node(id)`** ([#465](https://github.com/GrafeoDB/grafeo/issues/465)) removes a node and its edges as one change in every binding; change data capture marks each removed edge with `deleted_with`.
- **Automatic checkpoints by WAL size and interval** ([#426](https://github.com/GrafeoDB/grafeo/issues/426)): `set_checkpoint_triggers` (Rust, Python, Node.js, C, Go, C#, Dart) and `Config::with_checkpoint_wal_size`, off by default. `checkpoint_status()` reports the triggers, the last checkpoint and failed automatic checkpoints with the last error; a failure is logged and retried.
- **Query metadata** ([#461](https://github.com/GrafeoDB/grafeo/issues/461), [#464](https://github.com/GrafeoDB/grafeo/issues/464)): `PROFILE` results hold the operator tree as data (`QueryResult::profile`, `result.profile`, WASM `profile`; experimental), and `PROFILE` names an operator a fast path absorbed instead of listing it with 0 rows. `rows_scanned` now counts the rows read from storage, and every query, in every language, reports `execution_time_ms`. `QueryResult::kind` (`grafeo::ResultKind`) says whether a result holds rows, a boolean (SPARQL ASK) or a graph (CONSTRUCT). `EXPLAIN` names the index a MERGE uses ([#288](https://github.com/GrafeoDB/grafeo/issues/288)).
- **Graph algorithms on projections and named graphs** ([#566](https://github.com/GrafeoDB/grafeo/issues/566)): `projection=` in `db.algorithms`, a `projection` argument for algorithm procedures, and `db.graph(name).algorithms`. Undirected PageRank (`directed=False`, `{directed: false}`), and `key=` to key per-node results by a node property, which also makes PageRank, Louvain and label propagation independent of load order (see [Determinism](https://grafeo.dev/algorithms/#determinism)).
- **Search filters and text index options** ([#397](https://github.com/GrafeoDB/grafeo/issues/397), [#351](https://github.com/GrafeoDB/grafeo/issues/351)): `hybrid_search` and `text_search` take the property filters of `vector_search`, applied before fusion so a scoped search returns up to `k` results. A text index takes BM25 `k1` and `b`, a tokenizer (`simple`, `standard`, `cjk_bigram`) and stop words, through every binding and `CREATE INDEX ... USING TEXT {...}`, kept with the index.
- **`ZONED DATETIME`, `LOCAL DATETIME` and typed lists as property types** ([#569](https://github.com/GrafeoDB/grafeo/issues/569)), in every form of type DDL, checked on write and kept after a reopen.
- **Rust API additions**: `Session::statement_writes` (whether a statement writes, without running it), `grafeo::import::import_nodes` (CSV or JSON Lines, behind the Python, Node.js and CLI imports), `GrafeoDB::set_stored_config`, `Config` getters for every setting and the builders `with_wal()`, `without_wal()`, `without_schema_constraints()`, `with_cdc_retention()`, `with_encryption()` and `with_wal_salvage()`. The `grafeo` crate exports `StorageFormat` and `CdcRetentionConfig`, and its new `encryption` feature `EncryptionConfig`, `KeyChain`, `PasswordKeyProvider` and `restore_to_epoch_with` for encrypted backups. The first two calls are experimental.
- **C library release archives with every feature** ([#636](https://github.com/GrafeoDB/grafeo/issues/636)): `grafeo-c-<tag>-<target>-default` and `-all` archives with the library, `grafeo.h` and a `FEATURES.txt`; `all` exports every query language. The `grafeo-<tag>-<target>` archives hold `grafeo.h` too, and `checksums.txt` lists every archive.
- **Python 3.15** is tested and listed as supported; the existing wheels install on it.

### Changed

- **Breaking: a new single-file format, migrated on first open** ([#555](https://github.com/GrafeoDB/grafeo/issues/555)): every database is one file, whatever its extension, with its WAL in `<path>.wal` while it is open. The first read-write open of a 0.5.x `.grafeo` file migrates it and keeps it as `<file>.pre-0.6` (WAL `<file>.pre-0.6.wal`); a 0.5.x WAL directory becomes a file at the same path, with its indexes ([#401](https://github.com/GrafeoDB/grafeo/issues/401)), and is kept as `<path>.pre-0.6/`. Read-only opens leave a 0.5.x database as it is. A migrated vector index gets the default parameters (cosine distance), with a warning: create it again if it used others. Properties 0.5.x stored as null, counter values among them, are gone after the migration. The directory must be writable, and builds without the `wal` feature refuse a 0.5.x database whose WAL holds changes. Opening a directory that is not a 0.5.x database fails, an empty one included, and `save()` fails on an existing path. See [Upgrading from 0.5](https://grafeo.dev/user-guide/persistence/persistent/#upgrading-from-05).
- **A new storage engine**: the graphs live in a row-group store ([#432](https://github.com/GrafeoDB/grafeo/issues/432)), written in chunks of at most 65,536 rows and 1 MiB ([#555](https://github.com/GrafeoDB/grafeo/issues/555)), so checkpoints and opens never hold a whole section in memory (see [Memory](https://grafeo.dev/architecture/storage/container-format/#memory)) and a node can have any number of labels. The catalog is stored as typed records ([#517](https://github.com/GrafeoDB/grafeo/issues/517)), the WAL is a chain of checksummed segments (encrypted per segment for an encrypted database), RDF triples are stored as term ids, and a file records its format revision, which a build that does not know it refuses. Vector and text indexes are built from the data when a database opens, so an open with large indexes takes longer.
- **Upgrading from 0.6.0-beta.1**: a beta WAL that still holds commits is replayed and checkpointed on the first read-write open. A beta file with RDF triples is rewritten to the term-id format and the old file and WAL are kept as `<path>.pre-0.6.0` (the beta cannot open the rewritten file; a read-only open reads it as it is). Beta snapshots and incremental backups still restore.
- **A database file keeps the configuration it was created with** ([#551](https://github.com/GrafeoDB/grafeo/issues/551)): the graph model, backward edges, schema constraints, WAL and sync mode, memory limit, tier overrides and an in-directory spill path apply to every open that does not set them. The graph model and backward edges are fixed at creation: an open that sets another value fails. Change the stored values with `GrafeoDB::set_stored_config`.
- **Checkpoints no longer hold writers off, and write only what changed** ([#430](https://github.com/GrafeoDB/grafeo/issues/430), [#449](https://github.com/GrafeoDB/grafeo/issues/449)): commits wait only while a checkpoint takes its snapshot and writes the catalog and RDF data, and it writes only the changed chunks of the graph (after one value set in 70,000 nodes, two chunks).
- **Backups and snapshots**: `backup_full()` runs online from a snapshot, without a checkpoint first ([#362](https://github.com/GrafeoDB/grafeo/issues/362)), and so do `save()`, `to_memory()` and `export_snapshot()`; `save()` and `backup_full()` write to `<target>.partial` and rename it when complete. Incremental backups copy WAL segments (backup file version 2): take a full backup after the upgrade. Breaking: the backup manifest and cursor are JSON, which 0.5.x cannot read. Snapshots are version 5 and keep the whole catalog (constraint and index names, index options, graph types, schemas, procedures) ([#551](https://github.com/GrafeoDB/grafeo/issues/551)); version 4 snapshots still import.
- **Breaking (Rust): `compact()` returns a `CompactReport`** and no longer builds a separate store: it checkpoints a persistent database, drops the versions no reader needs and encodes the property columns in memory, which reads keep using without decoding. Transactions, indexes and named graphs work the same before and after it, and it no longer needs the `compact-store` feature. `layered_store()`, `compact_tiered()`, the `compact_tiered` module and `admin::CompactionStats` are removed. A database compacted by 0.5.44 or older opens with its compacted data folded in (see [Compact Store](https://grafeo.dev/user-guide/compact-store/)).
- **Commits are pipelined**: commits of several sessions that wait for the disk in `Sync` mode share one sync, and a transaction that starts while another commit is in progress reads the last published commit instead of waiting; a write to what that commit wrote fails with the retryable `GRAFEO-T001`. Change data capture timestamps events in commit order.
- **Writes outside a transaction are transactions of their own** ([#536](https://github.com/GrafeoDB/grafeo/issues/536)): every write statement, direct call and batch call with no transaction open commits on its own and leaves nothing when it fails, also with auto-commit off; one made while a transaction is open runs beside it and conflicts (`GRAFEO-T001`) with what that transaction changed first. `DROP GRAPH` and the SPARQL `CLEAR`, `DROP`, `COPY`, `MOVE` and `ADD` fail with `GRAFEO-T001` while an open transaction has changes in the graph. The planner's statistics count committed data only.
- **Reads of an earlier epoch read the retained history**: `execute_at_epoch`, `execute_as_of`, `Session::set_viewing_epoch` and the `*_at_epoch` reads see the values, labels, nodes and edges of then, in every build, and fail for an epoch older than what the database keeps (without a retention window, any epoch before the last write). Breaking (Rust, Python): `get_node_at_epoch`, `get_edge_at_epoch` and `get_node_property_at_epoch` return a `Result`, `Ok(None)` for absent and an error (Python `GrafeoError`) for an epoch not retained.
- **Breaking: a GQL or SQL/PGQ number with a point is an exact decimal** ([#610](https://github.com/GrafeoDB/grafeo/issues/610)): `0.1 + 0.2 = 0.3` holds and `1.50` keeps its digits. `1.5e0` and the suffixes `F` and `D` make a float, `M` a decimal. Decimal with integer gives a decimal, with float a float; `sqrt`, `sin` and the other float functions return a float. Write `1.0e0 / 0.0e0` for an infinity. Cypher `1.5` stays a float.
- **Breaking: integer and decimal overflow and division by zero fail the query** ([#639](https://github.com/GrafeoDB/grafeo/issues/639)): in GQL, Cypher and SQL/PGQ they fail with GQLSTATUS `22003` or `22012` (code `GRAFEO-Q006`), where they gave null; a sum adds in 128 bits and fails only when the final value does not fit. Float operations keep their IEEE results, null stays null, and `AND` and `OR` skip their right side when the left decides, so `WHERE n.v <> 0 AND 10 / n.v > 1` is safe.
- **Breaking: SPARQL numbers follow the XPath type promotion of SPARQL 1.1** ([#610](https://github.com/GrafeoDB/grafeo/issues/610)): `1.5` is an exact decimal, `5 / 2` is `2.5` (it was `2`), and integer arithmetic past 64 bits goes on as decimals. Computed numbers are literals in canonical form, the XPath casts (`xsd:decimal(...)`, `xsd:integer` and the others) now convert, and comparisons with NaN are false.
- **Breaking: SPARQL results hold RDF terms** ([#464](https://github.com/GrafeoDB/grafeo/issues/464)): each IRI, blank node and literal comes back as the exact term with its lexical form, language tag and datatype, where it was a string or a number (Rust `Value::RdfTerm`; Python `grafeo.IRI`, `Literal` and `BlankNode`, subclasses of `str`; RDF/JS terms in Node.js and WASM; `RdfTerm` in C#, Go and Dart; a `$term` tag in the C library's JSON). ASK gives one boolean. GraphQL over RDF still gives plain values, and the Arrow, pandas and polars exports give a literal of a known XSD type as its native value. Breaking (Python): the term classes compare and hash as RDF terms, as rdflib's do, so `IRI("http://example.org/a") != "http://example.org/a"`; compare with `str(term)`.
- **Breaking: new limits and refusals**: a GQL `WHERE` or `FILTER` right after `INSERT`, `CREATE`, `MERGE` or `DELETE` is an error (it filtered before the write); a statement nests at most 64 levels and its plan at most 128 ([#573](https://github.com/GrafeoDB/grafeo/issues/573)), where long `AND`, `OR` and `UNION` chains and `INSERT` lists do not count; type DDL refuses a property type Grafeo does not support (`INT32`, a typo), which declared `ANY`; property values nest at most 128 levels (a 0.5.x database that holds a deeper one fails to migrate: change it with 0.5.x first); and `SESSION SET TIME ZONE` takes a UTC offset only (`'+01:00'`, `'Z'`), failing with 22009 for a named zone, which was stored and never used. Rust `Session::set_time_zone` returns a `Result`.
- **Breaking: GQL sorts nulls last by default** ([#571](https://github.com/GrafeoDB/grafeo/issues/571)), ascending and descending; Cypher keeps the openCypher order.
- **Error codes say what kind of mistake it is** ([#588](https://github.com/GrafeoDB/grafeo/issues/588)): a mistake in the query text is `GRAFEO-Q002`, what the build or database cannot run `GRAFEO-Q004`, a value or name a call gives that does not fit `GRAFEO-V001`, a statement that fails on its data `GRAFEO-Q006`, a direct write to a missing node or edge `GRAFEO-V002` or `GRAFEO-V003`, and `GRAFEO-X001` now means a bug in Grafeo. Every query error message starts with its code. `QueryResult::gql_status` is `00001` for a statement without a result.
- **Faster planning around indexes and labels** ([#456](https://github.com/GrafeoDB/grafeo/issues/456), [#457](https://github.com/GrafeoDB/grafeo/issues/457), [#455](https://github.com/GrafeoDB/grafeo/issues/455), [#540](https://github.com/GrafeoDB/grafeo/issues/540), [#546](https://github.com/GrafeoDB/grafeo/issues/546), [#463](https://github.com/GrafeoDB/grafeo/issues/463)): an indexed `IN` inside an `AND` chain uses the index, a label in `WHERE` (or an `OR` of labels) scans only that label, a multi-label pattern scans its smallest label, a later `MATCH` joined by property values uses a hash join (300 files and 3,000 type definitions: 303 ms to 3 ms), function calls resolve once per query, `schema()` counts labels without building nodes, and `DISTINCT` over a variable-length pattern finds each reached node once. Edge upserts pinned by `id()`, `WHERE id(tgt) IN $ids` on an edge target and a `WHERE` after `OPTIONAL MATCH ... WITH` no longer scan every node. `EXPLAIN` shows what is used.
- **Faster execution**: a repeated statement without parameters skips parsing, a statement with parameters is planned once and refilled per call (as prepared statements are), filters and projections read only the property they need (2.5 to 3 times faster than 0.5.44 over many rows), label scans check 64 rows' visibility at once, edge reads skip the other end, SPARQL joins, `DISTINCT` and `CONSTRUCT` run on term ids (20 to 66% faster), conditions on variable-length edges prune the search as it walks, and a file database no longer creates a spill directory per statement ([#565](https://github.com/GrafeoDB/grafeo/issues/565)).
- **Direct single writes are slower than in 0.5.44**: `create_node`, `set_node_property` and `create_edge` take about 0.1 to 0.2 microseconds more per call, as each commits like a transaction. Batch calls and upserts commit once and are the fast path.
- **Breaking (Rust): the store contract** ([#416](https://github.com/GrafeoDB/grafeo/issues/416), [#432](https://github.com/GrafeoDB/grafeo/issues/432)): `GrafeoDB::store()` returns the row-group store (`Result<Arc<RowGroupStore>>`, experimental, the unsupported error on a backend of your own), and `LpgStore`, `LpgStoreSection`, `PropertyStorage`, `NodeRecord`, `EdgeRecord`, `GraphStoreMut`, `ExternalTarget`, `UndoSupport`, `WriteTarget` and `graph_store_mut()` are removed: write through sessions or the direct API. `GraphStore` has one family of reads, each taking a `ReadView` and returning a `Result` (`GraphStoreSearch` is merged in), and graph algorithms take a store and a view. `GrafeoDB::with_store` takes an `Arc<dyn GraphBackend>`. `snapshot()`, `GraphHandle::snapshot()`, `AsOfView::snapshot()` and `projection(name)` give a pinned `Snapshot`, replacing `graph_store()` and `selected_graph_store()`, and algorithms read through one. `iter_nodes()` and `iter_edges()` return a `Result`. The upgrade guide has before and after tables.
- **Breaking (Rust and every binding): a read the store cannot do is an error, never an absent answer** ([#416](https://github.com/GrafeoDB/grafeo/issues/416)): the direct reads, counts and reports of `GrafeoDB`, `Session` and `AsOfView` (`get_node`, `node_count`, `info`, `schema`, `validate` and the rest) return a `Result`, a direct read of a dropped graph fails, and a store without history answers history reads with the unsupported error. Python raises `GrafeoError`, Node.js and WASM throw. C: `grafeo_node_count` and `grafeo_edge_count` write to a new `size_t*`, `grafeo_get_node_labels` and `grafeo_as_of_get_node_property` to a new `char**`, the `get_node` and `get_edge` calls return `GRAFEO_OK` with NULL for an absent one, and `grafeo_info` returns NULL with the error. Go: `NodeCount()` and `EdgeCount()` return `(int, error)` and an absent node or edge is `ErrNotFound`. C# `NodeCount` and `EdgeCount` throw on a failed read and `GrafeoGraph.GetNode` and `GetEdge` return null; Dart `getNode`, `getEdge` and `getNodeLabels` return null for an absent one.
- **Breaking (Rust): other API changes**: `grafeo::Error` is 32 bytes with boxed payloads (build variants with `Error::from` or `Error::type_mismatch`); `Config` and the option and result types are `#[non_exhaustive]` (build them with their constructors and `with_*` methods, name fields in patterns with `..`); `drop_graph`, `create_property_index`, the index drops, `batch_insert_rdf` and `create_projection` return `Result` (in C the drop and projection calls return -1, the projection calls as `int32_t`); `hybrid_search` and `text_search` take `filters` (pass `None`); `GrafeoDB::wal()` and `GrafeoDB::file_manager()` return the new WAL writer and file manager; and `Config::wal_flush_interval_ms`, `GrafeoDB::adaptive_config()`, `admin::DumpMetadata` and the Block-STM metrics (`block_stm_*`, also on grafeo-server's `/metrics`) are removed.
- **Rust implementation crates**: `QueryProcessor::with_graph` and `TransactionState::Committing` are new, `QueryError::semantic` and `QueryError::unsupported` build errors and `Error` is `Clone`, `Term::from_ntriples` returns `Result<Term, TermParseError>`, the engine's `wal` feature enables `grafeo-file`, and the deprecated `TieredStore` trait is removed.
- **Breaking (bindings)**: Python `db.algorithms.kcore()` returns `{"core_numbers": {...}, "max_core": n}` ([#563](https://github.com/GrafeoDB/grafeo/issues/563)); Go `DropVectorIndex` returns `(bool, error)`; and the Arrow export (Python `to_arrow()`, `nodes_df()` and the polars calls, Node.js `toArrowIpc()`, the CLI's Arrow dump) keeps lists as lists, maps as structs and durations as structs of `months`, `days` and `nanos`, where they were text.
- **Breaking (CLI): standard output holds only results**: progress and status lines go to standard error and `--quiet` hides only those, so `-q` no longer hides query rows. With `--format json` every command prints JSON. The commands that only read (`info`, `stats`, `schema`, `validate`, `data dump`, `index list`, `index stats`, `wal status`, a query that does not write) open the database read-only, so they no longer migrate a 0.5.x file.
- **Python: long-running calls release the GIL**: queries, commits, algorithms, searches, batch writes, imports, exports, backups, checkpoints and `close()` let other threads run, so several threads can query one database. A `commit()` or `rollback()` while another thread runs a query of the same transaction raises `RuntimeError`.
- **`embed`: ONNX Runtime bindings 2.0.0-rc.14**: Grafeo builds the process's one ONNX Runtime environment when it loads its first model; an application that builds its own first cannot load Grafeo embedding models in that process.
- **Dependencies**: `rustls-webpki` 0.103.16 and `webpki-root-certs` 1.0.10 for RUSTSEC-2026-0382 and RUSTSEC-2026-0383 (reached only by the model download of the opt-in `embed` feature), `crc32fast` 1.5.3, `unicode-normalization` 0.1.26, and the Python bindings on PyO3 0.30 (no API change).

### Deprecated

All of these are removed in 0.7.0.

- **Cargo features that enable nothing**: `temporal` (history is the retention setting, in every build, and the calls it gated are always there), `compact-store` (every build that opens files reads a compacted 0.5.x database), `temporal` and `tiered-storage` of `grafeo-core` and `grafeo-common`, and `lpg` of `grafeo-core`, `grafeo-adapters`, `grafeo-engine` and `grafeo-cli` (every build has the property graph store; the `lpg` profile of the `grafeo` crate and the bindings stays). Python's `grafeo.features()` no longer lists them.
- **Rust: the public fields of `Config`**: read a setting with its getter and set it with its builder; a field written directly does not count as set, so a database file's stored value wins over it.
- **Rust: `Session::set_auto_commit` and `Session::auto_commit`** ([#536](https://github.com/GrafeoDB/grafeo/issues/536)): a write outside a transaction always commits on its own; group writes with `begin_transaction`.
- **Single-file and adaptive leftovers**: `StorageFormat::SingleFile` and `WalDirectory`, the C, Go and Dart `grafeo_open_single_file`, `OpenSingleFile` and `GrafeoDB.openSingleFile` (use the plain open), and `Config::adaptive`, `with_adaptive`, `without_adaptive` and `AdaptiveConfig`, which never had an effect.
- **`recompact()`**, which calls `compact()`, and Rust `BackupCursor::log_sequence` (use `wal_lsn`).
- **Rust (`grafeo-core`)**: `InvertedIndex::with_tokenizer` (use `with_options` with a `TokenizerKind`), and the per-transaction methods of `RdfStore` (`insert_in_transaction`, `commit_transaction` and the rest): run updates in a session transaction.

### Fixed

- **A commit whose WAL write fails is no longer reported as committed** ([#498](https://github.com/GrafeoDB/grafeo/issues/498)): it is rolled back and fails with the retryable `GRAFEO-T009`, or with `GRAFEO-T010` (outcome unknown) when the write landed but could not be synced. Before, it was logged as a warning and lost on the next restart.
- **Recovery stops at damage in the WAL** ([#425](https://github.com/GrafeoDB/grafeo/issues/425)): an open that finds damage before the end of the log fails with `GRAFEO-S002`, naming the file and offset, and changes nothing, where 0.5.x skipped past it and built a state that never existed. A torn tail is still cut. `Config::with_wal_salvage()` (Python `wal_salvage=True`, Node.js `walSalvage: true`) replays the commits before the damage and keeps the rest in `<file>.wal.damaged`.
- **Commits that were lost on a crash or reopen**: a write after `close()` now fails with `GRAFEO-T007` (Python `DatabaseClosedError`) instead of being accepted and lost; a read-only open replays what a crashed writer left in the WAL (a build without `wal` refuses such a file); an open with the WAL turned off no longer drops a leftover WAL, and a new database no longer replays one from an earlier database at its path; imports and RDF batch inserts are durable once they return; SPARQL `COPY`, `MOVE`, `ADD` and `CLEAR ALL` replay as written; and indexes ([#401](https://github.com/GrafeoDB/grafeo/issues/401)), schema details (defaults, parent types, edge endpoints, KEY labels, ALTER additions) and graph drops survive a crash.
- **Files and backups**: databases larger than 4 GiB work ([#392](https://github.com/GrafeoDB/grafeo/issues/392)) (0.5.42 and older wrote them corrupt); ids of deleted nodes and edges are never given out again after a reopen; epochs continue after a reopen and after the migration; timestamps keep their sub-millisecond part and counter values survive a checkpoint; a damaged file is refused instead of aborting the process; incremental backups work across a restart ([#267](https://github.com/GrafeoDB/grafeo/issues/267)); backups of a read-only database hold the state it shows and a restore replays every incremental backup after its full one ([#362](https://github.com/GrafeoDB/grafeo/issues/362)); `grafeo backup restore --force` replaces the target only once the restore is complete; `open_in_memory()` no longer opens its source read-write; and the same data exports to the same snapshot bytes.
- **Data that 0.5.x silently dropped**: encryption at rest did nothing, and now encrypts the file and its WAL (an open without the right key fails; encryption with a spill path, `TierOverride::ForceDisk` or no path fails, and a migrated database's `.pre-0.6` copy stays unencrypted); spilled vector embeddings were not in the database file ([#594](https://github.com/GrafeoDB/grafeo/issues/594)) (see [Spilled embeddings](https://grafeo.dev/user-guide/persistence/persistent/#spilled-embeddings)); and a build without `triple-store`, `vector-index` or `text-index` opened a database without that data and dropped it at the next checkpoint, and now refuses it ([#544](https://github.com/GrafeoDB/grafeo/issues/544)).
- **0.5.x's compacted store is gone, with its bugs** ([#542](https://github.com/GrafeoDB/grafeo/issues/542), [#558](https://github.com/GrafeoDB/grafeo/issues/558), [#596](https://github.com/GrafeoDB/grafeo/issues/596)): writes after `compact()` are no longer lost, ids stay unique and every read sees the whole database. A node with several labels in a compacted file matches each of them again ([#595](https://github.com/GrafeoDB/grafeo/issues/595)). What `compact()` of 0.5.40 to 0.5.44 lost stays lost (nodes without labels, indexes, typed lists and maps, deleted items that come back): see [Compact Store](https://grafeo.dev/user-guide/compact-store/).
- **Rust: `GrafeoDB::open` compiles with the default features** ([#379](https://github.com/GrafeoDB/grafeo/issues/379)); without `wal`, commits reach the file at a checkpoint.
- **Snapshot isolation holds on every read path** ([#412](https://github.com/GrafeoDB/grafeo/issues/412)): other sessions and direct reads no longer see an open transaction's values, labels or deletes, a transaction reads one state throughout (filters, index lookups, label scans, searches), and checkpoints, `close()`, `save()`, backups, `to_memory()` and `export_snapshot()` write the committed state while a transaction is open. Graph algorithms and the Python reads (`get_nodes_by_label`, `as_networkx()`) see committed data only, and a write during a commit no longer lands in the middle of it ([#548](https://github.com/GrafeoDB/grafeo/issues/548)).
- **Constraints and transactions**: a `UNIQUE`, `PRIMARY KEY` or `NODE KEY` value holds between concurrent transactions (the second writer gets `GRAFEO-T001`), and a transaction may set such a key to the value its own node holds. An edge to a node deleted in the same statement or concurrently is refused. A refused schema statement, a failed stored procedure that writes, and a SPARQL or GraphQL update that fails part way ([#414](https://github.com/GrafeoDB/grafeo/issues/414)) change nothing; a stored procedure that writes is refused where writes are. Labels set on a node created in the same transaction are kept, a rollback to a savepoint restores labels, a rollback no longer deadlocks with a delete, read-only databases refuse SPARQL updates, imports and snapshot restores, Python `import_df` and WASM `importRows` and `importLpg` import all or nothing, and `gc()` collects every graph.
- **A GQL `DELETE` of a variable nothing binds deleted every node**: `DETACH DELETE n` without a `MATCH` now fails with "Undefined variable 'n'". A plain `DELETE` of a node with incoming edges in a database without backward edges now fails in release builds too.
- **Clauses after a write read the whole write** ([#455](https://github.com/GrafeoDB/grafeo/issues/455)): a `RETURN`, `WITH`, `WHERE`, aggregate, `MATCH`, `OPTIONAL MATCH`, `MERGE` or subquery after a write in the same statement read only what earlier rows wrote; they now read after the whole write, as ISO GQL and openCypher define a statement. A `LIMIT` or `FINISH` no longer cuts the write short, a write takes values from nodes created earlier in the statement, `FOREACH` and unit `CALL` subqueries keep the number of rows, and a statement that ends with a write returns no rows and no columns ([#580](https://github.com/GrafeoDB/grafeo/issues/580)).
- **WHERE, OPTIONAL MATCH and subquery scope** ([#455](https://github.com/GrafeoDB/grafeo/issues/455), [#545](https://github.com/GrafeoDB/grafeo/issues/545)): each condition is checked where every value it reads is bound; the `WHERE` of an `OPTIONAL MATCH` is part of its pattern, so every row stays (filter with `WITH * WHERE` or GQL `FILTER`, which now filters every row); a later comma-separated `MATCH` part goes on from a variable bound before it; a vector or text search after a `MATCH` keeps its rows; `CALL` subqueries keep their imported variables after a `WITH`; an `UNWIND` after `WITH ... WHERE` unwinds the rows kept; a condition without variables (`WHERE $p = 1`) no longer fails with "Empty plan"; and an index lookup at a past epoch no longer matches the values of now.
- **GQL statements in any order the standard allows** ([#483](https://github.com/GrafeoDB/grafeo/issues/483)): `ORDER BY`, `OFFSET` and `LIMIT` before the final `RETURN`, `WHERE` and `FILTER` between `MATCH` statements, writes after `WITH` and after each other, `LET` and `FILTER` first, and a final `CALL` that writes. Also fixed: `NEXT` after a write, `SELECT ... FROM g`, `HAVING` right after `GROUP BY`, backticked names in `SET` and `REMOVE` (they kept their backticks), doubled quotes in strings, `collect_list`, `HOME_SCHEMA` and `HOME_GRAPH`, and `SESSION RESET` to the session's home.
- **MERGE follows openCypher**: a pattern is matched or created as a whole, a node the pattern does not connect is not reused, an anonymous node merges, `ON CREATE SET n:Label` adds the label, Cypher `SET n = {...}` replaces the properties, and Cypher and GQL `MERGE` and Cypher `CREATE` stored a left-pointing relationship backwards (find and reverse such relationships 0.5.x wrote).
- **Cypher follows openCypher**: `<-[:T]->` and `<-->` match either direction, a relationship without a type or a direction cannot be created, `IN` and `STARTS WITH` bind tighter than comparisons, a relationship is matched at most once per `MATCH`, chained comparisons (`a < b <= c`) work, `exists((n)-->())` tests the pattern, pattern comprehensions read the row, `:A|:B` parses, a clause after `RETURN` is an error, a `CALL` after other clauses runs per row, an inline `WHERE` on a variable-length relationship holds per edge, and `CREATE CONSTRAINT` and `CREATE INDEX` work without a name and take `USING TEXT`, `VECTOR` or `BTREE` ([#344](https://github.com/GrafeoDB/grafeo/issues/344)).
- **Paths** ([#590](https://github.com/GrafeoDB/grafeo/issues/590), [#591](https://github.com/GrafeoDB/grafeo/issues/591), [#572](https://github.com/GrafeoDB/grafeo/issues/572), [#318](https://github.com/GrafeoDB/grafeo/issues/318)): a path variable holds every node and edge of a multi-edge pattern; `DIFFERENT EDGES` works and `TRAIL`, `ACYCLIC` and `SIMPLE` hold for the whole path; shortest-path searches bind their path and edge variables and apply the edge's conditions; `MATCH ANY` keeps a path per pair of endpoints and `SHORTEST k` keeps k; path modes after the path variable parse; a `WHERE` on a quantified edge holds per edge; horizontal aggregates (`sum(e.w)` over `-[e]->{1,3}`) work; and `length(p)` reads a passed-on path.
- **Variable-length patterns end and stay in memory**: a pattern on a graph with cycles could abort the process allocating tens of GB; rows now stream, and a search that would exceed a quarter of `memory_limit` fails with advice. A path of 100,000 edges no longer overflows the stack, unbounded patterns no longer stop after `min + 100` hops, SPARQL `+` and `*` no longer stop after 50, and an undirected pattern takes a self-loop once. `-[:A:B]->` and a created edge with `:A|B` are errors.
- **Very large statements run** ([#573](https://github.com/GrafeoDB/grafeo/issues/573)): an `AND` or `OR` of 10,000 conditions, an `INSERT` of 10,000 patterns or a `UNION` of 10,000 queries overflowed the stack, aborting native builds and breaking the WASM module for the rest of the page; they now run in every query language.
- **Aggregates and grouping** ([#589](https://github.com/GrafeoDB/grafeo/issues/589), [#602](https://github.com/GrafeoDB/grafeo/issues/602)): values beside an aggregate with a computed key no longer turn into `0`; a spilled group keeps aggregating; aggregates skip nulls; grouping and `DISTINCT` treat `3` and `3.0` as one value and keep float keys as floats; `min` and `max` order mixed types as `ORDER BY` does; `DISTINCT` reaches the statistical aggregates; two-argument aggregates read their second argument; `listagg` and `group_concat` take their separator; `HAVING` computes its own aggregates; `RETURN count(*)` without `MATCH` works; and an aggregate in a `WHERE`, a wrong number of arguments or an item that mixes an aggregate with a non-key is an error, as are the `GROUP BY` mistakes, each with its reason.
- **ORDER BY**: GQL and Cypher `ORDER BY` read what openCypher's does (the input of a plain `WITH`, the columns of an aggregating one), the GQL `ORDER BY` statement also puts nulls last, and with `DISTINCT` only returned values can be sorted on.
- **Values keep what they are**: nodes and edges inside lists, maps and paths stay nodes and edges, `startNode(r)` and `endNode(r)` return nodes, list and map literals keep a missing value as null, a property named `_id`, `_labels` or the like no longer replaces the identity ([#254](https://github.com/GrafeoDB/grafeo/issues/254)), a list, map or bytes parameter returned as is no longer comes back as `''` ([#574](https://github.com/GrafeoDB/grafeo/issues/574)), a variable named like an internal one keeps its value, `UNWIND` keeps its list variable, `size()` counts characters, and `id`, `elementId` and `properties` read any expression.
- **Functions** ([#570](https://github.com/GrafeoDB/grafeo/issues/570), [#179](https://github.com/GrafeoDB/grafeo/issues/179)): an unknown function or a wrong number of arguments fails before any row is read, also in `EXPLAIN`, with the closest name as a hint, where it was null (including `toStringOrNull`, `isEmpty`, `randomUUID` and other names Grafeo lacks); `path_length(p)` works; an invalid regular expression, a build without regex or `text-index` support and `create_vector_index` without `vector-index` are errors; the clock functions read one instant per statement; `rand()` gives a new value per row, also in WASM; and `normalize`, `LIKE` across line breaks, `cosine_distance` of equal and opposite vectors, `abs` of the smallest integer (22003) and unary `+` and `-` (a type error for non-numbers) are fixed.
- **Temporal values** ([#584](https://github.com/GrafeoDB/grafeo/issues/584)): zoned datetimes order by their instant and compare with timestamps; `date`, `time` and `datetime` take a zoned datetime; `toString` of a local datetime has no zone; zoned datetime arithmetic keeps the offset; a duration multiplies and divides by any number; GQL compares zoned and local values at the session time zone; Cypher `datetime()` and `time()` are zoned and keep their offset, and `datetime({epochMillis: n})` and temporal components work.
- **Comparisons and typed properties** ([#535](https://github.com/GrafeoDB/grafeo/issues/535), [#568](https://github.com/GrafeoDB/grafeo/issues/568)): `=` returns the same rows with or without a property index; a node or edge no longer equals its id; `IS TYPED` checks every type of type DDL; a `FLOAT64` property takes integers; adding a label converts values to its types; an integer past 64 bits is an exact DECIMAL in imports, parameters and every binding; and type errors name types as DDL spells them.
- **Schema and DDL** ([#567](https://github.com/GrafeoDB/grafeo/issues/567), [#423](https://github.com/GrafeoDB/grafeo/issues/423)): a closed graph type refuses what it does not declare; types created in a schema check writes there; defaults may be negative, a default of the wrong type is refused, and graph type and edge type defaults apply; `DROP GRAPH TYPE` refuses a type in use, and a graph type created under a dropped one's name no longer takes over its graphs; a graph type in braces declares its element types; `MAP` properties take maps; property names like `starts` and `match` can be declared; `CREATE GRAPH dst AS COPY OF src` copies the graph; `SHOW INDEXES` keeps every row of a multi-property index after a reopen; refused writes report `G2000` or `G1001`; and `SHOW` and `EXPLAIN` of a write run in a read-only database or transaction.
- **Parameters, procedures and PROFILE**: SPARQL parameters bind their variables; parameters beside an aggregate, in `HAVING` and in the second argument of a binary aggregate are filled in; a streamed statement with a missing parameter fails as `execute` does; the plan cache keys a statement by its exact text; `CALL` arguments take parameters and expressions; stored procedure arguments are bound as values; a query past its timeout is the retryable `GRAFEO-Q003` in every plan; and `PROFILE` of a query that starts without `MATCH` no longer panics.
- **SQL/PGQ**: `CREATE PROPERTY GRAPH` creates the types and graph it names; aggregates work inside `SELECT` and `HAVING` expressions; `GRAPH_TABLE` columns read through the table alias; property maps apply to every element; `LIMIT` and `OFFSET` apply after grouping; `-[:T*]->` is one or more hops; `HAVING` on a grouping column and `RELATIONSHIPS(p)` work; an aggregate in `COLUMNS` is an error that says to aggregate in the `SELECT`; and the SQL/PGQ-only build compiles.
- **SPARQL terms and operators** ([#464](https://github.com/GrafeoDB/grafeo/issues/464)): `DELETE` removes the stored term and templates write the bound one, literals of unknown datatypes keep them, operators and `ORDER BY` follow SPARQL 1.1, language tags survive expressions, `ROUND`, double division, date casts and `isNumeric` follow XPath, an IRI holds no space, and non-ASCII literals survive a reopen.
- **SPARQL queries**: `GROUP BY (expr AS ?v)`, `ORDER BY` of any pattern variable, aggregates inside `HAVING` (`GROUP_CONCAT` included), `SELECT` expressions over aggregates, `SUM` and `AVG` of no values (0), empty `VALUES`, unbound selected variables, `MOVE` and `COPY` of a graph onto itself, and `CLEAR NAMED` (which cleared the default graph too). An empty named graph no longer takes 1.3 MB, `execute_sparql` reports updates to change data capture, and sessions run SPARQL and GraphQL `PROFILE`.
- **Vector and text search** ([#593](https://github.com/GrafeoDB/grafeo/issues/593), [#600](https://github.com/GrafeoDB/grafeo/issues/600), [#391](https://github.com/GrafeoDB/grafeo/issues/391), [#619](https://github.com/GrafeoDB/grafeo/issues/619)): a query vector of the wrong size or with NaN fails with `GRAFEO-V001` instead of crashing the process, and an indexed vector property refuses NaN; removing a vector, a full neighbor list or many identical vectors no longer leave others unfindable; equal scores rank by node id, so identical searches give identical results, also after a reopen; and `memory_usage()` counts named graphs, indexes and what values hold.
- **Graph algorithms** ([#592](https://github.com/GrafeoDB/grafeo/issues/592)): results come in node-id order and are bit-identical across runs, platforms and thread counts; algorithms no longer read uncommitted writes (betweenness centrality crashed); `CALL grafeo.dfs` reports tree depth with `discovery` and `finish` columns; articulation points take linear time; and Python `as_networkx()`, `as_solvor()`, `get_nodes_by_label` and `get_property_batch` follow `set_graph()`.
- **Databases on a store of your own** (`with_store`, `with_read_store`): sessions are set up like any other, what only the built-in store has (indexes, searches, snapshots, `to_memory()`) is the unsupported error instead of a panic, `Session` reads read that store, `validate()` reports instead of panicking, and a label outside a projection's spec is found.
- **Imports**: CSV and JSON Lines imports keep every column and key (spaces, punctuation, a byte order mark, late keys), and `import_jsonl` works in the Python and Node.js packages. `grafeo data load` connects edges to the nodes the file names, keeps plain values and runs in one transaction ([#537](https://github.com/GrafeoDB/grafeo/issues/537)).
- **CLI**: JSON and CSV results keep their values and types, an error prints its cause, `grafeo index list` shows the index's name, and `grafeo query --lang cypher` with `--param` runs Cypher.
- **Bindings**: Python `bytes`, aware times and dates round-trip, `nodes_df()` gives the same values with pyarrow, and the polars exports work on polars 2.0. Node.js and WASM convert parameters and rows as properties do, `ResultStream.next()` has a valid type, WASM timings and clock functions work, and `executeRawWithLanguage` runs in the open transaction ([#574](https://github.com/GrafeoDB/grafeo/issues/574)). C fails on invalid params JSON, the C# NuGet package bundles every query language ([#636](https://github.com/GrafeoDB/grafeo/issues/636)), C# and Dart integer types arrive as integers, Dart `currentSchema()` no longer crashes, and Gremlin nested `and()`, `or()` and `not()` filters apply. `changes_between` returns a commit's events in write order.

### Result changes

- **Numbers**: float `=` and `<>` are exact (IEEE 754) and an integer equals only a float of exactly its value, `<` and `>` compare integers with floats exactly, and a float literal past the float range is an error (22003 in GQL, a syntax error in Cypher). Use decimals for exact fractions.
- **LIMIT, SKIP, OFFSET and WITH**: a negative count is 22G02 and a non-integer 22G03, written or as a parameter; a `WITH` with two items of one name is an error ([#371](https://github.com/GrafeoDB/grafeo/issues/371)).
- **CAST, SUM and AVG**: CAST trims spaces around a text and converts booleans and numbers into each other, in GQL and SQL/PGQ (Cypher keeps openCypher's rules); `sum` and `avg` take numbers or durations only (strings were summed), and durations now sum and average.
- **`text_match` and `text_score` need a text index** ([#308](https://github.com/GrafeoDB/grafeo/issues/308)): on a property without one the query fails, naming the `CREATE INDEX` to run, where every node scored 0.
- **GQLSTATUS names the kind of error**: an unresolved name stays `42002`, any other rule a statement breaks is `42000`, and an unsupported feature has `GRAFEO-Q004`.
- **SQL/PGQ `GRAPH_TABLE (g MATCH ...)` reads graph g**, where it read the session's graph; the form without a comma is accepted.
- **Graph algorithms** ([#563](https://github.com/GrafeoDB/grafeo/issues/563), [#564](https://github.com/GrafeoDB/grafeo/issues/564), [#566](https://github.com/GrafeoDB/grafeo/issues/566), [#592](https://github.com/GrafeoDB/grafeo/issues/592)): k-core returns core numbers; Louvain merges communities level by level (a 1,000-node path: 500 pairs at modularity 0.50 before, 31 communities at 0.94 now); `as_networkx(directed=False).pagerank()` is undirected; `db.algorithms` and `create_projection` follow the selected graph; clustering coefficients and stochastic block partition no longer change between calls; clustering, triangle counts and k-truss ignore self-loops; and strongly connected components are numbered in another order.
- **SPARQL**: `COUNT` in a transaction counts its own writes, `DROP ALL` drops every graph, and `ASK` returns one row with a Boolean in the column `boolean`.

## [0.5.44] - 2026-10-04

Durability and consistency release. Crash-safe checkpoints and WAL recovery, indexes and constraints that survive a reopen, schema checks on every write path, per-graph conflicts and grants, commit and rollback in O(changes), and fixes for shortest paths, variable-length edges, list comprehensions, subqueries, `OPTIONAL MATCH` and `MERGE`. Plus graph handles, upserts by key and write counters.

> **Heads-up: 0.6.0 (first announced as 0.5.45) changes the on-disk format.** 0.6.0 migrates a database automatically on first open (WAL-directory databases become a single `.grafeo` file); after that, 0.5.44 and older can no longer open it, so keep a backup if you may need to go back.

### Changed

- **Breaking (Rust, `grafeo-engine`): the direct write methods return `Result`** (`create_node`, `create_edge`, `set_node_property`, `delete_node`, the batch calls and the rest, on `GrafeoDB` and `Session`). Each call commits on its own with the checks of a query, so writing to a missing entity or endpoint, or deleting a node that still has edges, now fails. The bindings raise these errors.
- **Breaking (Rust, `grafeo-core`): the mutation operators take a `GraphWriter`** instead of `with_transaction_context`, `with_validator` and `with_write_tracker`; `SetPropertyOperator::with_labels` and `with_edge_type` are gone.
- **Breaking (Rust, `grafeo-core`): operators that only order, cut, deduplicate or compare rows take no output schema** (`LimitOperator`, `SkipOperator`, `LimitSkipOperator`, `SortOperator`, `TopKOperator`, `DistinctOperator`, `ShuffleOperator`, `ExceptOperator`, `IntersectOperator`).
- **Breaking (Rust, `grafeo-core`): a sort key's `NullOrder` no longer flips for a descending key** (`SortKey::descending` sets `NullsFirst`), and `value_utils::compare_values_with_nulls` is replaced by `compare_sort_values`.
- **Breaking (Rust, `grafeo-core`): `FilterExpression::ExistsSubquery` and `CountSubquery` have `end_var` and `edge_var`**, and `ExistsSubquery` reads `min_hops` and `max_hops`.
- **Breaking (Rust, `grafeo-engine`)**: the transaction manager's write and read sets hold `GraphEntity` (graph plus node or edge), the logical `ExpandOp` has a `quantified` field, and `RdfPlanner::with_wal` is no longer public.
- **Breaking (Rust, `grafeo-engine`): `ChangeEvent` has a `graph` field** (`None` for the default graph), and `CdcLog` keys its events by graph and entity, with `history_in` and `history_since_in` for a named graph.
- **Breaking (Rust, `grafeo-adapters`): the GQL `QueryClause::InlineCall` has `scope` and `combined` fields, and the Cypher `Clause::CallSubquery` is a struct variant** with `query`, `scope`, `unions` and `union_all`.
- **CDC label change events**: `labels` is now always the labels after the change, and the new `before_labels` holds the previous ones.
- **Some queries that ran now fail with an error, as in openCypher**: an expression in `WITH` without a name; a `CALL` subquery that returns an outer variable or reads one it does not import (`CALL () { ... }`, a Cypher `CALL { ... }` without an importing `WITH`); an importing `WITH` with a `WHERE`, alias, `ORDER BY`, `SKIP` or `LIMIT`; `UNION` mixed with `UNION ALL`; and a Cypher query that ends with a `CALL` subquery that returns rows (add a `RETURN` after it). Before, they gave wrong or silently null results, or failed with an internal error (see Fixed).

### Fixed

Every query result in the differential test corpus that differs from 0.5.43 is listed, with its reason, in `scripts/difftest/reviewed/0.5.44.txt`.

- **Checkpoints after `compact()` left data out of the `.grafeo` file**: the schema, indexes and RDF data were dropped (also at `close()`), the periodic checkpoint wrote the pre-compaction store, and `async_write_snapshot()` wrote little or nothing. Every checkpoint now writes the whole database.
- **A failed checkpoint could leave a `.grafeo` file that no longer opened** ([#418](https://github.com/GrafeoDB/grafeo/issues/418)). Checkpoints now write to `<file>.checkpoint` first, so the last good state stays readable; this needs free disk space for a second copy of the file.
- **Edges appeared twice after a checkpoint followed by a crash** ([#417](https://github.com/GrafeoDB/grafeo/issues/417)). Replay now skips entities the file already holds and repairs affected databases, and checkpoints trim the sidecar WAL.
- **Direct writes were not durable until `close()`** ([#395](https://github.com/GrafeoDB/grafeo/issues/395)). Each call is now durable when it returns, and batch calls are recovered completely or not at all.
- **Concurrent transactions could corrupt WAL recovery** ([#411](https://github.com/GrafeoDB/grafeo/issues/411)): one session's rollback could erase another's commit, and open or rolled-back writes came back on reopen. Each transaction is now logged as one group at commit.
- **Two processes could open the same WAL-directory database** ([#405](https://github.com/GrafeoDB/grafeo/issues/405)); it is now locked like a `.grafeo` file.
- **`wal_checkpoint()` lost data in WAL-directory databases** ([#419](https://github.com/GrafeoDB/grafeo/issues/419)). It now only syncs the WAL there, and open replays every WAL file.
- **`DurabilityMode::Adaptive` never synced the WAL**, so it behaved like `NoSync`, and backups missed writes made while they ran; those now land in this backup or the next.
- **Schema changes, constraints and `create_graph()` / `drop_graph()` were lost on WAL replay** ([#421](https://github.com/GrafeoDB/grafeo/issues/421), [#422](https://github.com/GrafeoDB/grafeo/issues/422)). An unknown WAL record now fails the open instead of being skipped.
- **`DROP CONSTRAINT` did nothing** ([#420](https://github.com/GrafeoDB/grafeo/issues/420)). Constraints are now stored by name: `CREATE` and `DROP CONSTRAINT` support `IF NOT EXISTS` / `IF EXISTS`, `SHOW CONSTRAINTS` lists them, and unnamed ones get a name such as `City_name_not_null`. Constraints from 0.5.43 files have no name and cannot be dropped by name.
- **Reopening a `.grafeo` database or `to_memory()` lost its indexes** (lookups on a reopened file scanned every node, [#459](https://github.com/GrafeoDB/grafeo/issues/459)), and `to_memory()` also dropped the schema, constraints and property history. WAL-directory databases still lose their indexes until 0.6.0 ([#401](https://github.com/GrafeoDB/grafeo/issues/401)).
- **Rust builds with only the `rdf` profile kept no data across a reopen** ([#544](https://github.com/GrafeoDB/grafeo/issues/544)); the facade's `rdf` profile now includes the LPG store.
- **Embeddings changed while their vector index was spilled reverted on reload** ([#522](https://github.com/GrafeoDB/grafeo/issues/522)).
- **Sessions and direct reads after `compact()` missed parts of the database**: SPARQL writes were lost, CDC missed queries, the selected graph was ignored, and `get_node`, `node_count`, `info()`, `schema()` and similar did not see pre-compaction data (or panicked on a `with_store` database). Queries after `compact()` are still not written to the WAL, so a crash loses them; direct calls are logged.
- **Grants and read-only modes did not stop every write** ([#413](https://github.com/GrafeoDB/grafeo/issues/413)): `use_graph()` skipped the grant check, read-only grants allowed writes, and read-only transactions, roles and databases let non-GQL languages and the direct API write. A session whose graph was dropped also fell back to the default graph; it now fails.
- **Transactions**: a failed statement inside a transaction kept its partial writes (it is now undone, and the transaction goes on); a commit that failed with a write-write conflict left the transaction active ([#409](https://github.com/GrafeoDB/grafeo/issues/409)); a transaction could not delete what it had created; transactions in different named graphs raised false write conflicts; and rolled-back nodes still counted in the planner's statistics.
- **Writes that should fail went through**: `SET`, `REMOVE` and label changes on a node or edge deleted earlier in the statement or transaction (now `... does not exist or has been deleted in this transaction`, as in openCypher), writes from a session reading at an earlier epoch (`set_viewing_epoch`, `execute_at_epoch`), and writes after `compact()` on a database opened read-only. All of these now fail.
- **Writes skipped schema checks**: `SET`, `REMOVE`, `SET n:Label` and `MERGE` did not check property types, `NOT NULL`, `UNIQUE`, `NODE KEY`, edge types, endpoint labels or `DEFAULT` values, `UNIQUE` did not hold within a transaction, and multi-property `UNIQUE` and `NODE KEY` were checked one property at a time. Every write is now checked like `INSERT`, and a failed `ALTER NODE TYPE` or `ALTER EDGE TYPE` applies all or none.
- **Parameterized queries skipped schema and constraint checks** ([#526](https://github.com/GrafeoDB/grafeo/issues/526)), so `execute(query, params)` in Python and Node.js could insert a duplicate `UNIQUE` value. They now run exactly like the same statement with literals.
- **Parameters**: a statement that used a parameter nobody supplied stored the text `$e` (`INSERT (:P {e: $e})`) or failed with an internal error, and now fails with `Missing parameter: $e` before it writes anything; unaliased columns were named after a parameter's value (`RETURN $x` gave a column `5`) and are now named after the query text; and `PROFILE` was ignored when parameters were passed ([#460](https://github.com/GrafeoDB/grafeo/issues/460)).
- **Removed properties stayed visible as null** without the `temporal` feature (as in the Python and Node.js packages); `REMOVE n.p` and `SET n.p = NULL` now remove the property.
- **Commit and rollback got slower as the database grew** ([#410](https://github.com/GrafeoDB/grafeo/issues/410)): a one-node insert took 36 ms at 1M nodes. They now cost only as much as the change.
- **Slow paths on large databases**: setting a property got slower with the node's property count (`NodeRecord::props_count` is now always 0), every hundredth commit scanned the whole store, and concurrent writes could deadlock with `tiered-storage`.
- **Lookups by `id()` or an indexed property scanned every node** ([#454](https://github.com/GrafeoDB/grafeo/issues/454), [#356](https://github.com/GrafeoDB/grafeo/issues/356)), once per row for keys like `UNWIND $rows AS row MATCH (n {id: row.id})`, and with a label (`MATCH (n:File {id: 'x'})`) every node of that label was collected. They now seek directly, also for `IN` lists and edge endpoints.
- **Regular expressions and `LIKE` patterns were compiled for every row** ([#458](https://github.com/GrafeoDB/grafeo/issues/458)); each is now compiled once.
- **Nodes and edges came back as IDs, as `0`, or read another entity's properties** ([#482](https://github.com/GrafeoDB/grafeo/issues/482)): after `ORDER BY`, `SKIP`, `LIMIT`, `DISTINCT`, a later `UNION` branch, a second `MATCH`, `OPTIONAL MATCH`, `EXISTS`, `CALL`, `UNWIND`, grouping or a write, a returned edge could be `0`, a node or edge a raw ID, and a property could come from the entity of the other kind with the same ID (`MATCH (a)-[r]->(b) RETURN r ORDER BY r.w`). `collect()` and group keys returned nodes and edges as IDs, `nodes(p)` and `relationships(p)` returned internal ids, `UNWIND` of them or of a function call after `MATCH` returned no rows, and `EXCEPT` and `INTERSECT` over nodes or edges returned the wrong rows. Nodes, edges and lists of them now keep their kind through every clause, also in Gremlin `union(outE(), out())`.
- **`keys(r)` of an edge returned null**; it now lists the edge's keys, and `keys()` of a node or edge returns them sorted, like `properties()`.
- **A variable used as both a node and an edge matched by a coincidence of IDs** (`MATCH (r) MATCH ()-[r]->()`); it now fails with an error that names the variable.
- **`ORDER BY` over values of different types failed or depended on the input order**: values of different types compared as equal, numbers among them and around NaN came out of order, lists and maps were not ordered, and such a sort (also in `percentileCont` and `percentileDisc`) could fail with `does not correctly implement a total order` (a `PanicException` in Python). `ORDER BY` now uses the openCypher total order: maps, lists, paths, temporal values, strings, booleans, numbers, then null; integers and floats compare exactly and NaN sorts after infinity.
- **Other `ORDER BY` fixes**: GQL `NULLS FIRST` and `NULLS LAST` were reversed with `DESC`, `RETURN * ORDER BY ...` failed with `Variable '*' not found in input`, and sort keys could show up as extra columns (`RETURN r AS e ORDER BY e.w` returned an `e_w` column).
- **Patterns through variables bound earlier matched too much**: a path back to an earlier node (`MATCH (a)-->(b)-->(a)`) returned every two-hop path instead of the cycles, and a pattern through a bound edge (`MATCH ()-[r]->() MATCH (x)-[r]->(y)`) matched every edge of its shape, also after `WITH`, in `CALL` subqueries, in stored procedures and after a shortest path. Both now use what the variable holds.
- **Variable-length edges**: the edge variable held only the last edge, a property map was checked only on the last hop, and a one-hop quantifier (`*1..1`, `*1`, GQL `{1,1}`) bound a single edge, so `size(rs)` returned null. The variable is now the list of the path's edges.
- **Shortest-path searches returned pairs without a path and ignored hop bounds** ([#514](https://github.com/GrafeoDB/grafeo/issues/514)). Unreachable pairs no longer get a row, `->+` finds the shortest cycle, and the path must fit the quantifier.
- **Clauses after a write or a `WITH` in one statement** ([#479](https://github.com/GrafeoDB/grafeo/issues/479), [#480](https://github.com/GrafeoDB/grafeo/issues/480)): a `MATCH` after a write missed the written data (and when it found nothing, the write did not run), and a GQL `MATCH` after `WITH` failed with `Variable '...' not found in input`. Clauses now read the rows the earlier ones pass on.
- **`EXISTS` and `COUNT` subqueries gave wrong answers** ([#543](https://github.com/GrafeoDB/grafeo/issues/543)): they checked only a path's first edge (missing multi-hop matches and minimums like `*2..`), ignored the rest of their pattern (`EXISTS { MATCH (a)-[:KNOWS]->(b), (c:Robot) }` held without any `Robot`), used only their start node from the row (`EXISTS { MATCH (b)-[:KNOWS]->(a) }` held whenever `b` knew anyone), ignored a tie to the row through a value (`{id: s.id}`, an inner `WHERE`), could run in `WHERE` before their variables were bound, and counted edges the query could not see. Each row now gets its own answer from the whole pattern, and a null node makes `EXISTS` false and `COUNT` 0.
- **GQL subqueries**: in `EXISTS`, `COUNT` and `VALUE`, each `MATCH` clause matched on its own; an `EXISTS` that starts with `OPTIONAL MATCH` filtered rows; `VALUE { ... RETURN count(x) }` ignored its argument and `DISTINCT`; and a `VALUE` subquery that is not a count gave every row the same answer, or failed in `WHERE` and `WITH`. They now behave as the same clauses do outside a subquery.
- **Cypher `OPTIONAL MATCH` at the start of a query and in `EXISTS` and `COUNT` failed**; it now runs, with one row of nulls when nothing matches.
- **`CALL` subqueries saw the wrong outer variables**: a GQL `CALL` did not see the outer row, so every row got every match; an importing `WITH` (in GQL, the first `WITH` of the body) ignored its `WHERE` and `WITH a AS b` imported the wrong value; and a Cypher `CALL` without an importing `WITH` read outer variables as null. A GQL `CALL` now sees every outer variable and its `WITH` is an ordinary one, a Cypher `CALL` sees those its importing `WITH` lists, and the scope clause `CALL (a, b) { ... }` (`CALL (*)`, `CALL ()`), which failed to parse, names them in both languages.
- **Nodes and edges a `CALL` subquery returned were copies of their properties**: a later `MATCH` from them failed or matched everything, and `id(b)` and `type(r)` were null. `RETURN *` in a `CALL` also returned nothing, and a two-edge chain in a `CALL` no rows. The subquery now passes on the nodes and edges themselves, and `RETURN *` returns the variables it binds.
- **Cypher `CALL` bodies rejected `ORDER BY`, `SKIP`, `LIMIT`, `UNION`, `DELETE`, `MERGE`, `REMOVE`, `FOREACH` and a nested `CALL`**; they now run, as in openCypher (an ordered `LIMIT` gives the top rows per outer row). A GQL `CALL` body takes `UNION`, `EXCEPT`, `INTERSECT` and `OTHERWISE`.
- **An `OPTIONAL MATCH` condition that reads a variable bound before it dropped rows**: in `MATCH (a)-[:KNOWS]->(b) OPTIONAL MATCH (b)-[:KNOWS]->(c) WHERE c.age > a.age`, a `b` whose matches all failed the condition lost its row instead of keeping it with nulls. The condition now decides which matches count, in GQL and Cypher.
- **`MERGE` bound only the first of several matches**: with two `(:Tag {k: 1})` nodes, `MERGE (t:Tag {k: 1}) SET t.seen = true` set one of them. As in openCypher, `MERGE` now binds every match, one row each, also for relationships and in `upsert_edges`.
- **GQL `NEXT` did not pass rows on**: the statement after `NEXT` matched from every node and returned the first statement's columns too. It now reads the rows the one before returns, and only the last `RETURN` is the result.
- **CDC history mixed graphs**: `history(id)` and `changes_between` returned the events of every graph's entity with that id. Each event now names its graph (`graph`, also in Python and Node.js), `history` reads the database's default graph or the session's current graph, and `changes_between` returns every graph's events.
- **A variable a `WITH` left out failed with an internal error** (`MATCH (a) WITH 1 AS x RETURN a.name`); it now fails with `Undefined variable 'a'`.
- **A Cypher pattern comprehension inside a function call, an aggregate or a map projection failed** (`RETURN size([(a)-->(b) | b])`); it now runs.
- **A transaction on a `.grafeo` file, a WAL directory or a compacted database did not see the type of an edge it had created** until the commit.
- **List comprehensions, list predicates and `reduce()` lost items** ([#538](https://github.com/GrafeoDB/grafeo/issues/538)) when the expression called a function, read a property of a `relationships(p)` item or used another row variable.
- **`EXCEPT`, `INTERSECT` and `OTHERWISE` did not check their branches' columns** ([#481](https://github.com/GrafeoDB/grafeo/issues/481)), and SQL/PGQ checked none of its set operations; they now fail like `UNION`.
- **Cypher `=~` matched any part of the string**; it now has to match the whole string, as in openCypher.
- **Cypher and SQL/PGQ checked only the first label of some node patterns** ([#513](https://github.com/GrafeoDB/grafeo/issues/513)), e.g. `MATCH ()-[r]->(n:A:B)`.
- **GQL `INSERT` with unlabeled or already bound endpoints** failed with `Undefined variable` or attached edges to the wrong node.
- **A `LOAD CSV` row returned whole was null** instead of the row's map.
- **Times with UTC offsets compared inconsistently**; they now compare by instant.
- **`toString()` returned an internal form for temporal values, lists and maps**; it now gives ISO 8601 text and literal form.
- **Very long `^` chains or runs of signs or `NOT`s could overflow the parser stack**.
- **Docs**: fixed the Discord invite and the GQL constraint examples ([#344](https://github.com/GrafeoDB/grafeo/issues/344)).

### Deriva

Changes for [Deriva](https://github.com/StevenBtw/deriva), which generates ArchiMate models from software repositories and keeps its graph in an embedded Grafeo database through the Python binding.

- **Deterministic Louvain**: the same partition on every run, with communities numbered from 0 by their smallest node id.
- **Python: `grafeo.features()` and `grafeo.build_info()`**: the compiled-in languages and capabilities, plus version, git commit and build profile.
- **Dotted access into map properties**: `n.meta.route` (also chained) in GQL and Cypher; a missing key gives null.
- **The direct API follows the selected graph** set with `set_graph()`, like `execute()`.
- **Graph handles**: `db.graph(name)` scopes queries, the direct API and transactions to one graph, usable side by side and across threads.
- **Direct writes are checked against the schema and constraints** like `INSERT`, and advance the epoch, so `changes_between` and `get_node_at_epoch` see them in order.
- **CDC events say what changed**: labels, edge type and endpoints, the last properties on delete, and one create event per entity created in a transaction.
- **Write counters**: `result.counters` reports nodes, edges, properties and labels created, set or removed.
- **Upserts by key**: `upsert_nodes(labels, rows, key="id")` and `upsert_edges(...)` create or update many entities by a key property and report created, updated and skipped rows.
- **`shuffle_unordered` test option**: returns rows without `ORDER BY` in random order, to catch code that relies on an order that is not guaranteed.
- **Batch edges with properties, batch nodes with several labels** ([#462](https://github.com/GrafeoDB/grafeo/issues/462)).
- **Cypher pattern predicates in `WHERE`**: `WHERE (d)-[:CONTAINS]->()` and `WHERE NOT (d)-->()`.

### Internal

- **CI gate and policy checks** ([#511](https://github.com/GrafeoDB/grafeo/issues/511)): a single `CI Gate` check to require before merging, and a `Policy` job for crate boundaries, toolchain pins and public-text rules.
- **CI toolchain pins restored** ([#509](https://github.com/GrafeoDB/grafeo/issues/509)); Dependabot no longer bumps the Rust toolchain.
- **Pull request eligibility check**: a `PR Policy` check applies the contribution rules in CONTRIBUTING.md.
- **Differential test**: `scripts/difftest` runs a GQL and Cypher query corpus on the previous release and on a release build of a commit, and fails on any changed result that was not reviewed for the release; it also compares GQL with Cypher within one run.
- **Browser WASM size limit**: the CI limit for the gzipped browser build is now 760 KB (warning at 740 KB); the build is about 730 KB after this release's fixes.

## [0.5.43] - 2026-09-27

Stabilization release. Fixes for silent wrong results (`ORDER BY` + `LIMIT`, `UNION`, aggregates, duplicate column names, SPARQL named graphs and property paths), queries whose trailing statements were ignored, rollbacks that did not undo changes on persistent databases or SPARQL updates, databases over 4 GiB written corrupt, edges lost after `compact()` and HNSW vector updates, plus dependency and security updates.

### Added

- **Gremlin negated text predicates**: `notRegex()`, `notContaining()`, `notStartingWith()` and `notEndingWith()` in `has()` filters, e.g. `g.V().has('city', notStartingWith('Am'))`. ([#336](https://github.com/GrafeoDB/grafeo/pull/336), [#340](https://github.com/GrafeoDB/grafeo/pull/340), [@jakeboone02](https://github.com/jakeboone02))

### Changed

- **Breaking (Rust API): `QueryResult::new`, `with_types` and `from_rows` return `Result`** and reject repeated column names ([#371](https://github.com/GrafeoDB/grafeo/issues/371)). Add `?` or `.unwrap()` at call sites.
- **Unaliased columns are named after their expression, as written**: `RETURN id(a), n.a + 1, count(b)` yields `id(a)`, `n.a + 1` and `count(b)` instead of `id(...)`, `expr` and `count(...)`. Aliased columns are unchanged. ([#350](https://github.com/GrafeoDB/grafeo/pull/350), [#372](https://github.com/GrafeoDB/grafeo/pull/372))
- **`restore_to_epoch()` refuses to overwrite an existing database** or its `.wal` sidecar; restore to a fresh path instead. ([#363](https://github.com/GrafeoDB/grafeo/pull/363), [@teipsum](https://github.com/teipsum))
- **Node.js: transaction queries run on a worker thread**, like `Database.execute()`, so they no longer block the event loop. `commit()` and `rollback()` now throw while a query from the same transaction is still running.
- **Queries with trailing input are rejected** ([#380](https://github.com/GrafeoDB/grafeo/issues/380)): GQL, Cypher and Gremlin fail with a syntax error on text after the statement, including `;`-separated statements (a trailing `;` is fine) and GQL clause orders not supported yet (e.g. `SET ... DELETE`). These used to run only the first part.
- **Breaking (Rust, `grafeo-core`): `ColumnCodec::write_to`, `write_to_v2`, `write_to_v3` and `CsrAdjacency::write_to` return `Result`**, failing instead of writing a truncated size ([#392](https://github.com/GrafeoDB/grafeo/issues/392)).
- **Rust toolchain pinned to 1.98.1** for local builds and CI. The MSRV stays 1.91.1, and the `grafeo` crate now declares it ([#390](https://github.com/GrafeoDB/grafeo/issues/390)).

### Fixed

- **GQL ran only the first statement and ignored the rest** ([#380](https://github.com/GrafeoDB/grafeo/issues/380)): `INSERT ... INSERT ...` (as in the quickstart) created only the first node and `INSERT ... RETURN` ignored its `RETURN`; both now work. Gremlin and Cypher had similar gaps.
- **GQL `^` (power) was not parsed**: `RETURN 2 ^ 10` returned `2`. It now computes the power, binding tighter than `*` and right associative.
- **`ALTER NODE TYPE / ALTER EDGE TYPE ... ADD PROPERTY name TYPE` added a property called `PROPERTY`** of type `name` and dropped the real type; `DROP PROPERTY name` dropped the wrong property. `PROPERTY` is now an optional keyword.
- **Databases over the storage format's limits were written corrupt** ([#392](https://github.com/GrafeoDB/grafeo/issues/392)): an LPG section over 4 GiB or 65,535 blocks, or over 65,535 labels on one node or versions of one property, wrapped a size field, and the file failed to open with `CRC mismatch`. Such a checkpoint now fails with an error naming the limit and keeps the sidecar WAL, so nothing is lost. Larger sections are planned for 0.6.0.
- **Rolling back a transaction on a persistent database did not undo `SET`, `REMOVE` or label changes**, and single-file databases wrote them to disk on `close()`.
- **`ORDER BY ... LIMIT` over a whole-node `RETURN` returned raw NodeIds** instead of node maps, both for property sort keys ([#335](https://github.com/GrafeoDB/grafeo/issues/335)) and for expression keys such as `text_score(...)`, `CASE` or arithmetic ([#347](https://github.com/GrafeoDB/grafeo/issues/347)). ([#337](https://github.com/GrafeoDB/grafeo/pull/337), [#349](https://github.com/GrafeoDB/grafeo/pull/349), [@temporaryfix](https://github.com/temporaryfix))
- **Duplicate column names silently lost data** ([#371](https://github.com/GrafeoDB/grafeo/issues/371)), e.g. `RETURN id(s), id(t)`. Distinct expressions now get distinct names, and a result that would still repeat a name is an error asking for an alias; in SPARQL, an `AS ?x` that repeats a projected or bound name is a parse error. ([#372](https://github.com/GrafeoDB/grafeo/pull/372), [@teipsum](https://github.com/teipsum); [#350](https://github.com/GrafeoDB/grafeo/pull/350), [@temporaryfix](https://github.com/temporaryfix))
- **`UNION` with differing branches** ([#365](https://github.com/GrafeoDB/grafeo/issues/365)): SPARQL now returns every variable from every branch, and GQL and Cypher reject branches with different columns instead of padding or truncating them. ([#366](https://github.com/GrafeoDB/grafeo/pull/366), [@teipsum](https://github.com/teipsum))
- **Aggregates next to aliased or later items** (GQL and Cypher): `RETURN n.city AS city, count(n)` failed with `Undefined variable '_agg_0'`, columns came back in the wrong order, and unreturned `GROUP BY` keys appeared as extra columns.
- **SPARQL updates ignored open transactions**: `INSERT/DELETE ... WHERE` applied immediately and was not undone by `rollback()`, and `INSERT DATA` / `DELETE DATA` on a named graph was dropped on commit. Updates now apply on commit, and queries in a transaction see its earlier writes.
- **SPARQL `FROM` and `WITH <g>` did not apply inside subqueries**: a nested `SELECT` read the default graph instead of the query's dataset.
- **SPARQL updates on named graphs went to the wrong graph or were lost** ([#367](https://github.com/GrafeoDB/grafeo/issues/367)): `INSERT`/`DELETE ... WHERE` with `GRAPH <g>` or `WITH <g>` now targets the named graph and survives a restart. `USING` / `USING NAMED` is rejected until it is supported. ([#368](https://github.com/GrafeoDB/grafeo/pull/368), [@teipsum](https://github.com/teipsum))
- **SPARQL `path+` returned only direct neighbours** ([#369](https://github.com/GrafeoDB/grafeo/issues/369)); it now returns the full transitive closure. ([#370](https://github.com/GrafeoDB/grafeo/pull/370), [@teipsum](https://github.com/teipsum))
- **Edges disappeared after `compact()`** once an endpoint was modified ([#345](https://github.com/GrafeoDB/grafeo/issues/345)). Deleted edges also no longer reappear or show up as neighbours. ([#346](https://github.com/GrafeoDB/grafeo/pull/346), [@temporaryfix](https://github.com/temporaryfix))
- **Updating an indexed vector could make other vectors unfindable** ([#374](https://github.com/GrafeoDB/grafeo/issues/374)). Removing or replacing the HNSW entry point also no longer leaves the upper index layers unreachable. ([#375](https://github.com/GrafeoDB/grafeo/pull/375), [@jarmen423](https://github.com/jarmen423))
- **Filters on edge properties or map values returned no rows** when nodes had a property with the same name, e.g. `MATCH ()-[r]->() WHERE r.id = 'e1'` or `UNWIND [{id: 'a'}] AS m WHERE m.id = 'a'`, because they were answered from node statistics.
- **Property maps on anonymous edges were ignored**: `()-[:T {since: 2020}]->()` in Cypher and GQL matched every `T` edge.
- **Deleted nodes stayed in property and vector indexes**, so `find_nodes_by_property` and vector search could still return them, and the lookup API returned uncommitted nodes. Rolling back a delete or `SET` now restores the index entries.
- **Computed property values in `CREATE`, `INSERT` and `MERGE`**: `CREATE (:X {id: toString(i)})` failed with an internal error, and `MERGE` silently used `null`, so every row matched or created the same node. They are now evaluated per row.
- **`MERGE` created duplicate relationships** when several rows of one statement merged the same edge (`UNWIND [1, 2] AS i MATCH (a), (b) MERGE (a)-[:T]->(b)` created two). A `null` in a relationship's `MERGE` pattern now also matches an absent property, as it already did for nodes.
- **`=` and `<>` on dates, times, datetimes, durations and vectors were always false / true** in expressions, e.g. `RETURN date('2024-01-01') = date('2024-01-01')`, `x IN [date(...)]` or a comparison after `WITH`. Filters answered directly from a node property were not affected.
- **Python: naive `datetime` values were read as local time** but returned as UTC; they are now UTC both ways. Microseconds are no longer rounded and dates before 1970 work on Windows.
- **Storage docs**: the `.grafeo` sidecar WAL is removed on a clean `close()`, not after every checkpoint. ([#364](https://github.com/GrafeoDB/grafeo/pull/364), [@teipsum](https://github.com/teipsum))

### Security

- Fixed RUSTSEC-2026-0190 (anyhow), RUSTSEC-2026-0186 (memmap2), RUSTSEC-2026-0204 (crossbeam-epoch), RUSTSEC-2026-0258 (h2) and RUSTSEC-2026-0285 (rustls), and replaced two yanked crates (chacha20, der).
- **Python bindings on PyO3 0.29**, fixing RUSTSEC-2026-0176 and RUSTSEC-2026-0177. No Python API changes.

### Dependencies

- Arrow and Parquet 59, aes-gcm 0.11, comfy-table 8, tikv-jemallocator 0.7 and hf-hub 1.0, among others ([#396](https://github.com/GrafeoDB/grafeo/pull/396)). The `embed` feature now downloads models through hf-hub's new client; models already in the Hugging Face cache are reused.

---

Thanks to [@teipsum](https://github.com/teipsum) for six PRs and the detailed reports behind them, to [@temporaryfix](https://github.com/temporaryfix) for [#346](https://github.com/GrafeoDB/grafeo/pull/346), [#349](https://github.com/GrafeoDB/grafeo/pull/349) and [#350](https://github.com/GrafeoDB/grafeo/pull/350) and the root-cause analysis on [#335](https://github.com/GrafeoDB/grafeo/issues/335), to [@jakeboone02](https://github.com/jakeboone02) for the Gremlin predicates, to [@jarmen423](https://github.com/jarmen423) for the HNSW fix, and to [@stiff](https://github.com/stiff), [@halaharvi](https://github.com/halaharvi), [@GanbaruTobi](https://github.com/GanbaruTobi) and [@cuongvo](https://github.com/cuongvo) for their reports. The filter, index and `MERGE` fixes come from reports by the Deriva project.

## [0.5.42] - 2026-05-04

End-to-end tiered storage: section data (LPG, RDF Ring, vector topology) can spill to mmap-backed disk under memory pressure or explicit configuration, with per-section tier overrides, introspection, and reload. Plus per-block columnar zone maps for selective range scans, paged HNSW topology, packed RDF Ring on disk, a WAL overlay for mutating mmap'd compact stores and a streaming top-K operator that fuses `ORDER BY ... LIMIT` into a single bounded-heap pass.

### Added

- **Per-section storage tier configuration**: `Config::with_section_tier(SectionType, TierOverride)` pins individual sections to RAM or disk. `ForceDisk` spills at db open; `ForceRam` is hard-enforced (skipped in every spill loop). `Auto` (default) defers to the buffer manager.
- **`db.storage_tiers()` introspection**: returns a map of section type to current tier (`InMemory` / `OnDisk` / `Uninitialized`). New `MemoryConsumer::current_tier` trait method backs it with authoritative state.
- **`db.reload_eligible(target_fraction)`**: brings spilled sections back into RAM in priority order, stopping when projected usage exceeds the target. Returns the count reloaded.
- **Python bindings for tier control**: `GrafeoDB(path, section_tiers={'VectorStore': 'force_disk'})`, `db.storage_tiers()`, `db.reload_eligible()`. Eight new pytest cases.
- **Paged HNSW topology (vector v2)**: `VectorStoreSection` switches from bincode to a packed `GVST` envelope with per-index `GTOP` paged topology. `MmapTopology` serves neighbor lookups directly from `Bytes` slices; `HnswIndex` dispatches search through `TopologyBackend { Heap, Mmap }`. Heap drops >10x under mmap, recall is bit-identical.
- **Packed RDF Ring (ring v2)**: bincode `RdfRingSection` replaced by a `GRFR` envelope (sorted term dictionary + three packed wavelet trees + two permutations + CRC32). `swap_to_mmap` shares refcounted `Bytes` slices from the spill mmap.
- **Per-block columnar zone maps + iterator bounds**: LPG compact-store columns lay out as 4 KiB blocks with per-block min/max. `find_in_range_iter` skips blocks via zone maps; `RangeScanOperator` streams matches into the push pipeline. Large speedups on selective range scans.
- **WAL overlay for mutable mmap'd LPG**: when the compact base is `OnDisk`, mutations route to a live `LpgStore` overlay; periodic merge folds it back via `LayeredStore::merge_overlay_in_place`. New `merge_guard` makes concurrent reads + writes + merges race-free. Persistent file + spilled base + overlay mutations round-trip across restarts.
- **`SectionType::OverlayDeletions`**: persists `LayeredStore`'s deletion log so deletions of base entities survive close/reopen without an explicit `compact()`. Omitted from the container directory when empty. Marked `required: false`; meaningful once the directory parser learns to skip non-required unknowns (planned for 0.5.43).
- **`tracing` events on tier transitions** (with `tracing` feature): info events under `grafeo::buffer` and `grafeo::tier` for spill, reload, and ForceDisk applications.
- **Storage Tiers documentation page**: `docs/architecture/memory/storage-tiers.md` covering tiers, overrides, introspection, reload, and tracing conventions.
- **`PageFetcher` trait + `MmapPageFetcher` impl**: indirection layer that lets sections receive paged byte access without knowing the source, opening a future swap to vmcache or an explicit pager.
- **Streaming top-K operator** (`TopKOperator`): bounded-heap of size k, O(k) memory regardless of input cardinality, ~12x faster than the unfused `Sort` + `Limit` at N=1M. Planner fuses literal `LIMIT k` over `Sort` into a single physical operator; vector/text top-K still takes precedence and PROFILE-mode plans bypass the fusion for entry-count parity. ([#326](https://github.com/GrafeoDB/grafeo/pull/326), [@temporaryfix](https://github.com/temporaryfix))
- **`var.prop IN [literals]` property-index fast path**: per-value index lookups unioned via `NodeListOperator`, deduped, label/MVCC-filtered. ~56x speedup on `WHERE id IN $ids` against a snapshot-loaded database. ([#326](https://github.com/GrafeoDB/grafeo/pull/326), [@temporaryfix](https://github.com/temporaryfix))
- **`LogicalOperator::map_children`**: child-recursive optimizer passes descend without enumerating every variant.

### Changed

- **Vector store and RDF Ring section formats bumped to v2** (paged `GVST` and packed `GRFR` envelopes). Existing v1 bincode files keep loading via magic-byte detection and upgrade to v2 on the next checkpoint.
- **`TierOverride::ForceDisk` enforcement is now targeted**: previously triggered `spill_all()` for every consumer; now `spill_consumer_by_name(...)` per matching section, so unrelated consumers stay InMemory.
- **Filter pushdown extended through `Filter`, `LeftJoin`, `Apply`, `Union`, `Unwind`**: predicates inside `OPTIONAL MATCH` and correlated subqueries now reach the scan. New pre-pushdown pass propagates filter predicates across `LeftJoin` shared-variable boundaries so the right-side subtree of an OPTIONAL MATCH picks up the same `WHERE` constraints as the main `MATCH` (~8x on `feed.hydrate`-shaped queries). Sibling `Filter` commute is gated by a variable-scope check so predicates over path variables like `LENGTH(p) >= 1` don't push past a label filter into a subtree where the path isn't yet bound. ([#326](https://github.com/GrafeoDB/grafeo/pull/326), [@temporaryfix](https://github.com/temporaryfix))

### Fixed

- **`MERGE ... ON CREATE/ON MATCH SET` could not reference the MERGE variable** (#317): expressions like `ON MATCH SET c.description = coalesce(c.description, 'fallback')` failed at the binder, and any non-trivial action expression that did pass through was silently lowered to `Null`. Binder now scopes the MERGE variable into ON CREATE / ON MATCH (per ISO/IEC 39075:2024 §15.5); planner emits a `PropertySource::Expression` for action expressions; operators evaluate them against an augmented row containing the merged entity. Reported by [@Fraenkstan](https://github.com/Fraenkstan).
- **`TierOverride::ForceRam` was silently a no-op**: prior versions accepted the config but the buffer manager spilled `ForceRam` consumers anyway under pressure. The spill loop now consults a `force_ram_consumers` set and skips matching consumers in `run_eviction_internal`, `spill_all`, and `spill_consumer_by_name`.
- **Persistent reopen lost the compact base after `compact()`**: directory parser had no `SectionType::CompactStore` arm and `load_from_sections` had no handler, so reopens fell back to a legacy path that surfaced as a checksum mismatch. New `extract_compact_base` + `wire_layered_after_load` helpers rebuild the LayeredStore and consumer wiring on open.
- **Concurrent merge could lose writes**: stress test with 4 readers + writer + merger lost 426/500 writes in one run. Fixed via `merge_guard: RwLock<()>` (mutators take read, merge takes write).
- **`GRAFEO-X001: snapshot checksum mismatch` opening v2 section files** ([#323](https://github.com/GrafeoDB/grafeo/issues/323), [#324](https://github.com/GrafeoDB/grafeo/pull/324)): `read_snapshot` was unconditionally a v1 reader and CRC'd zero bytes against the v2 directory CRC when the engine's open path fell through. Reader now early-returns on a v2 header (`snapshot_length == 0` with non-empty header), letting the engine's v2 dispatch take over. Reported by [@teipsum](https://github.com/teipsum) against an embedded production database.
- **Silent corruption masking in `read_section_directory`** (#323 follow-up): the v2 directory parser swallowed `from_bytes` errors with a wildcard, routing truncated directories and torn-page writes into the v1 read logic and surfacing as a misleading snapshot-checksum error. Parser now propagates errors with the failing offset, treats "v2 header but file too short" as an error rather than a v1 fallback, and verifies the directory page CRC. Regression tests cover both paths.
- **`LayeredStore` deletions silently reverted on reopen** (#323 follow-up): base nodes/edges deleted after `compact()` were tracked only in memory, so reopen made them reappear until the next `compact()`. New `OverlayDeletions` section persists the deletion log; open path seeds the layered store from it. Round-trip integration tests lock in the behaviour.
- **Per-query spill directory leak** (#323 follow-up): `<spill_path>/query_<id>/` directories were created per query and never removed; one production day accumulated 358 empty subdirectories. `SpillManager`/`AsyncSpillManager` now expose `with_owned_dir()` so `Drop` removes the directory non-recursively (preserving unexpected siblings).
- **`active_db_header` docstring drift**: the function picks the higher-iteration slot unconditionally; checksum validation lives in the readers. Doc rewritten to match.
- **Equality-scan regression from the Bytes-backed codec refactor**: `BitPackedInts`, `DictionaryEncoding`, and `ColumnCodec::{Float64,RawI64}` switched to a two-variant `Inline(Vec<T>)` / `Mapped(Bytes)` store so in-RAM builds keep native slice iteration and mmap loads stay zero-copy. Closes the 19-29% CodSpeed regression on `compact/find_nodes_by_property/{int_eq,dict_eq}`.
- **Property-index fast path silently disabled after `compact()`**: `LayeredStore::has_property_index` now delegates to the overlay (was using the trait default `false`). Snapshot-loaded databases stop falling back to the ~3.5x-slower label-first scan. ([#326](https://github.com/GrafeoDB/grafeo/pull/326), [@temporaryfix](https://github.com/temporaryfix))
- **`ORDER BY` against a `WITH` alias dropped by `RETURN`**: e.g. `WITH x AS s ... RETURN x ORDER BY s` failed with `Variable 's' not found` because the augmented-projection path skipped Variable sort keys. They now pass through alongside Property keys. ([#326](https://github.com/GrafeoDB/grafeo/pull/326), [@temporaryfix](https://github.com/temporaryfix))
- **`PROFILE` panicked on fused fast-path operators**: property/range/IN-list paths absorbed their child `NodeScan` into one physical op, leaving `build_profile_tree` short an entry. Affected paths now emit a synthetic `NodeScan` entry; the factorized expand-chain fusion is also gated under `PROFILE`. ([#326](https://github.com/GrafeoDB/grafeo/pull/326), [@temporaryfix](https://github.com/temporaryfix))

### Deprecated

- **`TieredStore` trait** (`grafeo_common::memory::buffer::TieredStore`): never implemented anywhere; the `Section` trait (with `swap_to_mmap` + `reload_to_ram`) plus `MemoryConsumer` cover the same lifecycle. Marked `#[deprecated(since = "0.5.42")]` and scheduled for removal in 0.6.0. The `StorageTier` enum it shipped alongside is kept.

---

Thanks to [@teipsum](https://github.com/teipsum) (Michael Lewis Cram) for reporting [#323](https://github.com/GrafeoDB/grafeo/issues/323) with byte-level analysis from a production embedded database, and for [#324](https://github.com/GrafeoDB/grafeo/pull/324)'s `read_snapshot` fix which lands cherry-picked with authorship preserved. The follow-up work in this release (stricter `read_section_directory` validation, durable `LayeredStore` deletions via the new `OverlayDeletions` section, and the per-query spill directory cleanup) addresses the deeper root causes the original report surfaced.

Thanks to [@temporaryfix](https://github.com/temporaryfix) for the top-K operator, IN-list fast path, LeftJoin filter propagation, and the cluster of fixes around `compact()` and PROFILE in [#326](https://github.com/GrafeoDB/grafeo/pull/326), reshaped to fit grafeo's `map_children` recursion pattern before merging.

## [0.5.41] - 2026-04-24

Compact-store correctness (post-`compact()` read path, signed integer round-trip), search procedures, disk-backed compact base, silent-hybrid-on-persistent-DB fix, memory introspection for RDF and CDC, and test-infrastructure hardening (proptest, persistent spec variants, CodSpeed CI).

### Added

- **`CALL grafeo.search.*` procedures**: first-class procedure entry points for text and vector search, with scalar similarity available as an expression in projections. Routes through the existing `GraphStoreSearch` surface so WAL/CDC wrappers and `LayeredStore` all work.
- **WASM transactions + `close()`**: explicit transaction API for the browser bindings, plus `close()` to release handles deterministically instead of waiting for GC.
- **Tamper-evident WASM snapshots**: `exportSnapshotSigned(key)` / `importSnapshotSigned(data, key)` wrap snapshots with a `GSN1` magic header and an HMAC-SHA256 tag over magic + payload, with 128 MiB input cap and constant-time verification. `importSnapshot()` refuses `GSN1`-prefixed payloads so the two entry points can't be confused.
- **Property-based round-trip coverage for `compact()`** (#303): proptest generates arbitrary LPG graphs and asserts equivalence across 28 GQL queries per case on a compacted vs fresh database. 128 cases by default, `PROPTEST_CASES=1024` for local investigation. Surfaced the two compact-store bugs fixed in this release (#301, #302).
- **Persistent spec-test variants** (#309): every `.gtest` case requiring `text-index` or `vector-index` now auto-generates a `_persistent` sibling that opens `GrafeoDB::open(tempdir)`, exercising the WAL-wrapped read path used by every on-disk session. 49 persistent variants land with this release.
- **CodSpeed continuous benchmark regression** (#304): all seven Criterion suites run under Callgrind on every PR via `cargo codspeed`, posting a diff vs `main` as a PR comment. Fork PRs skip cleanly; plain `cargo bench` continues to work unchanged.
- **`ColumnCodec::RawI64`** (#306): native signed 64-bit codec for columns containing at least one negative value, with i64 comparison in `find_eq` / `find_in_range` and signed zone maps. Non-negative columns continue to use the more compact `BitPacked` encoding.
- **wasm32 simd128 distance kernels** (#305): `std::arch::wasm32` implementations of all four HNSW distance metrics (dot product, squared Euclidean, cosine, Manhattan), 4.36x to 5.35x faster on 384-dim f32 vectors. Enabled by default for wasm32 builds via `.cargo/config.toml` (`target-feature=+simd128`); runtime requirement Chrome 91+ / Firefox 89+ / Safari 16.4+. Relaxed-simd FMA deliberately skipped: spec permits runtime-defined rounding, and wasmtime regresses vs plain add+mul.
- **RDF and CDC memory breakdown**: `db.memory_usage()` gains `rdf` (triple count, term dictionary, optional Ring index, named-graph count) and `cdc` (entity count, event count) blocks alongside the existing store/index/MVCC/cache totals. Feature-gated and skipped from JSON when empty.
- **CLI `:memory` meta-command**: prints the hierarchical memory breakdown in the REPL, omitting zero-valued and feature-disabled components.
- **Disk-backed compact base** (`compact-store + mmap` features): `CompactStoreTiered` wraps the columnar base in a two-state `InMemory` / `OnDisk` (mmap) machine. `compact()` registers a `CompactStoreConsumer` with the `BufferManager`; under memory pressure the base serialises to `<spill_path>/compact_base.grafeo` and `ArcSwap` publishes the fresh mmap-backed `Arc` through `LayeredStore`, so queries see no discontinuity and the old heap allocation drops.
- **Contributor docs for CDC, query planner, and MVCC visibility**: module-level `//!` guides covering the CDC event model and epoch relationship, the planner's rewrite and filter-pushdown ordering, and the `EpochId::PENDING` / visibility / `TransactionWriteTracker` flow.

### Changed

- **On-disk codec format extended**: databases written by 0.5.41+ may contain columns under the new `RawI64` discriminant (6). Earlier 0.5.4x binaries reject these with `unknown codec discriminant`. One-way format break, in line with the 0.5.35 precedent.

### Fixed

- **Post-`compact()` writes invisible to `MATCH`** (#307, closes #302): `LayeredStore` get/versioned/epoch/property/type/visibility methods now fall through to the overlay when the base doesn't recognise the id; `edges_from` / `neighbors` always consult the overlay so cross-layer edges surface. Results dedup by `EdgeId` to handle promoted edges.
- **Signed Int64 columns stringified after `compact()`** (#306, closes #301): negative-containing `Int64` columns were routed to `InferredType::Dict`, silently becoming `Value::String` (`WHERE n.num = 100` returned zero rows). Signed columns now use the new `RawI64` codec, preserving type and ordering through compaction.
- **Silent text/vector search on file-backed DBs** (#309, closes #308): `WalGraphStore` and `CdcGraphStore` fell through to the `GraphStoreSearch` trait defaults (all no-ops), so every index lookup on a `GrafeoDB::open()` session silently returned "no index." Both wrappers now delegate every `GraphStoreSearch` method to `self.inner`.
- **Cypher aggregate substitution inside CASE WHEN** (#300): aggregates wrapped in `CASE WHEN ... THEN sum(...) ...` now substitute the reduced value post-aggregation instead of leaving an unresolved reference.
- **VectorScan `k=None` risked HNSW overflow** (#299 follow-up): unbounded k was being passed as `usize::MAX`, degrading HNSW to full traversal and risking overflow in quantized rescore. The planner now bounds k to the label's node count via a new `nodes_by_label_count` trait method.
- **Native SIMD kernels read past `b` on mismatched slice lengths** (#312, closes #311): AVX2, SSE, and NEON kernels drove the main loop from `a.len()` and raw-pointer-loaded `b`, guarded only by a `debug_assert_eq!`. The four public `*_simd` dispatchers now assert length equality in release.
- **`rustls-webpki` 0.103.13**: clears RUSTSEC-2026-0104 (reachable panic in CRL parsing), pulled transitively via `hf-hub -> ureq -> rustls`.
- **GQL schema DDL: `CREATE GRAPH TYPE` bare references no longer corrupt the catalog** (#316): `NODE TYPE Person` and `EDGE TYPE KNOWS` inside a graph-type body are now treated as references to existing catalog entries per ISO/IEC 39075:2024, not as empty inline redeclarations. The previous behavior silently wiped `NOT NULL` and other property constraints on the referenced types. References to undefined types now error cleanly at `CREATE GRAPH TYPE` time.

### Dependencies

- `proptest` 1.x added as workspace dev-dep and enabled on `grafeo-engine` for property-based tests.
- `codspeed-criterion-compat` 3.x added as workspace dev-dep and enabled on `grafeo-common`, `grafeo-core`, `grafeo-storage`, `grafeo-engine`. Drop-in for Criterion; pass-through outside `cargo codspeed run`.
- `tempfile` added as a dev-dep on `grafeo-spec-tests` for the `_persistent` variants.
- `arc-swap` 1.x added to the workspace and enabled on `grafeo-core` under the `compact-store` feature, backing the `LayeredStore` base pointer for lock-free atomic swap.

---

Thanks to [@temporaryfix](https://github.com/temporaryfix) for substantial work this cycle: the two compact-store correctness fixes (#306, #307) and the property-based suite that surfaced them (#303), the hybrid-on-persistent fix (#309), the Cypher CASE aggregate fix (#300), the VectorScan k bounding follow-up to #299, the native SIMD safety assert (#312, closes #311), CodSpeed benchmark CI (#304), and the wasm32 simd128 distance kernels (#305).

## [0.5.40] - 2026-04-20

Unified hybrid queries (graph + vector + text), lazy streaming results, structured Python errors, catalog hierarchy hardening, and compact-store fixes.

### Added

- **Unified hybrid queries**: `text_score()` and `text_match()` usable as filter expressions, with planner pushdown of score predicates to `TextScan` / `VectorScan` operators, compound AND/OR joins, top-K recognition, and score projection. Inspired by [#287](https://github.com/GrafeoDB/grafeo/pull/287) ([@temporaryfix](https://github.com/temporaryfix)); reimplemented via the `GraphStoreSearch` subtrait.
- **BM25 text scan operator**: `TextScanOperator` with top-K and threshold modes. `InvertedIndex` gains `score_document`, `search_with_threshold`, `bm25_term_score`. ([#287](https://github.com/GrafeoDB/grafeo/pull/287), [@temporaryfix](https://github.com/temporaryfix))
- **Native Float64 and Float32Vector codecs**: CompactStore stores them directly instead of falling back to dictionary encoding. Mixed `Int64+Float64` columns coalesce to Float64. ([#286](https://github.com/GrafeoDB/grafeo/pull/286), [@temporaryfix](https://github.com/temporaryfix))
- **Streaming query results** (experimental): `Session::execute_streaming` returns a `ResultStream` that pulls one `DataChunk` at a time, bounded memory regardless of result-set size. Exposed across bindings: Python `execute_lazy()`, Node.js `executeStream()`, C# `ExecuteStream()`, Dart `executeStream()`, and Go and C FFI equivalents. Rejects mutations, EXPLAIN/PROFILE, session commands, and push-only plans.
- **Python `GrafeoError` exception**: subclass of `RuntimeError` carrying `error_code` (`"GRAFEO-Q001"`) and `is_retryable`. Legacy `except RuntimeError:` paths keep working.
- **Error codes reference**: user-guide page documenting every `GRAFEO-*` code, retry semantics, and a Python retry-loop sample.
- **Catalog hierarchy docs** (ISO/IEC 39075): user-guide page covering schemas, named graphs, session state, isolation, and cross-schema transactions.

### Changed

- **`DatabaseStats.memory_bytes` reflects the full heap breakdown**: now equals `memory_usage().total_bytes` (store + indexes + MVCC + caches + string pools + buffer manager) instead of just buffer-manager-tracked bytes.
- **Schema and graph names reject `/`**: `CREATE SCHEMA` / `CREATE GRAPH` now fail on names containing `/`, which Grafeo uses internally as the compound `schema/graph` storage-key separator.

### Fixed

- **Multi-schema transaction atomicity**: `SESSION SET SCHEMA` mid-transaction no longer loses pre-switch writes on COMMIT. Fix centralizes "touched graph" tracking inside the session setters so every active-key change is recorded.
- **Commit failure auto-rollback**: a failed COMMIT now discards pending writes and returns the session to a clean state, instead of leaving the transaction in-flight with uncommitted writes still visible.
- **Parser keyword anti-pattern**: `try_accept_keyword` helpers fix four `CREATE CONSTRAINT ... FOR`, `ON REPLACE`, and similar sites where identifier-fallback tokenization accepted the wrong keyword.
- **Vector strict pushdown boundary leak**: `euclidean_distance(...) < t` and `manhattan_distance(...) < t` now correctly exclude rows at exactly the threshold; strict comparisons attach a residual filter above the vector scan, which was previously dropped.
- **MERGE index lookup**: `MERGE (n:Label {prop: value})` now uses property indexes when available, eliminating O(n) scan on large graphs. ([#288](https://github.com/GrafeoDB/grafeo/issues/288))
- **Index and search after `compact()`**: ~26 vector/text index methods no longer panic with "no built-in LpgStore" or silently return empty results. ([#286](https://github.com/GrafeoDB/grafeo/pull/286), [@temporaryfix](https://github.com/temporaryfix))
- **`LayeredStore` new-node visibility**: `get_node` / `get_node_property` fall back to the overlay for nodes added after `compact()`. ([#286](https://github.com/GrafeoDB/grafeo/pull/286))
- **Named graphs across `compact()` / `recompact()`**: graphs existing before compaction are carried into the new overlay; `list_graphs`, `drop_graph`, `create_graph`, `set_current_graph` see them.
- **Layered scan lock holding**: `nodes_by_label` acquires `dirty_node_ids` once per scan instead of re-locking in the chunk loop. ([#278](https://github.com/GrafeoDB/grafeo/pull/278), [@temporaryfix](https://github.com/temporaryfix))

## [0.5.39] - 2026-04-16

Block-STM conflict partitioning, push-based query execution, AES-256-GCM encryption at rest, runtime metrics with Prometheus export, and a writable layered compact store.

### Added

- **Block-STM conflict partitioning**: groups conflicting transactions into disjoint clusters for parallel re-execution.
- **Encryption at rest** (`encryption` feature): AES-256-GCM for WAL records and `.grafeo` sections. Password-based (Argon2id) or raw-key setup. Zero overhead when disabled.
- **Push-based pipeline execution**: filter, sort, aggregate, limit, and distinct queries execute through a push pipeline, reducing per-row overhead.
- **Runtime metrics** (`metrics` feature): query, transaction, session, cache, and GC counters with Prometheus text export. Python `db.metrics()` / `db.metrics_prometheus()` and Node.js equivalents.
- **C# enterprise APIs**: schema management, backup/restore, compact, projections, CDC toggle, plan cache. `IGrafeoDB` and `ITransaction` interfaces for DI.
- **Resource limits**: default 30-second query timeout (`Config::with_query_timeout()`), 16 MiB property value size limit (`max_property_size`), HNSW `max_elements` bound.
- **Layered store** (`compact-store` feature): `compact()` produces a writable two-layer store (columnar base + overlay) instead of a read-only snapshot. `recompact()` merges the overlay back. Versioned section format with CRC32 integrity and ID-preserving builds.
- **WAL benchmarks**: Criterion benchmarks for write throughput, batch commit, and recovery replay.

### Changed

- **`compact()` is now non-destructive**: creates a writable layered store instead of converting to read-only mode.
- **Cast clippy lints re-enabled**: `cast_possible_truncation`, `cast_sign_loss`, `cast_possible_wrap` promoted to `warn` workspace-wide.
- **Leaner WASM builds**: removed `grafeo-storage`, `crc32fast`, `anyhow` from WASM targets. Binary size: 650 KB gzipped. CI threshold: 660 KB warn, 700 KB fail.
- **Expand locality optimization**: sorts input chunks by source node ID before adjacency lookups on large traversals.
- **CI hardening**: MSRV verification (1.91.1), typos check, supply-chain audit as required status check, benchmark regression gating for core paths, Node.js matrix reduced to 22/24.
- **Release pipeline hardening**: explicit publish errors, pre-publish version consistency gate. Removed stale `deny.toml` skips, updated `rustls-webpki` (RUSTSEC-2026-0098).

### Fixed

- **SSI validation race**: concurrent commits could miss read-write conflicts due to a gap between state update and epoch recording. Both locks now held atomically.
- **Transaction lock ordering**: consistent write-lock ordering in `commit()` and `gc()`, eliminating a potential deadlock from the previous read-then-upgrade pattern.
- **EXPLAIN/PROFILE nesting bypass**: recursive EXPLAIN/PROFILE in GQL and Cypher now counts toward the 128-level nesting limit.
- **Session commit atomicity**: `touched_graphs` clone-then-clear replaced with atomic `mem::take()`.
- **WAL encryption nonces**: fixed reuse on restart, collisions across sections, and u64-to-u32 truncation. Old log file now fsynced before rotation.
- **HKDF key derivation**: added domain-separation salt, preventing cross-protocol key reuse.
- **Parser overflow hardening**: integer overflow in Cypher, SQL/PGQ, Gremlin, GraphQL now returns errors instead of silently producing `0`. Float overflow (`1e999`) in GraphQL rejected.
- **Numeric cast safety**: arena allocator, block serializer, buffer manager, DPccp optimizer, temporal constructors, and `toInteger()` all use checked arithmetic instead of unchecked casts.
- **DPccp join optimizer**: fixed `BitSet` overflow for 64+ relations, added 100K iteration budget to prevent stall on large joins.
- **DISTINCT hash collisions**: content-based hashing for List, Map, Vector, and Path values.
- **Parameters in subqueries**: `$param` inside `EXISTS`/`COUNT`/`VALUE` subqueries now substituted correctly. ([@temporaryfix](https://github.com/temporaryfix/grafeo/pull/2))
- **SHACL SPARQL injection**: IRI validation prevents breakout via crafted `$this` values.
- **CDC history without permission**: now requires RBAC read permission.
- **SIMD and arena checks**: promoted debug-only vector length and alignment validation to release builds.
- **Buffer manager TOCTOU race**: replaced non-atomic check-then-allocate with `compare_exchange` loop.
- **RDF dictionary panic**: graceful error on u32::MAX entry overflow instead of panic.
- **Windows memory detection**: reads actual physical memory instead of falling back to 1 GB.
- **Python `execute_sql` language mismatch**: standardized to `"sql"` across all bindings.
- **Gremlin `range(5, 2)` overflow**: returns error instead of panic when end < start.

## [0.5.38] - 2026-04-13

Hardening, ISO compliance, and vector search improvements driven by persona-based exploratory testing. Parser security limits prevent stack overflow attacks, all six query languages gain EXPLAIN support, Unicode identifiers bring GQL closer to ISO 39075, and quantized vector indexes cut memory usage up to 4x for large embedding workloads.

**Breaking:** `QueryBuilder.param()` now raises `ValueError` on unsupported types instead of silently dropping them: code that relied on silent fallthrough will see exceptions and should fix the type conversion. Parser error messages now include a language prefix (e.g., `[GQL] Unexpected token`): code that pattern-matches on error strings may need updating. SPARQL `SERVICE` clauses now return an explicit error instead of silently executing the inner pattern against the local store: queries that appeared to work but returned incorrect results will now fail with a clear message. SPARQL property path `+`/`*` expansion depth raised from 10 to 50: queries on deep hierarchies will return more complete results, which may increase result set sizes and execution time.

### Added

- **Quantized vector indexes**: `create_vector_index()` accepts `quantization` parameter (`"scalar"`, `"binary"`, `"product"`) for 4x memory reduction on large vector datasets. `VectorIndexKind` enum unifies plain and quantized indexes throughout the engine. All bindings (Python, Node.js, WASM, C) updated.
- **EXPLAIN/PROFILE for all 6 query languages**: Gremlin, GraphQL, and SQL/PGQ now support `EXPLAIN` and `EXPLAIN ANALYZE` prefix, matching existing GQL, Cypher, and SPARQL support. Python `explain()`, `explain_cypher()`, `explain_sql()`, `explain_gremlin()` convenience methods added.
- **Unicode identifiers**: GQL, Cypher, and SQL/PGQ parsers now accept Unicode letters in identifiers (e.g., `CREATE (:人物 {名前: 'Alix'})`), per ISO GQL 39075. Gremlin and GraphQL already supported this.
- **Unicode string escapes**: `\uXXXX` (4-digit BMP) and `\UXXXXXXXX` (8-digit full range) escape sequences in string literals across all query languages.
- **CONSTRUCT output serialization**: Python `QueryResult.to_ntriples()` and `to_turtle()` methods for SPARQL CONSTRUCT results.
- **NetworkX ID round-tripping**: `from_networkx()` preserves original node IDs via `_networkx_id` property, `to_networkx()` restores them. Returns a node mapping dict.
- **GQL `!=` operator**: accepted as alias for `<>` (not-equal comparison).

### Changed

- **Parser error messages now identify the language**: all 6 parsers prefix errors with `[GQL]`, `[Cypher]`, `[SPARQL]`, `[Gremlin]`, `[GraphQL]`, `[SQL/PGQ]`.
- **SPARQL property path depth raised to 50**: `+`/`*` paths now expand to 50 hops (up from 10), covering most real-world taxonomies and org charts.
- **`QueryBuilder.param()` raises `ValueError`**: previously silently dropped unsupported types, now raises with a descriptive message.
- **`execute_async()` documentation**: docstring now explains that it uses `spawn_blocking` (releases GIL, uses thread pool, not truly non-blocking I/O).

### Fixed

- **Parser recursion depth limits**: all 6 parsers now enforce a 128-level nesting limit, preventing stack overflow on deeply nested malicious input (DoS vector).
- **SPARQL SERVICE clause returned wrong results silently**: now returns an explicit error instead of executing the inner pattern locally.
- **GQL integer overflow produced confusing errors**: overflow on integer literals now reports the value and valid i64 range.
- **NetworkX `in_degree()` was O(V*E)**: replaced full-graph scan with direct adjacency index lookup.
- **`AsyncQueryResult` missing `nodes()`/`edges()`**: entity extraction now runs post-`spawn_blocking`, matching sync `QueryResult`.
- **RDF blank node collisions across imports**: Turtle parser now prefixes blank node IDs per-import (`_:imp{N}_b0`), preventing cross-file collisions.
- **Incremental backup always failed after full backup** (#267): the backup cursor stored the active WAL file's sequence without rotating, so post-backup writes stayed invisible to incremental. Both `backup_full` and `backup_incremental` now rotate the WAL after completing, ensuring new writes land in a file the next incremental will pick up.
- **Edge variables in multi-hop queries returned as raw IDs** (#268): `plan_expand_chain` and `plan_factorized_aggregate` did not register edge columns in the planner's tracking set, causing RETURN to emit `NodeResolve` instead of `EdgeResolve`. Edge variables now resolve to full maps with `_id`, `_type`, `_source`, `_target`, and properties.
- **Arrow/DataFrame export dropped user properties named `source`/`target`/`id`/`type`** (#272): structural columns in `edges_to_arrow()`, `edges_df()`, `nodes_to_arrow()`, and `nodes_df()` collided with user property names, silently dropping them. Structural columns are now underscore-prefixed (`_id`, `_type`, `_source`, `_target`, `_labels`) to match the engine's `edge_to_map()`/`node_to_map()` convention. **Breaking:** code referencing `df["source"]` must change to `df["_source"]`.
- **Weighted hybrid search inverted vector ranking**: `hybrid_search()` with `fusion="weighted"` applied min-max normalization to raw vector distances, causing the farthest node to score highest. Vector distances are now negated before fusion so that closer vectors rank higher.

### Documentation

- **Search score conventions**: new table in the Vector Search guide clarifying return value semantics across all search methods (`vector_search` returns distances, lower = better; `hybrid_search` returns fusion scores, higher = better; `mmr_search` returns distances in MMR selection order; `text_search` returns BM25 scores, higher = better).
- **Text Search guide**: new dedicated page covering BM25 index creation, searching, auto-sync behavior, and when to rebuild.
- **Hybrid Search guide**: new dedicated page covering RRF vs weighted fusion, prerequisites, graceful degradation, and the common pitfall of treating fusion scores as distances.
- **MMR Search guide**: new dedicated page covering Maximal Marginal Relevance parameters, lambda tuning, and when to use MMR vs vector search.
- **Index auto-sync clarified**: `rebuild_vector_index()` and `rebuild_text_index()` docs now explain that indexes auto-sync on `set_node_property()` and batch operations; explicit rebuild is rarely needed. Updated across Rust doc comments, Python/Node.js binding docstrings, and API reference pages.

## [0.5.37] - 2026-04-12

RDF Semantic Web overhaul with improved SPARQL support, RDF performance improvements and SHACL validation.

### Added

- **SPARQL compliance pass**: spec gaps closed. `CONSTRUCT`, `BIND`, `OPTIONAL`, `MINUS`, `UNION`, `FILTER`, `EXISTS`/`NOT EXISTS`. Named graph CRUD and SPARQL UPDATE. Composite indexes (SP, PO, OS) for O(1) multi-bound lookups. new W3C tests.
- **Ring Index planner** (`ring-index`): wavelet-tree compact triple index wired into SPARQL planner. Leapfrog WCOJ for multi-way star joins, hash join fallback when LANG/DATATYPE columns needed.
- **Ring Index persistence**: bincode serialization with post-load invariant validation. `RdfRingSection` persists to `.grafeo` container, eliminating rebuild on restart.
- **Dictionary encoding infrastructure**: `TermDictionary` maps terms to u32 IDs. `DictResolveOperator` resolves at result boundaries. Built lazily, invalidated on mutation.
- **COUNT(\*) fast paths**: O(1) for unbound scans via `store.len()`, O(log sigma) for bound patterns via Ring Index.
- **RDF query optimizer**: per-predicate cardinality estimates, cached statistics, cost-based join reordering.
- **SPARQL EXPLAIN / EXPLAIN ANALYZE**: physical plan tree without executing, or profiled execution with per-operator timing. Python `explain_sparql()` binding.
- **SHACL validation** (`shacl`): W3C Shapes Constraint Language with all 28 Core constraint types, SHACL-SPARQL (`sh:sparql`), 7 property path types with cycle detection, `ValidationReport` with `to_triples()` RDF materialization. `session.validate_shacl(shapes_graph)` in Rust, `db.validate_shacl("graph")` in Python. In `rdf` persona and `server` profiles.
- **Arrow bulk export** (#260): `nodes_to_arrow()`/`edges_to_arrow()` (pyarrow Table), `nodes_to_polars()`/`edges_to_polars()` (Polars DataFrame), `nodes_to_pandas()`/`edges_to_pandas()` (pandas DataFrame via Arrow). Builds RecordBatch in Rust, serializes to IPC: ~10-100x faster than per-element `nodes_df()`/`edges_df()` at scale. Existing `nodes_df()`/`edges_df()` auto-use the Arrow fast path when pyarrow is available.

### Changed

- **RDF store indexes upgraded to `foldhash`**: replaced `ahash` with `foldhash::fast::RandomState` for all RDF HashMap indexes.
- **`TxId` renamed to `TransactionId`**: consistent naming across the codebase.

### Fixed

- **Incremental backup could skip WAL records**: backup cursor was not advanced, causing duplicate replay on restore (#258).
- **File manager leaked temp files on checkpoint failure**: temp files now cleaned up in the error path (#258).

## [0.5.36] - 2026-04-11

Authentication at engine level with RBAC, per graph access grants and several query language improvements.

### Added

- **Role-based access control**: `Identity`, `Role` (`Admin`, `ReadWrite`, `ReadOnly`), and `StatementKind` types for scoping sessions to specific permission levels. `db.session_with_identity(identity)` creates a session bound to an identity, `db.session_with_role(role)` is a convenience shorthand. Permission checks run after parsing but before execution across all query languages (GQL, Cypher, Gremlin, GraphQL, SQL/PGQ, SPARQL). No credentials or crypto at this layer: the caller is trusted to assign the correct role.
- **Graph projections**: read-only filtered views of a graph store via `ProjectionSpec` and `GraphProjection`. Filter by node labels and edge types to create virtual subgraphs for algorithms and queries. Manage with `create_projection()`/`drop_projection()`/`list_projections()` in Rust, Python, Node.js, WASM, and C. GQL syntax: `CREATE PROJECTION name LABELS (...) EDGE_TYPES (...)`, `DROP PROJECTION name`, `SHOW PROJECTIONS`.
- **Gremlin `repeat().times()`/`.emit()`**: parse and execute `repeat(out()).times(n)` for fixed-depth traversal and `repeat(out()).emit()` for all-depths traversal. Maps to the existing `VariableLengthExpand` operator. `until()` predicates, `path()`, `simplePath()`, and `loops()` remain pending.
- **CSV/JSON Lines import**: CLI `grafeo import csv`/`grafeo import jsonl` commands, Python `import_csv()`/`import_jsonl()`, Node.js `importCsv()`/`importJsonl()`.
- **Per-graph access grants**: `Grant` type scopes an identity's access to specific named graphs. `Identity::with_grants([Grant::new("social", Role::ReadWrite)])` restricts access to listed graphs only. `USE GRAPH`, `CREATE GRAPH`, `DROP GRAPH` enforce grants when present. Empty grants = unrestricted (backward compatible).

### Changed

- **Unified aggregate accumulator**: push-based aggregate operator now uses the same `AggregateState` as the pull-based operator, gaining support for all 30+ aggregate functions (COLLECT, LAST, STDEV, percentiles, regression, etc.) that previously returned NULL in push mode.
- **`session_read_only()` deprecated**: use `session_with_role(Role::ReadOnly)` instead. The old method remains as an alias.

### Fixed

- **Release workflow missing `grafeo-storage`**: the crate publish sequence now includes `grafeo-storage` before `grafeo-engine`, fixing cascading publish failures.
- **Permission bypass in parameterized queries**: `_with_params` methods used a text heuristic to gate write permissions, which had false negatives for languages like GraphQL. Restricted identities now use plan-based mutation detection.
- **Projection `neighbors()` ignored edge-type filter**: neighbors connected via excluded edge types were incorrectly returned.
- **Projection `edge_type()` leaked hidden edges**: edges whose endpoints were excluded by label filtering could still have their type queried.
- **Spill serialization dropped DISTINCT semantics**: DISTINCT aggregate variants are now serialized via finalized-value fallback to avoid corrupting results after reload.
- **Gremlin `times()` accepted negative values**: negative loop counts silently wrapped to huge values, now returns a parse error.
- **Gremlin nested repeat modifiers**: `.times()`/`.until()`/`.emit()` now work inside `union()`, `coalesce()`, and other nested traversals.
- **Projections retained stale store after `compact()`**: `compact()` now clears all projections to prevent stale data and memory leaks.
- **`rand` RUSTSEC-2026-0097**: updated to 0.10.1.

## [0.5.35] - 2026-04-11

Breaking: `QueryResult.rows` is now private (use `rows()`/`into_rows()`), all public enums are `#[non_exhaustive]` (add `_ =>` arms), old feature profiles (`embedded`, `browser`, `server`, `full`) are deprecated in favor of persona-based profiles (`lpg`, `rdf`, `analytics`, `ai`, `edge`, `enterprise`) and the on-disk storage format changed from bincode blobs to block-based sections (databases created with 0.5.34 or earlier must be re-created).

### Added

- **Persona-based feature profiles**: new named profiles `lpg`, `rdf`, `analytics`, `ai`, `edge`, `enterprise` describe use cases instead of deployment targets. Compose them freely: `features = ["lpg", "ai"]` for a graph app with search, `features = ["rdf", "analytics"]` for a knowledge graph with algorithms. Old profiles (`embedded`, `browser`, `server`, `full`) remain as deprecated aliases with unchanged behavior, scheduled for removal in 0.7.0.
- **Python named graph management**: `create_graph()`, `drop_graph()`, `list_graphs()`, `set_graph()`/`reset_graph()`/`current_graph()`, `set_schema()`/`reset_schema()`/`current_schema()` ([#241](https://github.com/GrafeoDB/grafeo/issues/241), [#243](https://github.com/GrafeoDB/grafeo/pull/243) by [@Michaelzag](https://github.com/Michaelzag))
- **Python per-transaction CDC override**: `begin_transaction_with_cdc(True|False)` ([#242](https://github.com/GrafeoDB/grafeo/issues/242), [#244](https://github.com/GrafeoDB/grafeo/pull/244) by [@Michaelzag](https://github.com/Michaelzag))
- **Arrow IPC export** (`arrow-export`): zero-copy export to Arrow IPC for DuckDB, Polars, pandas, DataFusion interop
- **GEXF + GraphML export**: graph interchange for Gephi, Cytoscape, NetworkX, yEd, igraph. CLI `--export-format gexf|graphml`
- **Section-based container format**: `.grafeo` files use a section directory with checksummed, independently addressable sections. Checkpoint writes only dirty sections, recovery loads in parallel.
- **`grafeo-storage` crate**: persistence I/O extracted from `grafeo-adapters`. `grafeo-core` and `grafeo-storage` are now siblings (both depend only on `grafeo-common`).
- **Unified flush model**: checkpoint, `CHECKPOINT`, and memory-pressure eviction share one code path
- **Regression + memory benchmarks**: 11 Criterion benchmarks with per-benchmark thresholds, 5 memory benchmarks with CI bounds checking
- **Section serializers**: Vector Store (HNSW topology) and Text Index (BM25 postings) persist to container, eliminating index rebuild on open
- **Per-section memory config**: `SectionMemoryConfig` with `max_ram` caps and `TierOverride` per section type
- **Mmap for index sections**: zero-copy read via `memmap2`, CRC-verified, cross-platform lifecycle
- **BufferManager section consumers**: sections register as `MemoryConsumer`s for accurate pressure tracking
- **Periodic checkpoint timer**: background flush at `Config::checkpoint_interval`, bounds WAL size
- **Container format spec**: `docs/architecture/storage/container-format.md`
- **Vector spill to disk**: vector columns drain to `MmapStorage` under memory pressure, search reads transparently from mmap
- **BufferManager spill integration**: eviction calls `spill()` on consumers after in-memory eviction exhausted
- **PropertyColumn eviction**: `drain_values()`, `evict_values()`, `restore_values()` with `spilled` flag
- **Block-based LPG section format (v2)**: replaces bincode blob with a structured layout: string table, packed node/edge arrays, columnar property blocks, label assignments, per-block CRC. Enables mmap for data sections.
- **Block-based RDF section format (v2)**: replaces bincode with string-table-deduplicated triple storage, per-block CRC, named graph sub-sections.
- **WAL overlay**: in-memory mutation layer (`WalOverlay`) for tracking inserts, updates, deletes on top of mmap'd base data. Supports drain/clear for checkpoint merge.
- **TieredStore trait**: `StorageTier` enum (InMemory, OnDisk, Uninitialized) and `TieredStore` trait defining `persist()`, `open_mmap()`, `reload_to_ram()` lifecycle in `grafeo-common`.
- **CDC retention and eviction**: `CdcRetentionConfig` with `max_epochs` and `max_events` limits. `CdcLog` implements `MemoryConsumer` for BufferManager-driven eviction. Pruning hooks into MVCC GC cycle. ([#250](https://github.com/GrafeoDB/grafeo/issues/250))
- **EpochAdvance WAL record**: new `WalRecord::EpochAdvance { epoch }` logged after each `TransactionCommit`. `is_metadata()` trait method on `WalEntry`. Enables epoch-bounded WAL replay for point-in-time recovery.
- **Incremental backup**: `backup_full()`, `backup_incremental()`, `restore_to_epoch()` on `GrafeoDB`. Backup manifest tracks the chain, backup cursor in WAL directory prevents premature log truncation. CLI commands: `grafeo backup full`, `grafeo backup incremental`, `grafeo backup status`, `grafeo backup restore-to-epoch`. Exposed in Python, Node.js, and C bindings.

### Changed

- **`VersionChain` uses `Vec` instead of `VecDeque`**: eliminates 4-slot minimum allocation per entity, reducing per-entity memory 14-31% ([#251](https://github.com/GrafeoDB/grafeo/issues/251))
- **Schema DDL types decoupled from GQL parser**: shared types (`SchemaStatement`, `PropertyDefinition`, etc.) moved to `query::schema` module, allowing Cypher to compile without the `gql` feature ([#234](https://github.com/GrafeoDB/grafeo/issues/234))
- **`QueryResult.rows` is now private**: use `rows()` for borrowed access, `into_rows()` for ownership, `push_row()`/`from_rows()` for construction
- **`#[non_exhaustive]` on 95 public enums**: downstream `match` must add `_ =>` wildcard arms
- **Python abi3 wheels**: single wheel per platform supports Python 3.12+
- **`rdf` feature renamed to `triple-store`**: deprecated `rdf` alias kept for one release, `rdf` now names the persona profile
- **`lpg` feature flag**: LPG model is now explicit in grafeo-core/engine/adapters, symmetric to `triple-store`
- **Crate restructure**: storage backends moved to `grafeo-storage`, `grafeo-adapters` is parser-only, `grafeo-core/src/storage/` renamed to `codec/`
- **Removed tokio from grafeo-core**: async spill moved to `grafeo-engine/src/execution/spill/`
- **CI**: benchmark job adds per-benchmark thresholds and baseline persistence on main

### Fixed

- **WAL not replayed on reopen**: data written via mutations was lost across restarts when no explicit checkpoint was called. Session commits now log `TransactionCommit` + `EpochAdvance` to WAL, and the close path only removes the sidecar WAL after verifying the checkpoint wrote data. ([#252](https://github.com/GrafeoDB/grafeo/issues/252))
- **CDC event log unbounded memory**: the CDC log stored every mutation with full property snapshots and never pruned. Added epoch-based and count-based retention (`CdcRetentionConfig`), integrated with BufferManager for memory-pressure eviction. ([#250](https://github.com/GrafeoDB/grafeo/issues/250))
- **`VecDeque::first_mut` compile error**: fixed to `front_mut()` in MVCC `VersionChain` (tiered-storage feature path)
- **Graph/schema context validation**: reject nonexistent targets, `drop_graph()` auto-clears active context ([#245](https://github.com/GrafeoDB/grafeo/issues/245), [#246](https://github.com/GrafeoDB/grafeo/pull/246) by [@Michaelzag](https://github.com/Michaelzag))
- **C binding `grafeo_reset_schema`**: propagates errors instead of silently discarding
- **WASM `setSchema`**: returns proper JS `Error` instead of plain string
- **CI benchmark `--save-baseline`**: scoped to Criterion crates only
- **Aggregate grouping hash collision**: wildcard arm now hashes `std::mem::discriminant` to distinguish future `Value` variants
- **`edges_df()`/`nodes_df()` column overwrite**: properties named after structural columns (`source`, `target`, `type`, `id`, `labels`) no longer silently replace them ([#254](https://github.com/GrafeoDB/grafeo/issues/254))

## [0.5.34] - 2026-04-07

Pre-RC hardening: query engine fixes from external integration testing, format stability, feature matrix CI.

### Added

- **GQL schema hierarchy** (ISO/IEC 39075 Section 4.2.5): `CREATE SCHEMA`/`DROP SCHEMA`, `SESSION SET SCHEMA`, full data isolation between schemas
- **Streaming RDF triple sink**: `TripleSink` trait with `BatchInsertSink` (bounded memory) and `CountSink` (dry-run)
- **Streaming Turtle/N-Triples load**: `load_turtle_streaming()`, `load_ntriples_streaming()` insert incrementally
- **Golden fixture tests**: snapshot v4, `.grafeo` file format, and WAL frame backward-read + byte-equality checks
- **Deterministic snapshot export**: nodes/edges/labels/properties sorted by ID/name for reproducible exports
- **Feature matrix CI**: per-profile build+test jobs (gql-only, gql+vector, gql+rdf, embedded, browser)
- **Serialization benchmarks**: snapshot export/import and `Value` bincode round-trip

### Changed

- **`LabelRegistry` combined lock**: merged `label_to_id` + `id_to_label` into one `RwLock<LabelRegistry>`, reducing write-path lock acquisitions
- **`#[non_exhaustive]` on 13 public enums**: future variants can be added without breaking semver
- **`missing_errors_doc`/`missing_panics_doc` lints enabled**: public functions now document error/panic conditions
- **MVCC types hidden**: `VersionChain`/`VersionInfo` re-exports marked `#[doc(hidden)]`

### Fixed

- **WAL sync counter race**: `fetch_sub` after sync instead of `store(0)`, preserving concurrent increments
- **Multi-aggregate extraction**: `sum(a) + count(b)` now extracts all aggregates
- **Mixed `WITH ... WHERE`/HAVING**: non-aggregate conjuncts stay as WHERE, aggregate parts become HAVING
- **`references_any` completeness**: all `LogicalExpression` variants handled
- **`CREATE SCHEMA` duplicate WAL record**: only logged when graph is actually created
- **`BatchInsertSink` zero batch_size**: defensive `max(1)` clamp
- **`delete_node_edges` self-loop**: deduped via `HashSet`, batch edge lock, batch adjacency lock
- **`cypher` feature needing `gql` dependency** ([#232](https://github.com/GrafeoDB/grafeo/issues/232), [#233](https://github.com/GrafeoDB/grafeo/pull/233) by [@Michaelzag](https://github.com/Michaelzag))
- **Node.js napi cfg-gated methods**: moved methods into per-feature `#[napi] impl` blocks
- **`BitPackedInts::from_bytes`**: `bits_per_value > 64` now returns `Err` instead of panicking
- **WAL `log_files`**: directory read errors now propagated instead of swallowed
- **Per-feature compilation**: missing cfg gates across `vector-index`, `rdf`, `mmap`, `regex`
- **Algorithm unreachable panics**: `expect("node in index")` replaced with `enumerate`/`let-else` in functions
- **Null property pattern matching**: `MATCH (n {key: null})` now matches nodes where the property is absent or explicitly null (MERGE and MATCH)
- **MERGE null key matching**: `MERGE (n:T {a: null, b: 'x'})` correctly finds existing nodes with absent/null `a`
- **SET += {key: null} removes property**: `SET n += {price: null}` now removes the property instead of keeping it as null
- **Negative LIMIT clamped to 0**: `LIMIT -1` returns empty result instead of raising a syntax error (GQL and Cypher)
- **i64 MIN literal parsing**: `-9223372036854775808` now parses correctly by folding `-<integer>` at parse time (GQL and Cypher)
- **NaN/Inf float literals**: `NaN`, `Inf`, `Infinity` recognized as IEEE 754 special float values (GQL and Cypher)
- **`nodes(p)` resolves to property maps**: `nodes(path)` now returns node maps with properties instead of raw Int64 IDs, enabling `[n IN nodes(p) | n.name]`
- **Cyclic VLP pattern matching**: `MATCH p=(s)-[:R*]->(s)` now filters expanded targets to match the source node via `id()` equality
- **VLP default depth raised**: unbounded `[*]` now expands up to `min_hops + 100` (was `+10`)

## [0.5.33] - 2026-04-05

GraphChallenge benchmark suite, RDF-to-LPG bridge, and a large round of query engine correctness fixes.

### Added

- **GraphChallenge algorithms** (DARPA/MIT IEEE HPEC 2026): k-truss decomposition, parallel triangle counting, subgraph isomorphism (VF2), stochastic block partition, partition quality metrics (Rand index, NMI, precision, recall)
- **TSV/MMIO bulk import**: `import_tsv()`, `import_mmio()`, `import_tsv_rdf()` for fast graph loading bypassing per-edge transaction overhead
- **`RdfGraphStoreAdapter`**: bridges `RdfStore` to `GraphStore`, giving RDF graphs access to all graph algorithms
- **grafeo-cli PyPI publish workflow** ([#222](https://github.com/GrafeoDB/grafeo/pull/222))

### Fixed

- **CompactStore multi-table edge types**: same edge type across multiple label pairs now produces separate `RelTable`s. Added `rel_tables_for_type()` ([#221](https://github.com/GrafeoDB/grafeo/issues/221), [#225](https://github.com/GrafeoDB/grafeo/pull/225) by [@Imaclean74](https://github.com/Imaclean74))
- **WAL deadlock on property mutations**: store mutation now applied before WAL logging, matching lock ordering of create/delete methods
- **GQL `CREATE INDEX ... FOR` parsing**: `FOR` accepted whether lexed as keyword or identifier
- **`round()`/`floor()`/`ceil()`**: float inputs return `Float64` instead of truncating to `Int64`
- **`CALL ... YIELD` with aggregation**: aggregates now work over procedure results
- **Cypher keyword-as-label**: `Order`, `By`, `Skip`, `Limit` usable as node labels
- **CompactStore edge type statistics**: counts aggregated across multiple rel tables
- **`CAST(bool AS INT)`**: `true` casts to `1`, `false` to `0`
- **List `+` concatenation**: `[1, 2] + [3, 4]` returns `[1, 2, 3, 4]`
- **Parameter substitution in multi-statement queries**: `$param` variables now forwarded to intermediate statements
- **ORDER BY + LIMIT/SKIP**: SKIP and LIMIT now apply after ORDER BY
- **MIN/MAX aggregate output type**: uses `Any` instead of `Int64`, fixing coercion for Float64 and Date values
- **Cypher ORDER BY after aggregation**: property references resolve correctly after GROUP BY
- **JOIN column deduplication**: multi-pattern MATCH with shared variables no longer produces duplicate columns
- **SET self-reference**: `SET n.value = n.value + 1` pre-computes expressions before the property write
- **`size(collect())` nested aggregate**: no longer panics during aggregate extraction
- **`WITH ... WHERE` on aggregate alias**: WHERE predicate correctly promoted to HAVING
- **`SUM()` on empty result set**: returns `null` per ISO GQL

### Performance

- **Triangle counting**: oriented adjacency built directly from `GraphStore`, improving cache efficiency on CSR-backed stores
- **WAL `sync_all()` outside lock**: reduces lock contention under concurrent writes
- **Kahan compensated summation**: `sum()` uses Kahan algorithm to reduce floating-point rounding errors

## [0.5.32] - 2026-04-03

Correctness hardening, Jepsen readiness, and Hybrid Logical Clock for causal consistency.

### Added

- **`GrafeoDB::compact()`**: converts a live database to a read-only `CompactStore` in one call. Available as `db.compact()` in Python, Node.js, WASM; `grafeo_compact(db)` in C. Included in `embedded` and `browser` profiles by default ([#199](https://github.com/GrafeoDB/grafeo/issues/199))
- **Hybrid Logical Clock (HLC)**: `HlcTimestamp` packs physical ms (48-bit) + logical counter (16-bit) into a u64 with lock-free CAS for monotonic timestamps. Replaces wall-clock `SystemTime::now()` in CDC events
- **CDC for session mutations**: `CdcGraphStore` decorator buffers CDC events during transactions, flushes on commit (discards on rollback). Session-driven mutations via GQL/Cypher now generate CDC events
- **Session CRUD methods**: `set_node_property()`, `set_edge_property()`, `delete_node()`, `delete_edge()`, `create_edge_with_props()` on Session for transaction-aware direct mutations
- **Gremlin `valueMap()` and `elementMap()` with no arguments**: returns all properties (or id + label + all properties) as a map
- **Stress and crash tests**: WAL-disabled crash injection, concurrent MERGE, mixed read/write contention, concurrent schema mutations, and 5 epoch monotonicity stress tests for CDC
- **Expanded gtest suite**: 4 real-world datasets (e-commerce, movies, IT infrastructure, transportation), gap tests for all languages (GQL, Cypher, Gremlin, SQL/PGQ, SPARQL), Rosetta cross-language fidelity, production coverage (data type round-trips, mutation patterns, input validation), parameter substitution, catalog diagnostics, index correctness, temporal queries, and algorithm tests (Dijkstra, PageRank, centrality, BFS, SCC)

### Fixed

- **Sibling CALL block scope collision**: same-named variables in sibling `CALL` blocks no longer clobber each other ([#213](https://github.com/GrafeoDB/grafeo/issues/213))
- **GROUP BY hash collisions**: `hash_value()` now uses discriminant tags for all `Value` variants, preventing cross-type collisions; added `Date`, `Time`, `Timestamp`, `Duration`, `ZonedDatetime`, `Bytes`, `Map` variants to `GroupKeyPart`
- **Cypher ORDER BY zeros with relationship traversal**: planner now resolves to the existing projected column instead of returning zeros ([#218](https://github.com/GrafeoDB/grafeo/issues/218))

### Changed

- **CDC is now opt-in per session**: no longer unconditionally active when compiled in. `Config::with_cdc()` and `GrafeoDB::set_cdc_enabled()` control the default (off). Fixes +251% regression on single-node inserts. Python: `GrafeoDB(cdc=True)`. Node.js: `db.enableCdc()`. C: `grafeo_set_cdc_enabled(db, true)`
- **CompactStore native codec scans**: `find_eq()` and `find_in_range()` push checks into the codec's native domain instead of decoding to `Value` per row. Thanks to [@temporaryfix](https://github.com/temporaryfix) ([#216](https://github.com/GrafeoDB/grafeo/pull/216))

### Internal

- **SPARQL ORDER BY STR() tests tightened**: removed error-accepting fallback; `NullGraphStore` is correct for expression evaluation
- **Vector search `$ne`/`$nin` NULL semantics**: documented and regression-tested (SQL three-valued NULL semantics)

## [0.5.31] - 2026-04-01

CompactStore: a read-optimized columnar graph store for memory-constrained environments. Thanks to [@temporaryfix](https://github.com/temporaryfix) for the design, prototype and implementation ([#199](https://github.com/GrafeoDB/grafeo/issues/199), [#204](https://github.com/GrafeoDB/grafeo/pull/204)). Also, all remaining syntax gaps covered by the gtest suite are now fully implemented!

### Added

- **`compact-store` feature flag**: opt-in columnar read-only store for WASM, edge workers and embedded devices. Per-label `NodeTable`s with typed columns, double-indexed `CsrAdjacency` for O(degree) traversal, zone-map skip optimization, and a fluent `CompactStoreBuilder` API with build-time validation. Integrates via `GrafeoDB::with_read_store(Arc<dyn GraphStore>)`, all query languages work through it
- **Benchmark**: `compact_benches` criterion group with `nodes_by_label`, `get_node_property`, and `edges_from` benchmarks for CompactStore
- **`execute_language(language, query, params)` in Python and Node.js bindings**: generic dispatch for non-standard language keys (e.g. `"graphql-rdf"`) without needing dedicated methods
- **SQL/PGQ UNION, INTERSECT, EXCEPT**: full set operation support between GRAPH_TABLE queries, with optional ALL modifier
- **GraphQL multiple root fields and variable substitution**: `{ person { name } company { name } }` now translates all root fields via Union instead of dropping all but the first; `$variable` references emit `LogicalExpression::Parameter` with default value propagation from query declarations
- **Binding spec runner `params:` support**: Python, Node.js, Go, and C# test runners now pass gtest `params:` fields to parameterized execution methods
- **`DatabaseInfo.features`**: `db.info()` now returns a `features` array listing all compiled feature flags (e.g. `["gql", "cypher", "algos", "vector-index"]`), available in all bindings (Python, Node.js, WASM, C, Go, C#, Dart)
- **WASM `lpg` and `rdf` build profiles**: two new named profiles join `browser` and `full`. `lpg` bundles all LPG query languages plus AI search; `rdf` bundles SPARQL and GraphQL over the RDF model

### Fixed

- **GQL list slice and path search**: `[1..3]`, `[..2]`, `[3..]` slices now work (one-char lexer bug); `MATCH ANY p = ...` and `MATCH p = ANY SHORTEST ...` path search prefixes now use the existing shortest-path BFS operator
- **SPARQL pattern matching**: MINUS with disjoint variables returns left side unchanged per spec; `<p>*`/`<p>?` property paths include zero-length reflexive match; VALUES with UNDEF produces correct partial bindings; anonymous blank node `[]` as subject expanded correctly
- **SPARQL function and type evaluation**: STRLEN, CONCAT, IF, COALESCE, arithmetic work in SELECT/BIND projections; `STRDT()` produces typed values; `DATATYPE()` companion columns track original XSD types through scans; subquery aggregation propagates to outer queries
- **SPARQL graph management**: `GRAPH ?g` scans only named graphs per spec 13.3; `FROM`/`FROM NAMED` restrict visible graphs per spec 13.1-13.2; `CLEAR ALL` clears both default and named graphs; `DESCRIBE` returns Concise Bounded Description
- **SPARQL updates and literals**: `DELETE { ... } WHERE { ... FILTER(...) }` applies the filter correctly; language-tagged literal comparison checks both value and tag
- **Gremlin traversal fixes**: multi-hop dead end no longer causes "Column not found"; `values()` with no keys returns all properties; scalar values in union branches no longer coerced to `NodeId(0)`; `path()` on empty traversal returns empty result set
- **Cypher `CREATE INDEX` / `DROP INDEX` / `SHOW INDEXES`**: indexes now registered in the catalog, persisting across statements
- **GraphQL aggregation**: `personCount`, `personAggregate { sum_age }`, and `_count` field patterns now emit proper aggregate operators
- **RDF GraphQL**: per-test `language: graphql-rdf` dispatch for mutation rejection testing; `first`/`limit`/`skip`/`offset` pagination in the RDF translator

### Performance

- **RDF schema type propagation**: `plan_operator` threads concrete `LogicalType`s through the entire plan tree instead of `LogicalType::Any`, keeping triple scan data in `Vec<ArcStr>` (8 bytes/entry) through joins, sorts, and projections instead of `Vec<Value>` (40 bytes/entry)

### Internal

- **Spec runner feature detection**: all 6 binding spec runners (Python, Node.js, WASM, C#, Dart, Go) now use `db.info().features` to detect available capabilities instead of probing for individual methods, eliminating false skips for non-language features like `algos` and `vector-index`
- **`ValueVector` push safety net**: type-mismatched pushes now fall back to `VectorData::Generic` instead of silently dropping data
- **`derive_rdf_schema` removed**: replaced by concrete type propagation through `plan_operator` return values
- **`eval_function` split**: 1,687-line monolith refactored into a thin dispatcher and 9 focused category methods
- **Dedup macros and utilities**: `impl_algorithm!` for `GraphAlgorithm` boilerplate (17 of 23 implementations), `map_common_keywords!` for shared lexer keyword mapping, `unescape_string` extracted to shared module, `extract_and_map` generic for binding entity extraction

## [0.5.30] - 2026-03-30

Async storage foundation and continued test coverage. Thanks to [@maxwellflitton](https://github.com/maxwellflitton) for the [async storage adapter discussion](https://github.com/orgs/GrafeoDB/discussions/190) that shaped this release.

### Added

- **`async-storage` feature flag**: new opt-in feature for async WAL and storage operations, included in `server` profile
- **`AsyncTypedWal<R>`**: type-safe async WAL wrapper mirroring sync `TypedWal<R>`, with identical on-disk format for cross-recovery compatibility
- **`AsyncLpgWal`**: type alias for `AsyncTypedWal<WalRecord>`, the async equivalent of `LpgWal`
- **`AsyncWalManager::write_frame`**: extracted low-level frame writer enabling generic `WalEntry` types in async context
- **`AsyncWalGraphStore`**: async decorator that logs mutations to `AsyncLpgWal` before applying to `LpgStore`, with named graph context tracking via tokio mutex
- **`GrafeoDB::async_wal_checkpoint()`**: async WAL checkpoint via `spawn_blocking`, avoids blocking the tokio runtime during fsync
- **`GrafeoDB::async_write_snapshot()`**: async snapshot write via `spawn_blocking` for `.grafeo` single-file format
- **`AsyncStorageBackend` trait**: object-safe async trait for pluggable persistence backends (WAL batches, snapshots, sync), enabling community implementations for Postgres, S3, etc.
- **`AsyncLocalBackend`**: built-in local filesystem implementation wrapping `AsyncLpgWal`
- **`SnapshotMetadata`**: metadata type for snapshot listing in async backends
- **Node.js `walCheckpoint()` and `save()`**: new sync methods for checkpoint and persistence in Node.js bindings

### Fixed

- **86 stale spec test skips removed**: path modes (TRAIL, SIMPLE, ACYCLIC, WALK), ALL SHORTEST search prefix, list slice syntax, SPARQL string/datetime/hash functions, RDF term construction, conditional functions, named graphs, property paths, GraphQL directive evaluation, and more
- **SPARQL dateTime extraction functions**: YEAR, MONTH, DAY, HOURS, MINUTES, SECONDS, TIMEZONE, TZ now correctly parse typed `xsd:dateTime` literals with timezone offsets
- **SPARQL LANGMATCHES()**: implemented RFC 4647 basic filtering with case-insensitive prefix matching and wildcard `"*"` support
- **SPARQL LANG() companion columns**: language tags are now tracked through triple scans and available to LANG()/LANGMATCHES() in FILTER
- **SQL/PGQ parameters in WHERE**: `$name`, `$min_age` parameter references now resolved in filter evaluation via gtest runner wiring
- **SQL/PGQ HAVING inline aggregates**: `HAVING COUNT(*) > 0` and other inline aggregates in HAVING clauses now correctly extracted and referenced
- **SQL/PGQ zero-length paths**: `*0..N` variable-length patterns now emit the source node as a 0-hop match
- **Cypher `collect(DISTINCT ...)`**: `size(collect(DISTINCT n.v))` now correctly extracts the wrapped aggregate through non-aggregate function calls

## [0.5.29] - 2026-03-29

Query engine correctness improvements and unified declarative test suite.

### Added

- **Turtle parser and serializer**: zero-dependency W3C Turtle support (`load_turtle()`, `to_turtle()` on `RdfStore`), with prefix detection, subject grouping, numeric/boolean shorthands, `a` shorthand, and line/column error positions
- **N-Quads serializer**: `to_nquads()` on `RdfStore` for exporting default and named graphs in a single stream
- **Declarative `.gtest` spec test framework**: new `grafeo-spec-tests` crate with a YAML-based test format, build.rs code generator, and runtime comparison library. 2500+ tests across all 7 language/model combinations (GQL, Cypher, Gremlin, GraphQL (LPG+RDF), SQL/PGQ, SPARQL and Rosetta cross-language) from a single source of truth, with runners for binding-level verification
- **EXISTS subquery in RETURN**: `RETURN EXISTS { MATCH (n)-[:R]->(:Label) } AS flag` now works for single-hop correlated patterns, including label-filtered endpoints
- **Aggregate detection in GQL WITH**: `WITH count(n) AS cnt, max(n.val) AS mx` now correctly produces an aggregate operator instead of treating aggregates as scalar expressions

### Changed

- **Adjacency list memory**: replaced `SmallVec<8>` with `Vec` (struct 256 to ~144 bytes), added auto-compaction in `add_edge()` to fix unbounded delta buffer growth

### Fixed

- **Integer arithmetic overflow**: `9223372036854775807 + 1` no longer panics; checked arithmetic returns NULL on overflow (SQL semantics) for all operations (+, -, *, /, %, unary negation)
- **Label intersection across MATCH clauses**: `MATCH (n:A) MATCH (n:B)` now correctly filters to nodes with both labels instead of ignoring the second label constraint
- **CASE WHEN with NULL aggregate**: `WITH count(c) AS cc RETURN CASE WHEN cc = 0 THEN 0 ELSE ... END` no longer returns NULL when the WHEN branch is true
- **EXISTS with property filters**: `EXISTS { (n)-[:R]->(m) WHERE m.age > 30 }` silently dropped the WHERE, matching all connected nodes
- **Keywords as property names**: `{order: 3}` and `n.order` rejected `order` and other keywords in property contexts
- **Gremlin `hasLabel` on edges**: `g.E().hasLabel('KNOWS')` returned 0 rows because the translator used node labels instead of edge type
- **Gremlin parser**: added `regex()` predicate, `$param` parameters, mid-traversal `V()` step, bare `label`/`id` keywords in `by()` modifiers
- **Gremlin `coalesce()` semantics**: now uses `OtherwiseOp` for first-non-empty branch selection instead of `Union` which returned all branches
- **Gremlin `group().by()` two-pass**: `group().by(key).by(value)` now correctly sets grouping key and value projection, with `MapCollect` wrapping for single-map output
- **Gremlin `optional()` step**: rewrote translation to produce correct per-row semantics (navigation vs filter cases) instead of returning identity vertex
- **Gremlin `values()` null filtering**: `values('nonexistent')` now returns zero rows instead of a row with null, matching Gremlin semantics
- **Gremlin `addE` with `as()` labels**: `from('a')` / `to('a')` now resolves step labels from the `as()` alias map instead of treating them as literal strings
- **Gremlin `or()` three-valued logic**: `or(hasLabel('X'), has('prop', val))` across different node types now correctly returns matches from both branches (NULL OR true = true)
- **SPARQL functions in SELECT projections**: created `RdfProjectOperator` that delegates to `RdfExpressionPredicate` for full function support (STRLEN, UCASE, LCASE, IF, COALESCE, REPLACE, etc.)
- **SPARQL IN/NOT IN operators**: added `FilterExpression::List` evaluation and `BinaryFilterOp::In` handling in `RdfExpressionPredicate`
- **SPARQL BOUND() with OPTIONAL**: checks vector validity bitmap directly to distinguish unbound variables from null values after LEFT JOIN
- **SQL/PGQ unbounded variable-length paths**: `*1..` no longer silently caps max_hops to 1
- **SQL/PGQ COUNT(column) NULL skipping**: `COUNT(expr)` now uses `CountNonNull` to skip NULL values per SQL standard
- **SQL/PGQ CASE expressions**: CASE WHEN in outer SELECT and WHERE clauses now evaluated by the translator
- **SQL/PGQ outer SELECT projection**: non-aggregate `SELECT col FROM GRAPH_TABLE(... COLUMNS(...))` now projects the correct columns
- **SQL/PGQ ORDER BY on aggregate aliases**: ORDER BY for aggregate queries now placed after the Aggregate operator so output aliases resolve correctly
- **JSON Infinity/NaN lost through C FFI**: `SUM()` overflow returned `null` in bindings because JSON cannot represent infinity; now encoded as string `"Infinity"`
- **C#/Dart temporal values**: dates, times, and durations returned as locale-dependent native types instead of ISO strings
- **Binding spec runners**: replaced YAML library parsers (Go yaml.v3, C# YamlDotNet, Dart package:yaml) with line-based parsers matching Rust/Node.js/Python; fixed SPARQL dispatch, hash assertions, error test logic, WASM feature gating

## [0.5.28] - 2026-03-27

Hotfix: single-file `.grafeo` storage was silently disabled in all bindings.

### Fixed

- **Single-file storage broken in bindings** (#185): `grafeo-file` feature was missing from the `embedded` profile, causing `grafeo_open_single_file` and `.grafeo` auto-detection to silently fall back to WAL directory format. Added `grafeo-file` to engine defaults, `embedded` profile, and all binding crates (C, Python, Node.js, facade)

## [0.5.27] - 2026-03-27

C FFI overhaul, Dart expansion, binding-wide usability audit, grafeo-memory engine support.

### Added

- **C API overhaul** (#185): `grafeo_open_single_file`, `_with_params` for all 5 languages, unified `grafeo_execute_language`, type-safe `GrafeoIsolationLevel` enum
- **Dart bindings expansion**: `openSingleFile`, `openReadOnly`, `executeLanguage`, `execute*WithParams`, schema context, property/vector indexes, `batchCreateNodes`
- **Dart Flutter guide**: native library bundling for Windows, macOS, Linux desktop
- **Go bindings**: `OpenSingleFile`, `ExecuteLanguage`, `Execute*WithParams`, `ExecuteParams(map[string]any)`
- **Rust facade re-exports**: `Error`, `Result`, `QueryResult` now at crate root
- **`batch_create_nodes_with_props`**: engine + Python method accepting list of property dicts with mixed types including vectors
- **Temporal property versioning API** (`temporal` feature): `get_node_property_at_epoch`, `get_node_property_history`, `get_all_node_property_history`
- **Node.js user guide**: 5 pages covering database, queries, CRUD, transactions, results
- **C# P/Invoke completeness**: 11 missing native declarations added, `Transaction.ExecuteLanguage()` with async variant
- **Crash safety testing**: new crash injection point, 6 new recovery/concurrency tests
- **Python API docs**: 45+ undocumented methods added to API reference (DataFrame, batch, search, algorithms, temporal, admin)

### Fixed

- **`labels(n)`/`type(r)` in aggregation** (#187): complex expressions in GROUP BY and ORDER BY failed with "Cannot resolve expression to column". Fixed in all 4 planner locations (LPG aggregate, LPG sort, RDF aggregate, RDF sort)
- **C# isolation level always failed**: P/Invoke passed `string` where `int` expected. Added `IsolationLevel` enum
- **C# `DropVectorIndex` threw on success**: now returns `bool`
- **C# P/Invoke mismatches (3)**: wrong signatures for property indexes, create_vector_index, batch_create_nodes
- **C# double-rollback after commit**: `TransactionHandle` now skips rollback when committed
- **Go stale `grafeo.h`**: 40+ missing declarations prevented compilation
- **Go column order random**: replaced map iteration with ordered JSON key parsing
- **Go thread-local error race**: added `runtime.LockOSThread()` around all C calls (including `GetNodeLabels`, `HasPropertyIndex`)
- **Node.js stale TypeScript definitions**: 6 missing methods, improved `rows()` type
- **Dart iOS loader**: missing `Platform.isIOS` branch
- **Dart Duration decoding**: returned raw ISO string instead of `Duration` object
- **Rust docs (8 errors)**: wrong method names, nonexistent APIs, incorrect fallibility
- **SPARQL docs contradicted themselves**: two pages said "not supported" while it works
- **README missing `pip install grafeo`**: added as primary install command
- **WASM docs**: `createVectorIndex` wrongly listed as unavailable
- **Vector search filter optimization**: operator filters ($gt, $lt, etc.) now scan only the narrowed allowlist instead of all nodes
- **Single-file storage silent failure** (#185): no file created when WAL disabled
- **C API `grafeo_current_schema` memory leak**: returned caller-owned pointer but docs said not to free; now uses thread-local storage
- **C API `out_count` uninitialized on error**: `vector_search`, `mmr_search`, `batch_create_nodes`, and `find_nodes_by_property` now zero all output pointers (`out_count`, `out_ids`, `out_distances`) before the main operation
- **Windows read-only file ops failure**: skipped `sync_all()` on read-only handles in both `close()` and `sync()`
- **Adjacency inline capacity**: raised `SmallVec` from 4 to 8, balancing L1 cache residency with fewer heap allocations for typical node degrees
- **ORDER BY complex expressions leaked columns**: `RETURN n.name ORDER BY labels(n)[0]` included a synthetic `__expr_` column in results. Complex ORDER BY expressions are now computed inside the augmented Return and stripped after sorting
- **GROUP BY on list-valued keys**: `GROUP BY labels(n)` on multi-label nodes produced extra rows because `GroupKeyPart` lacked a `List` variant. Added recursive `List(Vec<GroupKeyPart>)` with proper Hash/Eq, and fixed push-based aggregator `hash_value()` which mapped all lists to `0u8`
- **SPARQL GROUP BY/ORDER BY with expressions**: `GROUP BY (STR(?s))` and `ORDER BY ASC(STR(?s))` failed with "Store required for expression evaluation". RDF planner now passes a `NullGraphStore` to `ProjectOperator` for expression evaluation

## [0.5.26] - 2026-03-25

GQL conformance validation, SQL/PGQ features, and a big batch of bug fixes.

### Added

- **GQL conformance** (ISO/IEC 39075:2024): 234-query corpus cross-validated against GraphGlot. All 24 identified gaps closed: post-edge quantifiers (`->{1,3}`, `->+`, `->*`), path alternation (`|`, `|+|`), FILTER WHERE, SELECT...FROM...MATCH, brace-delimited graph types, and per-pattern path search prefixes
- **SQL/PGQ**: WHERE inside GRAPH_TABLE, SELECT DISTINCT, GROUP BY / HAVING, and graph name references
- **Cross-language correctness tests**: SQL/PGQ queries validated against GQL equivalents, plus CALL block scope isolation tests

### Fixed

- **EXISTS/COUNT subquery bugs**: target-side correlation (#173) now flips traversal direction instead of looking up the anonymous source, end-node labels are verified at runtime (were silently ignored), and complex EXISTS inside OR predicates works via split semi-join + filter
- **WAL directory-format data loss** (#174): `close()` wrote checkpoint metadata that caused recovery to skip older WAL files, silently losing pre-rotation data
- **UNWIND variable in SET clause** (#172): five mutation planner functions assigned `LogicalType::Node` to pass-through columns, silently dropping Map values from UNWIND. All now use `LogicalType::Any`. Present since 0.5.14
- **SET n:Label drops variable binding** (#178, #182): label operators discarded input columns, breaking any subsequent clause referencing the same variable. Now preserves columns per-row
- **Missing expression functions** (#179, #180): `timestamp()` returns epoch milliseconds (was null), `startNode(r)`/`endNode(r)` return node IDs (were unimplemented), zero-argument temporal functions now work in SET clauses
- **CREATE after MATCH creates phantom nodes** (#181): planner now skips node creation when the variable is already bound from a prior MATCH
- **SQL/PGQ GROUP BY** silently dropped non-aggregate columns; **C API typed entity access** (#177) now returns explicit `element_type`/`id`/`labels`/`type` fields in JSON

## [0.5.25] - 2026-03-25

RDF change tracking, CRDT counters, and tracing goes opt-in.

### Added

- **RDF CDC bridge** (`cdc` + `rdf`): SPARQL INSERT/DELETE mutations now emit `ChangeEvent` records to the CDC log, carrying N-Triples-encoded terms. Surfaces RDF changes through `GET /changes` and `POST /sync` for offline-first clients
- **CDC structural metadata**: node Create events now carry `labels`, edge Create events carry `edge_type`/`src_id`/`dst_id`, giving sync clients everything needed to replay creates remotely
- **CRDT counter values**: `Value::GCounter` and `Value::OnCounter` as first-class types with proper merge semantics (per-replica max). All bindings surface them as structured JSON objects

### Changed

- **Tracing is now opt-in** (`tracing` feature): compiles to zero-cost no-ops when disabled. Included in `server` profile, excluded from `embedded`/`browser`. Eliminates ~29% overhead on micro-benchmarks

### Fixed

- **Cypher target node property filter ignored**: `MATCH ()-[r]->(o {name: 'X'})` returned unfiltered results. Translator now applies target and edge property predicates after expand (Discussion #155)
- **Schema isolation for types**: SHOW/CREATE/DROP/ALTER type commands now respect `SESSION SET SCHEMA`. `DROP SCHEMA` rejects non-empty schemas (#167)
- **CREATE GRAPH TYPED regression**: type name resolution now works correctly with session schemas, including cross-schema references like `my_schema.type_name`
- **Schema context in bindings**: all bindings now expose `set_schema`/`reset_schema`/`current_schema` methods that persist across `execute()` calls
- **Temporal feature overhead**: optimized `VersionLog::at()` with O(1) fast path for current-epoch reads, eliminated double HashMap lookups. Reduces overhead from ~16% to ~6%

## [0.5.24] - 2026-03-24

Temporal properties, read-only mode, and snapshot format v4.

### Added

- **Index metadata in snapshots**: property, vector, and text index definitions now persist in v4 snapshots and auto-rebuild on import/restore
- **Read-only open mode**: `GrafeoDB::open_read_only()` uses shared file locks for concurrent reads; mutations rejected at the session level
- **Agent memory migration tests**: Rust and Python integration tests for HNSW at scale, BYOV 384-dim vectors, persistence, concurrent reads, bulk import, and storage size (Discussion #155)
- **Temporal properties** (`temporal` feature): opt-in append-only property versioning with `execute_at_epoch()`, `get_node_at_epoch()`/`get_node_history()` APIs, snapshot roundtrip, and transaction-safe rollback (Discussion #163)

### Breaking

- **Snapshot format v4**: properties stored as version-history lists; not backward-compatible

### Fixed

- **MERGE + UNWIND creates only one node**: planner evaluated MERGE property expressions as constants at plan time, dropping UNWIND variable references. Now uses per-row resolution
- **MERGE with NULL node reference**: `OPTIONAL MATCH (n:NonExistent) MERGE (n)-[:R]->(m)` silently succeeded as a no-op. Now returns a clear type mismatch error

## [0.5.23] - 2026-03-23

Prometheus metrics, tracing spans, and SQL/PGQ optional matching.

### Added

- **Prometheus metrics export** (`metrics`): `MetricsRegistry::to_prometheus()` renders counters, gauges, and histograms in Prometheus text format; `GrafeoDB::metrics_prometheus()` for one-call access; plan cache stats merged into snapshots
- **Tracing spans**: structured spans on query and transaction lifecycle (`session::execute`, `query::parse/optimize/plan/execute`, `tx::begin/commit/rollback`); zero-cost when no subscriber is registered
- **SQL/PGQ LEFT OUTER JOIN**: `LEFT [OUTER] JOIN MATCH` and `OPTIONAL MATCH` inside `GRAPH_TABLE(...)`, producing NULL-padded rows for unmatched patterns

### Changed

- **Read-only expand fast path**: all expand operators skip versioned MVCC lookups for read-only queries, using cheaper epoch-only visibility checks

### Fixed

- **Questioned edge (`->?`) row preservation**: LeftJoin collapsed source rows instead of preserving them with NULLs
- **Negative numeric literals in property maps**: unary negation (e.g. `{lat: -6.248}`) now folds correctly at plan time for both GQL and Cypher (#160)

## [0.5.22] - 2026-03-14

Pretty printing, observability, RDF performance overhaul, and GQL conformance tracking.

### Added

- **Pretty-printed query results**: `QueryResult` now renders as an ASCII table via `Display`, replacing the raw `Vec<Vec<Value>>` output
- **Observability** (`metrics`): lock-free `MetricsRegistry` with atomic counters and fixed-bucket histograms, tracking queries, latency (p50/p99), errors, transactions, sessions, GC sweeps, and plan cache stats across all 6 query languages. Zero overhead when disabled
- **Edge visibility fast path**: `is_edge_visible_at_epoch()` skips full edge construction when only checking MVCC visibility
- **Plan cache bindings**: `clear_plan_cache()` in Python, Node.js, C, and WASM
- **RDF bulk load**: `bulk_load()` builds all indexes in a single pass; `load_ntriples()` parses N-Triples with full term support (IRIs, blank nodes, typed/language-tagged literals)
- **SPARQL EXPLAIN**: returns the optimized logical plan tree without executing
- **GQL conformance tracking**: `// ISO:` test annotations linking to ISO/IEC 39075:2024 feature IDs, with `scripts/gql-conformance.py` for coverage reports and a machine-readable `gql-dialect.json` ([community feedback](https://github.com/orgs/GrafeoDB/discussions/122))
- **GQL binary set functions** (GF11): 12 statistical aggregates (COVAR_SAMP/POP, CORR, REGR_SLOPE/INTERCEPT/R2/COUNT/SXX/SYY/SXY/AVGX/AVGY)

### Changed

- **RDF query performance**: O(N*M) nested loop joins replaced with O(N+M) hash joins for all join types; composite indexes (SP, PO, OS) for O(1) lookup on 2-bound triple patterns; SPARQL optimizer uses RDF-specific statistics
- **Unsafe code enforcement**: `#![forbid(unsafe_code)]` on pure-safe crates, `#![deny(unsafe_code)]` on crates with targeted unsafe
- **GroupKeyPart zero-alloc**: uses `ArcStr` instead of `String`, eliminating allocations during aggregation
- **RDF code consolidation**: scattered `#[cfg]` gates consolidated into dedicated `database/rdf_ops.rs` and `session/rdf.rs` modules

## [0.5.21] - 2026-03-13

First implementation of C# and Dart bindings, single file database completed, snapshot consolidation and test hardening

### Added

- **C# / .NET bindings** (`crates/bindings/csharp`): .NET 8 P/Invoke binding wrapping grafeo-c. Covers GQL + multi-language queries (sync/async), ACID transactions, CRUD, vector search (k-NN + MMR), parameterized queries with temporal types, and SafeHandle resource management. CI on Ubuntu, Windows and macOS
- **Dart bindings** (`crates/bindings/dart`): Dart FFI binding wrapping grafeo-c. Covers parameterized queries with temporal type encoding, ACID transactions, CRUD, vector search (MMR), NativeFinalizer for memory safety, and sealed exception hierarchy. CI on all three platforms. Based on community PR #138 by @CorvusYe
- **Single-file `.grafeo` database format**: stores the entire database in one file with a sidecar WAL during operation (DuckDB-style). Dual-header crash safety with CRC32 checksums, auto format detection by extension, and WAL checkpoint merging. Use `GrafeoDB::open("mydb.grafeo")` or `db.save("mydb.grafeo")`. Realizes feature request #139 by @CorvusYe
- **Exclusive file locking** for `.grafeo` files: prevents multiple processes from opening the same database file simultaneously. Lock is acquired on open and released on close/drop (uses `fs2` for cross-platform advisory locking).
- **DDL schema persistence in snapshots**: CREATE NODE/EDGE/GRAPH TYPE, PROCEDURE and SCHEMA definitions survive close/reopen and export/import. Snapshot format consolidated to v3 with full schema metadata
- **Crash injection testing** (`testing-crash-injection` feature): `maybe_crash()` instrumentation points in `write_snapshot` and `checkpoint_to_file` enable deterministic crash simulation for verifying sidecar WAL recovery
- **Introspection functions**: `RETURN CURRENT_SCHEMA`, `RETURN CURRENT_GRAPH`, `RETURN info()`, `RETURN schema()` for querying session state and database metadata from within GQL

### Breaking

- **Snapshot format v3**: `export_snapshot()`/`import_snapshot()` now produce/consume v3 format (includes schema metadata). Snapshots from previous versions are no longer readable. Re-export from a running database to migrate.

### Testing

- **Spec compliance seam tests**: systematic coverage of ISO/IEC 39075 feature boundaries and negative paths (sessions, transactions, DML, patterns, aggregates, CASE, type coercion, cross-graph isolation). Uncovered 3 spec deviations

### Fixed

- **DDL in READ ONLY transactions** (ISO 39075 §8): CREATE/DROP GRAPH now blocked inside READ ONLY transactions
- **SUM on empty set** (ISO 39075 §20.9): returns NULL instead of 0, matching AVG/MIN/MAX
- **CASE WHEN with NULL conditions** (ISO 39075 §21): NULL conditions now correctly fall through to ELSE
- **SESSION SET SCHEMA / GRAPH separation** (ISO 39075 §7.1-7.2): schema and graph are now independent session fields with independent reset targets, schema-scoped graph keys, and `SHOW SCHEMAS`. `DROP SCHEMA` enforces "must be empty" per §12.3
- **COUNT(\*) parsing** (ISO 39075 §20.9): correctly parsed as a zero-argument aggregate

## [0.5.20] - 2026-03-11

Small release bringing new methods to WASM and adding SESSION SET validation

### Added

- **WASM `memoryUsage()` and `importRows()`**: memory introspection and bulk row import (the DataFrame equivalent) now available in WebAssembly bindings
- **WASM vector search bindings**: `createVectorIndex()`, `dropVectorIndex()`, `rebuildVectorIndex()`, `vectorSearch()` and `mmrSearch()` now exposed in WebAssembly, enabling client-side k-NN and MMR search with HNSW indexes

### Fixed

- **`SESSION SET GRAPH` / `SESSION SET SCHEMA` validation**: now errors when the target graph does not exist, matching the behavior of `USE GRAPH`; previously it silently accepted any name and fell back to the default store

## [0.5.19] - 2026-03-11

GQL translator refactor, new methods, GQL improvements and fixes

### Added

- **Graph type enforcement**: full write-path schema enforcement with node type inheritance, edge endpoint validation, UNIQUE/NOT NULL/CHECK constraints, default value injection, closed graph type guards, MERGE validator support, pattern-form syntax, SHOW commands and Cypher `ALTER CURRENT GRAPH TYPE`
- **LOAD DATA (multi-format import)**: generalized `LOAD DATA FROM 'path' FORMAT CSV|JSONL|PARQUET [WITH HEADERS] AS variable` in GQL, with Cypher-compatible `LOAD CSV` syntax preserved; JSONL behind `jsonl-import` feature, Parquet behind `parquet-import` feature
- **Python `import_df()`**: bulk-import nodes or edges from a pandas or polars DataFrame via `db.import_df(df, 'nodes', label='Person')` or `db.import_df(df, 'edges', edge_type='KNOWS')`
- **Memory introspection**: `db.memory_usage()` returns a hierarchical breakdown of heap usage across store, indexes, MVCC chains, query caches, string pools and buffer manager regions
- **Named graph persistence**: CREATE/DROP GRAPH and all mutations within named graphs are WAL-logged and recovered on restart. Snapshot v2 includes named graph data in all export/import/save paths; v1 snapshots remain backward-compatible
- **SHOW GRAPHS**: `SHOW GRAPHS` lists all named graphs in the database, complementing existing `SHOW NODE TYPES` / `SHOW EDGE TYPES`
- **RDF persistence**: SPARQL INSERT/DELETE/CLEAR/CREATE/DROP operations are now WAL-logged and recovered on restart; snapshot export/import includes RDF triples and RDF named graphs
- **Cross-graph transactions**: `USE GRAPH` and `SESSION SET GRAPH` now work within active transactions; commit/rollback/savepoint operations apply atomically across all touched graphs
- **GrafeoDB graph context**: one-shot `db.execute()` calls now persist `USE GRAPH` context across calls; `current_graph()` and `set_current_graph()` public API for programmatic access
- **WASM batch import**: `importLpg()` and `importRdf()` methods for bulk-loading structured LPG nodes/edges and RDF triples in a single call, with index-relative edge references and typed literal support

### Fixed

- **Named graph data isolation** ([#133](https://github.com/GrafeoDB/grafeo/issues/133)): USE GRAPH / SESSION SET GRAPH now correctly route all queries to the selected graph; query cache keys include graph name; dropping the active graph resets session to default
- **OPTIONAL MATCH WHERE pushdown**: right-side predicates pushed into the join instead of filtering out NULL rows
- **Cypher COUNT(expr) NULL skipping**: `COUNT(expr)` now skips NULLs (using `CountNonNull`), matching `COUNT(*)` behavior
- **Vector validity bitmap**: consecutive NULL pushes no longer silently drop null bits, fixing incorrect results in SPARQL OPTIONAL and RDF left joins

### Improved

- **GQL translator submodules**: split `gql.rs` into `gql/mod.rs`, `expression.rs`, `pattern.rs`, `aggregate.rs` for maintainability
- **Wildcard imports lint**: re-enabled `clippy::wildcard_imports` as warning; replaced `use super::*` in LPG planner submodules with explicit imports
- **Unwrap reduction**: replaced production `.expect()` calls with `Result`/`?` propagation in session initialization, persistence and WAL recovery paths

## [0.5.18] - 2026-03-09

Query language compliance improvements, expanded test coverage and Deriva compatibility fixes

### Added

- **Extensive spec test suites**: 8 Cypher + 12 GQL spec modules covering 1,300+ test cases, plus 67 Cypher exotic integration tests (NOT EXISTS, any()/reduce, list comprehensions, OPTIONAL MATCH, CASE, multi-label, etc.)

### Fixed (Cypher)

- **CALL subquery variable scope**: inner RETURN columns now resolve in the outer query instead of returning NULL
- **RETURN after DELETE**: delete operators pass through input rows for downstream aggregation
- **Inline MERGE with relationship SET**: decomposes inline node patterns into chained MERGE operations
- **WITH \* wildcard**: correctly passes all bound variables through
- **DoubleDash edge patterns**: undirected `--` patterns now parsed alongside `-[]-` syntax

### Fixed (GQL)

- **CALL { subquery }** recognized as query-level clause instead of procedure call
- **WITH + LET bindings**: LET clauses after WITH parsed and attached correctly
- **String concatenation**: `||` (CONCAT) now supported in arithmetic expressions
- **Inline MERGE with relationship SET**: same decomposition fix as Cypher

### Fixed

- **Multiple NOT EXISTS subqueries**: two or more `NOT EXISTS` predicates no longer cause variable-not-found errors
- **Transaction rollback**: SET property, SET/REMOVE label, and MERGE ON MATCH SET changes all correctly undone on ROLLBACK. Savepoint partial rollback preserves earlier changes
- **NPM package missing native binaries** ([#128](https://github.com/GrafeoDB/grafeo/issues/128)): `@grafeo-db/js` now publishes per-platform packages as `optionalDependencies`

## [0.5.17] - 2026-03-09

Cypher query execution bug fixes for Deriva compatibility.

### Fixed

- **Correlated EXISTS subqueries**: `NOT EXISTS { MATCH (a)-[r]->(b) WHERE type(r) = 'X' }` now correctly plans via semi-join instead of failing with "Unsupported EXISTS subquery pattern"
- **CASE WHEN in aggregates**: `sum(CASE WHEN ... THEN 1 ELSE 0 END)` resolves correctly inside aggregate functions
- **any()/all()/none()/single() with IN list**: `any(lbl IN labels(n) WHERE lbl IN ['A', 'B'])` now evaluates the IN operator correctly in list predicate contexts
- **CASE WHEN in reduce()**: `reduce(acc = 0, x IN vals | CASE WHEN x > acc THEN x ELSE acc END)` evaluates CASE expressions with both accumulator and item variable bindings

## [0.5.16] - 2026-03-08

Performance enhancements, bug fixes and Rust examples

### Added

- **LOAD CSV**: `LOAD CSV [WITH HEADERS] FROM 'path' AS row [FIELDTERMINATOR '\t']` in Cypher, with inline CSV parser supporting quoted fields, `file:///` URIs and custom delimiters
- **Cypher schema DDL**: `CREATE/DROP INDEX`, `CREATE/DROP CONSTRAINT`, `SHOW INDEXES`, `SHOW CONSTRAINTS`
- **Relationship WHERE**: inline predicates on relationship patterns (`-[r WHERE r.since > 2020]->`)
- **Temporal map constructors**: `date({year:2024, month:3})`, `time({hour:14})`, `datetime(...)`, `duration({years:1, months:2, days:3})`
- **PROFILE statement**: `PROFILE MATCH ... RETURN ...` executes the query and returns per-operator metrics (rows, self-time, call counts) for GQL and Cypher
- **Rust examples**: 7 runnable examples in `examples/rust/` covering the core API (basic queries, transactions, parameterized queries, vector search, graph algorithms, WAL persistence, multi-language dispatch)
- **Plan cache invalidation**: query plan cache is automatically cleared after DDL operations (CREATE/DROP INDEX, TYPE, CONSTRAINT, etc.), with manual `clear_plan_cache()` API on `GrafeoDB` and `Session`
- **Cache invalidation counter**: `CacheStats.invalidations` tracks how often DDL clears the plan cache

### Improved

- **Cost model calibration**: recursive plan costing, statistics-aware IO estimation, actual child cardinalities for joins, multi-edge-type expand costing
- **Supply chain audit**: replaced `cargo audit` CI job with `cargo-deny` (licenses, advisories, bans, source verification)
- **Benchmark regression detection**: PRs now run all three criterion suites (arena, index, query) and fail on >10% regression via `benchmark-action`
- **Examples CI**: added `cargo build -p grafeo-examples` to CI checks

### Fixed

- **GQL `-->` shorthand**: parser recognizes `-->` as a directed outgoing edge instead of splitting into `--` and `>`
- **EXISTS bare patterns**: `EXISTS { (a)-[r]->(b) }` without explicit MATCH keyword now works in GQL and Cypher
- **CASE WHEN in aggregates**: expressions like `sum(CASE WHEN ... THEN 1 ELSE 0 END)` resolve correctly in the LPG planner
- **SPARQL parameters**: `execute_sparql_with_params()` now substitutes `$param` values instead of ignoring them

## [0.5.15] - 2026-03-07

Full ecosystem feature profile rework and several graph database nice-to-haves

### Added

- **Ecosystem feature profiles**: `embedded`, `browser`, `server` named profiles across all crates. `storage` convenience group (`wal` + `spill` + `mmap`)
- **WASM multi-variant builds**: AI variant (531 KB gzip) and lite variant (513 KB gzip) via `build-wasm-all.sh`, with `regex-lite` for smaller binaries
- **Savepoints and nested transactions**: `SAVEPOINT`/`ROLLBACK TO`/`RELEASE`, inner `START TRANSACTION` auto-creates savepoints
- **Correlated subqueries**: `EXISTS { ... }`, `COUNT { ... }`, `VALUE { ... }` in WHERE/RETURN
- **Subpath variable binding**: `(p = (a)-[e]->(b)){2,5}` with `length(p)`, `nodes(p)`, `edges(p)`
- **Type system extensions**: `LIST<T>` typed lists with coercion, `IS TYPED RECORD/PATH/GRAPH` predicates, `path()` constructor
- **Graph DDL**: `CREATE GRAPH g2 LIKE g1`, `AS COPY OF`, `CREATE GRAPH g ANY/OPEN`
- **GQLSTATUS diagnostics**: ISO sec 23 status codes and diagnostic records on all query results
- **Catalog procedures**: `CALL db.labels()`, `db.relationshipTypes()`, `db.propertyKeys()` with YIELD
- **Python DataFrame bridge**: `result.to_pandas()`, `result.to_polars()`, `db.nodes_df()`, `db.edges_df()` for zero-friction data science integration

### Fixed

- **Temporal functions**: `local_time()`, `local_datetime()`, `zoned_datetime()` constructors, `date_trunc()` truncation
- **Aggregate separators**: `LISTAGG` and `GROUP_CONCAT` with custom separators and per-language defaults

### Changed

- **Default profile**: facade crate default changed from `full` to `embedded`. All binding crates follow
- **WASM**: default changed to `browser` profile, binary size reduced from 1,001 KB to 513 KB gzipped (49%)

## [0.5.14] - 2026-03-06

Moving crates and lots of small improvements and fixes

### Added

- **EXPLAIN statement**: `EXPLAIN <query>` in GQL and Cypher returns the optimized logical plan tree with pushdown hints (`[index: prop]`, `[range: prop]`, `[label-first]`)
- **WASM size optimization**: `wasm-opt -Oz` applied during release builds
- **NetworkX bridge**: `adj` property and `subgraph(nodes)` method
- **SPARQL built-in functions**: date/time (NOW, YEAR, MONTH, ...), hash (MD5, SHA1, SHA256, SHA384, SHA512), RDF term (LANG, DATATYPE, IRI, BNODE, ...) and RAND
- **GROUP_CONCAT / SAMPLE aggregates**: proper implementations replacing the previous Collect stub

### Fixed

- **Auto-commit for mutations**: single-shot `execute()` calls with INSERT/DELETE/SET now auto-commit instead of silently discarding changes
- **WAL persistence for queries**: mutations via GQL/Cypher now persist to WAL (previously only the CRUD API did)
- **WAL property removal**: `remove_node_property` and `remove_edge_property` now log to WAL
- **Cypher count(\*)**: parses correctly when `count` is tokenized as a keyword
- **SPARQL unary plus**: treated as identity instead of `NOT`
- **CLI fixes**: `data dump`/`data load` now work (JSON Lines), `compact` performs real compaction, `index list` shows per-index details, nonexistent databases error instead of being silently created
- **WASM test suite**: fixed compilation and runtime panics on wasm32

### Changed

- **Node.js `nodeCount`/`edgeCount`**: changed from getter properties to methods (`db.nodeCount()`)
- **Arena allocator**: returns `Result<T, AllocError>` instead of panicking on allocation failure
- **Planner refactor**: split into `planner/lpg/` and `planner/rdf/` with shared operator builders
- **Translator refactor**: shared plan-builder functions extracted into `translators/common.rs`, all 7 translators moved into `query/translators/`
- **Dependency cleanup**: removed unused deps, replaced ahash with foldhash, narrowed tokio features

## [0.5.13] - 2026-03-04

Big language compliance push, schema DDL, time-travel and named graphs

### Improved

- **GQL**: full compliance with ISO/IEC 39075:2024, covering all features practical for a graph database
- **Cypher**: improved openCypher v9 compliance, plus pattern comprehensions, CALL subqueries, FOREACH
- **SPARQL**: improved W3C SPARQL 1.1 compliance (no 1.2/SPARQL Star yet)

#### Infrastructure

- **LPG named graphs**: multi-graph support with per-graph storage, labels, indexes and MVCC versioning (`create_graph()`, `drop_graph()`, `list_graphs()`)
- **Apply operator**: correlated subquery execution for CALL, VALUE, NEXT and pattern comprehensions
- **Temporal types**: `Date`, `Time`, `Duration` with ISO 8601 parsing, arithmetic and component extraction. Python round-trips via `datetime.date`/`datetime.time`

#### Schema / DDL

- **Full schema DDL**: CREATE/DROP/ALTER for NODE TYPE, EDGE TYPE, GRAPH TYPE, INDEX, CONSTRAINT and SCHEMA, with `OR REPLACE`, `IF NOT EXISTS`/`IF EXISTS` and WAL persistence
- **Type definitions**: `CREATE NODE TYPE Person (name STRING NOT NULL, age INT64)` with nullability
- **Index DDL**: `CREATE INDEX ... FOR (n:Label) ON (n.property) [USING TEXT|VECTOR|BTREE]`
- **Constraint enforcement**: UNIQUE, NOT NULL, NODE KEY, EXISTS validated on writes

#### Time-Travel

- **Epoch-based time-travel**: `execute_at_epoch(query, epoch)` runs any query against a historical snapshot. Also available via `set_viewing_epoch()` or `SESSION SET PARAMETER viewing_epoch = <n>`
- **Version history**: `get_node_history(id)` / `get_edge_history(id)` return all versions with creation/deletion epochs

#### GQL Spec Compliance (78% to ~97%)

- **New syntax**: LIKE, CAST to temporal, SET map operations (`= {map}`, `+= {map}`), NODETACH DELETE, RETURN \*/WITH \*, list comprehensions, transaction characteristics, zoned temporals, ALTER DDL, CREATE GRAPH TYPED, stored procedures
- **List property storage**: `reduce()` and list operations work correctly after INSERT with list-valued properties

### Fixed

- **Time-travel scans**: now use pure epoch-based visibility instead of transaction-aware checks
- **LIKE parser**: token existed but was never consumed as an infix operator
- **RETURN \* binder**: was incorrectly rejected as an undefined variable
- **List comprehensions**: planner now handles these in RETURN projections
- **Cypher fixes**: standalone DELETE/SET/REMOVE error messages, `^` power operator, anonymous variable name collisions
- **Temporal comparison**: Date/Time/Timestamp comparisons no longer silently return false

### Improved

- **Test coverage**: 80+ GQL parser tests (was 44), 137 Python compliance tests (was 100), new SPARQL and Cypher suites

## [0.5.12] - 2026-03-02

Two-phase commit, snapshot restore, EXISTS subqueries.

### Added

- **PreparedCommit**: two-phase commit via `session.prepare_commit()`, inspect pending mutations and attach metadata before finalizing
- **Atomic snapshot restore**: `db.restore_snapshot(data)` replaces the database in place, with full pre-validation (store unchanged on error)
- **EXISTS subqueries** (GQL, Cypher): complex inner patterns with multi-hop traversals, property filters and label constraints via semi-join rewrite

### Fixed

- **SET on edge variables**: Cypher translator now correctly handles SET when targeting an edge variable

### Improved

- **Variable-length path traversal**: BFS path tracking uses shared-prefix `Rc` segments instead of cloning full vectors, reducing per-edge cost from O(depth) to O(1)

## [0.5.11] - 2026-03-02

Pluggable storage traits, query language compliance, UNION support.

### Added

- **Pluggable storage**: `GraphStore`/`GraphStoreMut` traits decouple all query operators and algorithms from `LpgStore`. Use `GrafeoDB::with_store(Arc<dyn GraphStoreMut>, Config)` to plug in any backend
- **Type-safe WAL**: `WalEntry` trait and `TypedWal<R>` wrapper constrain WAL record types at compile time, preventing cross-model logging
- **Query language compliance tests**: spec-level integration tests for all 6 query languages
- **Cypher UNION / UNION ALL**: combining query results with duplicate elimination or preservation
- **GQL MERGE on relationships**: `MERGE (a)-[r:TYPE]->(b)` with idempotent edge creation
- **Gremlin traversal steps**: `and()`, `or()`, `not()`, `where()`, `filter()`, `choose()`, `optional()`, `union()`, `coalesce()` and more
- **SPARQL improvements**: DISTINCT, HAVING, FILTER NOT EXISTS / EXISTS

## [0.5.10] - 2026-02-29

Robustness: bidirectional shortest path, crash recovery tests, stress tests.

### Added

- **Skip index for adjacency chunks**: compressed cold chunks maintain a zone-map skip index. `contains_edge(src, dst)` provides O(log n) point lookups; `edges_in_range(src, min, max)` supports efficient range queries
- **Bidirectional BFS shortest path**: meet-in-the-middle BFS expanding smaller frontier first, reducing search space from O(b^d) to O(b^(d/2))

### Improved

- **Crash recovery tests**: 7 deterministic crash injection tests verifying WAL recovery at every crash point
- **Concurrent stress tests**: 6 multi-threaded tests covering concurrent writers, mixed read/write, transaction conflicts, epoch pressure and rapid session lifecycle
- **Hardened panic messages**: ~50 bare `unwrap()` calls converted to `expect()` with invariant descriptions; no behavioral change

## [0.5.9] - 2026-02-28

Compact property storage, snapshot validation, crash injection framework.

### Added

- **Snapshot validation**: `import_snapshot()` pre-validates everything before inserting: rejects duplicate IDs and dangling edge references
- **Crash injection framework**: feature-gated `maybe_crash()` / `with_crash_at()` for deterministic recovery testing, with three WAL crash points. Zero overhead when disabled
- **Backward compatibility tests**: pinned v1 snapshot fixture with 8 regression tests for format stability

### Fixed

- **WASM build with `getrandom` 0.4**: added `wasm_js` crate feature for 0.4.x on wasm32 targets
- **WASM binary size regression**: disabled transitive engine features in bindings-common, reducing WASM gzip from 974 KB to 744 KB

### Improved

- **Compact property storage**: property maps switched from `BTreeMap` to `SmallVec<4>`, so nodes with 4 or fewer properties avoid heap allocation
- **Cost model per-type fanout**: the optimizer now tracks per-edge-type average degree instead of a single global estimate

## [0.5.8] - 2026-02-22

Shared bindings crate, unified query dispatch, Node.js/WASM API expansion.

### Added

- **`grafeo-bindings-common` crate**: shared entity extraction, error classification and JSON conversion for all four bindings (Python, Node.js, C, WASM)
- **Unified query dispatch**: `execute_language(query, "gql"|"cypher"|"sparql"|...)` replaces 18 per-language functions
- **Node.js API parity**: property removal, label management, `info()`, `schema()`, `version()` and transaction isolation levels now match the Python binding
- **WASM expansion**: parameterized queries, per-language convenience methods, proper feature gating
- **Batch edge creation**: `batch_create_edges()` with single lock acquisition for bulk imports

### Improved

- **Incremental statistics**: `compute_statistics()` reads atomic delta counters instead of scanning all entities, reducing refresh from O(n+m) to O(|labels|+|edge_types|)
- **Cost model uses real fanout**: optimizer derives average edge fanout from actual graph statistics instead of a hardcoded 10.0

## [0.5.7] - 2026-02-19

UNWIND property access fix, `algos` feature flag.

### Fixed

- **UNWIND mutation property access**: map property access like `e.src`, `e.weight` in CREATE/SET now resolves correctly. Previously only column references and constants worked, so map properties came back as NULL

### Added

- **`algos` feature flag**: graph algorithms gated behind `algos` (included in `full`). Reduces compile time and binary size when algorithms are not needed

## [0.5.6] - 2026-02-18

UNWIND/FOR list expansion, embedding model config, zero unsafe in property storage.

### Added

- **UNWIND clause**: expand lists into rows for batch processing. Works with literals, parameters (`UNWIND $items AS x`) and vectors. Combine with MATCH + INSERT for bulk edge creation
- **FOR statement** (GQL standard): `FOR x IN [1, 2, 3] RETURN x`, with `WITH ORDINALITY` (1-based) and `WITH OFFSET` (0-based) index tracking
- **Text index auto-sync**: text indexes update automatically on property changes, no manual rebuild needed. WASM bindings added too
- **SPARQL COPY/MOVE/ADD**: graph management operators with source-existence validation and SILENT support
- **Embedding model config**: 3 presets (MiniLM-L6-v2, MiniLM-L12-v2, BGE-small-en-v1.5) with HuggingFace auto-download. Exposed in Python and Node.js
- **Native SSSP procedure**: `CALL grafeo.sssp('node_name', 'weight')` for LDBC Graphanalytics compatibility

### Fixed

- **UNWIND scoping**: MATCH clauses after UNWIND now correctly receive UNWIND variables, scalar values no longer resolve as node IDs and `Value::Vector` is handled alongside `Value::List`
- **`RETURN n` returns full entities**: `MATCH (n) RETURN n` now returns `{_id, _labels, ...properties}` instead of a bare integer ID
- **GQL lexer UTF-8 panic**: multi-byte characters no longer cause boundary panics
- **Scalar column tracking**: Gremlin `.values()`, `.count()` and GQL `WITH expr AS alias` no longer return NULL
- **Vector index rebuild after drop**: works without the old index, infers dimensions from data

### Improved

- **Zero unsafe in property storage**: replaced final `transmute_copy` calls with safe `EntityId` conversions
- **Statistics access**: `statistics()` returns `Arc<Statistics>` instead of deep-cloning on every planner invocation
- **Entity resolution**: moved from 6-site post-processing into the ProjectOperator pipeline for single-pass resolution

## [0.5.5] - 2026-02-16

Filter pushdown, query error positions, transaction fixes.

### Added

- **Filter pushdown**: equality predicates on labeled scans are pushed to the store level. Compound predicates like `WHERE n.name = 'Alix' AND n.age > 30` correctly split: equality pushed down, range kept as post-filter
- **Query error positions**: all six parsers now produce errors with line/column positions and source-caret display

### Fixed

- **Transaction edge type visibility**: edges created within a transaction are now visible to subsequent queries in the same transaction
- **SPARQL INSERT/DELETE DATA with GRAPH clause**: triples now route to the named graph instead of the default graph
- **Compound predicate correctness**: filter pushdown no longer drops non-equality parts of compound predicates

## [0.5.4] - 2026-02-15

### Fixed

- **Multi-pattern CREATE**: `CREATE (:A {id: 'x'}), (:B {id: 'y'})` now creates all nodes instead of only the first

## [0.5.3] - 2026-02-13

### Improved

- **Query error quality**: translator errors now produce `QueryError` with semantic error codes (`GRAFEO-Q002`) instead of generic internal errors. More actionable messages
- **GraphQL range filters**: operator suffixes (`_gt`, `_lt`, etc.) now work on direct query arguments, not just `where` clauses

### Fixed

- **SPARQL `FILTER NOT EXISTS`**: parser now recognizes NOT EXISTS/EXISTS, producing correct anti-join/semi-join plans
- **SPARQL `FILTER REGEX`**: REGEX evaluation was missing from the RDF planner (parser/translator already supported it)

## [0.5.2] - 2026-02-13

### Added

- **CALL procedure support**: invoke any of the 22 built-in graph algorithms from query strings: `CALL grafeo.<algorithm>() [YIELD columns]`. Supported in GQL, Cypher and SQL/PGQ
- **Map literal arguments**: `CALL grafeo.pagerank({damping: 0.85, max_iterations: 20})`
- **Procedure listing**: `CALL grafeo.procedures()` returns all available procedures

## [0.5.1] - 2026-02-12

Hybrid search, built-in embeddings, change data capture. The features that make grafeo-memory work.

### Added

- **BM25 text search** (`text-index`): inverted indexes on string properties with BM25 scoring. Built-in tokenizer with Unicode word boundaries, lowercasing and stop word removal
- **Hybrid search** (`hybrid-search`): combine BM25 text + HNSW vector similarity via RRF or weighted fusion. Single `hybrid_search()` call in Python and Node.js
- **Built-in embeddings** (`embed`, opt-in): in-process embedding generation via ONNX Runtime. Load any `.onnx` model, call `embed_text()`. Adds ~17MB, off by default
- **Change data capture** (`cdc`): track all mutations with before/after property snapshots. Query via `history()`, `history_since()`, `changes_between()`. Available in Python and Node.js

## [0.5.0] - 2026-02-11

Error codes, query timeouts, auto-GC, ~50% memory savings for vector workloads.

### Added

- **Standardized error codes**: all errors carry `GRAFEO-XXXX` codes (Q = query, T = transaction, S = storage, V = validation, X = internal) with `error_code()` and `is_retryable()`
- **Query timeout**: `Config::default().with_query_timeout(Duration::from_secs(30))` stops long-running queries cleanly
- **MVCC auto-GC**: version chains garbage-collected every N commits (default 100, configurable). Also `db.gc()` for manual control

### Improved

- **Topology-only HNSW**: vectors no longer duplicated inside the index; reads on-demand via `VectorAccessor` trait. ~50% memory reduction for vector workloads

## [0.4.4] - 2026-02-11

SQL/PGQ queries, MMR search for RAG, auto-syncing vector indexes, CLI overhaul.

### Added

- **SQL/PGQ support**: query with SQL:2023 syntax, `SELECT ... FROM GRAPH_TABLE (MATCH ... COLUMNS ...)`. Includes path functions, DDL and all bindings
- **MMR search**: diverse, relevant results for RAG pipelines via `mmr_search()` with tunable relevance/diversity balance
- **Filtered vector search**: property equality filters on `vector_search()`, `batch_vector_search()` and `mmr_search()` using pre-computed allowlists for efficient HNSW traversal
- **Incremental vector indexing**: indexes stay in sync automatically as nodes change
- **CLI overhaul**: interactive shell with transactions, meta-commands (`:schema`, `:info`, `:stats`), persistent history, CSV output. Install via `cargo install`, `pip install` or `npm install -g`
- **Configurable cardinality estimation**: tune 9 selectivity parameters via `SelectivityConfig`
- **AdminService trait**: unified introspection and maintenance: `info()`, `detailed_stats()`, `schema()`, `validate()`, `wal_status()`
- **GQL `IN` operator**: `WHERE n.name IN ['Alix', 'Gus']`
- **String escape sequences**: `\'`, `\"`, `\\`, `\n`, `\r`, `\t` in GQL, Cypher, SQL/PGQ

### Fixed

- **Node.js ID validation**: rejects negative, NaN, Infinity and values above `MAX_SAFE_INTEGER`

### Changed

- **Python CLI removed**: replaced by the unified `grafeo-cli` Rust binary

## [0.4.3] - 2026-02-08

Per-database graph model selection, snapshot export/import, expanded WASM APIs.

### Added

- **Database creation options**: choose LPG or RDF per database, configure durability mode, toggle schema constraints
- **Snapshot export/import**: serialize to binary snapshots for backups or WASM persistence via IndexedDB
- **WASM expansion**: `executeWithLanguage()`, `exportSnapshot()`/`importSnapshot()`, `schema()`

## [0.4.2] - 2026-02-08

Grafeo now runs in the browser. WebAssembly bindings with TypeScript definitions at 660 KB gzipped.

### Added

- **WebAssembly bindings** (`@grafeo-db/wasm`): `execute()`, `executeRaw()`, `nodeCount()`, `edgeCount()`, full TypeScript definitions. 660 KB gzipped (target was <800 KB)
- **Feature-gated platform subsystems**: `parallel`, `spill`, `mmap`, `wal` are opt-in, making wasm32 compilation straightforward

## [0.4.1] - 2026-02-08

Go and C bindings. Grafeo now embeds in pretty much any language.

### Added

- **Go bindings** (`github.com/GrafeoDB/grafeo`): full CRUD, multi-language queries, ACID transactions, vector search, batch operations, admin APIs
- **C FFI layer** (`grafeo-c`): C-compatible ABI for embedding Grafeo in any language

## [0.4.0] - 2026-02-07

Node.js/TypeScript bindings, Python vector search and transaction isolation.

### Added

- **Node.js/TypeScript bindings** (`@grafeo-db/js`): full CRUD, async queries across all 5 languages, transactions, native type mapping, TypeScript definitions
- **Python vector support**: pass `list[float]` directly, `grafeo.vector()`, distance functions in GQL, HNSW indexes, k-NN search
- **Python transaction isolation**: `"read_committed"`, `"snapshot"` or `"serializable"` per transaction
- **Batch vector APIs**: `batch_create_nodes()` and `batch_vector_search()` for Python and Node.js

### Fixed

- GQL INSERT with list or `vector()` properties no longer silently drops values
- Multi-hop MATCH queries (3+ hops) no longer return duplicate rows
- GQL multi-hop patterns now correctly filter intermediate nodes by label
- Transaction `execute()` rejects queries after commit/rollback

### Improved

- **HNSW recall and speed**: Vamana-style diversity pruning, pre-normalized cosine vectors, pre-allocated structures
- Query optimizer uses actual store statistics instead of hardcoded defaults

## [0.3.4] - 2026-02-06

Query timing, "did you mean?" suggestions, Python pagination.

### Added

- **Query performance metrics**: every result includes `execution_time_ms` and `rows_scanned`
- **"Did you mean?" suggestions**: typo in a variable or label? Grafeo suggests the closest match
- **Python pagination**: `get_nodes_by_label()` supports `offset` for paging

## [0.3.3] - Unreleased

### Added

- **VectorJoin operator**: graph traversal + vector similarity in a single query
- **Vector zone maps**: skips irrelevant data blocks during vector search
- **Product quantization**: 8-32x memory compression with ~90% recall retention
- **Memory-mapped vector storage**: disk-backed with LRU caching for large datasets
- **Python quantization API**: `ScalarQuantizer`, `ProductQuantizer`, `BinaryQuantizer`

## [0.3.2] - Unreleased

### Added

- **Selective property loading**: fetch only the properties you need, much faster for wide nodes
- **Parallel node scan**: 3-8x speedup on large scans (10K+ nodes) across CPU cores

## [0.3.1] - Unreleased

### Added

- **Vector quantization**: f32 to u8 (scalar) or 1-bit (binary) compression with quantized HNSW search + exact rescoring
- **SIMD acceleration**: 4-8x faster distance computations; auto-selects AVX2/FMA, SSE or NEON
- **Vector batch operations**: `batch_insert()` and `batch_search()` for bulk loading
- **VectorScan operators**: vector similarity integrated into the query execution engine
- **Adaptive WAL flusher**: self-tuning background flush based on actual disk speed
- **Fingerprinted hash index**: sharded with 48-bit fingerprints for near-instant miss detection

## [0.3.0] - Unreleased

Vectors are a first-class type. Graph + vector hybrid queries let you do things no pure vector database can.

### Added

- **Vector type**: native storage with dimension-aware schema validation
- **Distance functions**: cosine, euclidean, dot product, manhattan
- **HNSW index**: O(log n) approximate nearest neighbor with tunable presets (`high_recall()`, `fast()`). Also brute-force k-NN with optional predicate filtering
- **GQL vector syntax**: `vector([...])` literals, distance functions, `CREATE VECTOR INDEX`
- **SPARQL vector functions**: `COSINE_SIMILARITY()`, `EUCLIDEAN_DISTANCE()`, `DOT_PRODUCT()`, `MANHATTAN_DISTANCE()`
- **Serializable snapshot isolation**: `ReadCommitted`, `SnapshotIsolation` or `Serializable` per transaction

---

## [0.2.7] - 2026-02-05

Parallel execution primitives, second-chance LRU cache.

### Added

- **Second-chance LRU cache**: lock-free access marking for concurrent workloads
- **Parallel fold-reduce**: `parallel_count`, `parallel_sum`, `parallel_stats`, `parallel_partition` and a composable collector trait

---

## [0.2.6] - 2026-02-04

Zone map filtering, clustering coefficient, faster batch reads.

### Added

- **Local clustering coefficient**: triangle counting with parallel execution
- **Chunk-level zone map filtering**: skip entire data chunks when predicates can't match

### Improved

- Batch property retrieval acquires a single lock instead of one per entity

---

## [0.2.5] - 2026-02-03

Full SPARQL functions, platform allocators, batch property APIs.

### Added

- **Full SPARQL function coverage**: string, type, math functions and REGEX
- **EXISTS/NOT EXISTS**: semi-join and anti-join subqueries
- **Platform allocators**: optional jemalloc (Linux/macOS) or mimalloc (Windows) for 10-20% faster allocations
- **Batch property APIs**, compound predicate pushdown, range queries with zone map pruning

### Improved

- Community detection now O(E) instead of O(V^2 E), roughly 100-500x faster on large graphs

---

## [0.2.4b] - 2026-02-02

Fixed release workflow `--exclude` flag (requires `--workspace`).

## [0.2.4] - 2026-02-02

Benchmark-driven optimizations: lock-free reads, direct lookups, faster filters.

### Improved

- **Lock-free concurrent reads**: hash indexes use DashMap, 4-6x improvement under concurrency
- **Direct lookup APIs**: O(1) point reads bypassing query planning, 10-20x faster than MATCH
- **Filter performance**: 20-50x improvement for equality and range filters

---

## [0.2.3] - Unreleased

### Added

- **Succinct data structures** (`succinct-indexes`): O(1) rank/select bitvectors, Elias-Fano, wavelet trees
- **Block-STM parallel execution** (`block-stm`): optimistic parallel transactions, 3-4x batch speedup
- **Ring index for RDF** (`ring-index`): compact triple storage via wavelet trees (~3x space reduction)
- **Query plan caching**: repeated queries skip parsing and optimization, 5-10x speedup

---

## [0.2.2] - Unreleased

### Added

- **Bidirectional edge indexing**: `edges_to()`, `in_degree()`, `out_degree()`
- **NUMA-aware scheduling**: work-stealing prefers same-node to minimize cross-node memory access
- **Leapfrog TrieJoin**: worst-case optimal joins for cyclic patterns, O(N^1.5) vs O(N^2)

---

## [0.2.1] - Unreleased

### Added

- **Tiered version index**: hot/cold separation for memory-efficient MVCC
- **Compressed epoch store**: zone maps for predicate pushdown on archived data
- **Epoch freeze**: compress and archive old epochs to reclaim memory

---

## [0.2.0] - 2026-02-01

Performance foundation: factorized execution to avoid Cartesian products in multi-hop queries.

### Added

- **Factorized execution**: avoids Cartesian product materialization, inspired by [Kuzu](https://kuzudb.com/)

### Changed

- Switched from Python-based pre-commit to [prek](https://github.com/j178/prek) (Rust-native, faster)

---

## [0.1.4] - 2026-01-31

Label removal, Python label APIs, all languages on by default.

### Added

- **REMOVE clause**: `REMOVE n:Label` and `REMOVE n.property` in GQL
- **Label APIs**: `add_node_label()`, `remove_node_label()`, `get_node_labels()` in Python
- **RDF transactions**: SPARQL now supports proper commit/rollback

### Changed

- All query languages enabled by default, no feature flags needed

## [0.1.3] - 2026-01-30

CLI, Python admin APIs, adaptive execution, property compression.

### Added

- **CLI** (`grafeo-cli`): inspect, backup, export, manage WAL, compact databases
- **Admin APIs**: Python bindings for `info()`, `detailed_stats()`, `schema()`, `validate()`
- **Adaptive execution**: runtime re-optimization when cardinality estimates deviate 3x+ from actuals
- **Property compression**: dictionary, delta, RLE codecs with hot buffer pattern

### Improved

- Query optimizer: projection pushdown, better join reordering, histogram-based cardinality estimation

## [0.1.2] - 2026-01-29

Python test suite, documentation pass.

### Added

- Comprehensive Python test suite covering LPG, RDF, all 5 query languages and plugins
- Docstring pass across all crates

## [0.1.1] - Unreleased

### Added

- **GQL parser**: full ISO/IEC 39075 support
- **Multi-language**: Cypher, Gremlin, GraphQL, SPARQL translators
- **MVCC transactions**: snapshot isolation
- **Indexes**: hash, B-tree, trie, adjacency
- **Storage**: in-memory and write-ahead log
- **Python bindings**: PyO3-based API

### Changed

- Renamed from Graphos to Grafeo, reset version to 0.1.0

## [0.1.0] - Unreleased

### Added

- **Core architecture**: modular crate structure (common, core, adapters, engine, python)
- **Graph models**: LPG and RDF triple store
- **In-memory storage**: fast graph operations without persistence overhead

---

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
