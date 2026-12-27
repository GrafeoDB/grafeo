/// Dart spec runner for .gtest files.
///
/// Discovers all .gtest files under tests/spec/, parses them with a line-based
/// parser (no YAML dependency), and creates `package:test` groups and tests
/// that execute queries through the Dart GrafeoDB bindings.
///
/// Run with:
///   dart test spec_runner_test.dart
library;

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:crypto/crypto.dart' as crypto;
import 'package:grafeo/grafeo.dart';
import 'package:test/test.dart';

import 'tck_values.dart';

// =============================================================================
// Paths
// =============================================================================

/// The repository root, found from the working directory.
final _repoRoot = _resolveRepoRoot();

/// The directory whose .gtest files the run reads: tests/spec, or GRAFEO_SPEC_ROOT (the runner
/// probes), relative to the repository or absolute.
final _specDir = _resolveSpecDir();
final _datasetsDir = Directory('${_repoRoot.path}/tests/spec/datasets');

Directory _resolveRepoRoot() {
  // Walk up from the working directory until we find Cargo.toml (repo root).
  var dir = Directory.current;
  while (dir.path != dir.parent.path) {
    if (File('${dir.path}/Cargo.toml').existsSync()) return dir;
    dir = dir.parent;
  }
  // Fallback: assume cwd is repo root
  return Directory.current;
}

Directory _resolveSpecDir() {
  final root = Platform.environment['GRAFEO_SPEC_ROOT'];
  if (root == null || root.isEmpty) return Directory('${_repoRoot.path}/tests/spec');
  // `Directory.isAbsolute` knows every form of a root, a UNC one (`\\server\share`) included.
  return Directory(Directory(root).isAbsolute ? root : '${_repoRoot.path}/$root');
}

// =============================================================================
// Language dispatch
// =============================================================================

/// Normalise a language key to the string accepted by `executeLanguage`.
String _normaliseLanguage(String lang) {
  return switch (lang) {
    'sql_pgq' => 'sql-pgq',
    _ => lang,
  };
}

/// Cached set of compiled feature flags from db.info().
Set<String>? _compiledFeatures;

Set<String> _getCompiledFeatures() {
  if (_compiledFeatures == null) {
    final db = GrafeoDB.memory();
    try {
      final info = db.info();
      final features = info['features'] as List<dynamic>;
      _compiledFeatures = features.map((e) => e.toString()).toSet();
    } finally {
      db.close();
    }
  }
  return _compiledFeatures!;
}

/// Capabilities provided by this runner itself (not compiled into the native
/// library). For example, Dart natively supports 64-bit integers, so
/// "int64-safe" is always available.
const _runnerCapabilities = {'int64-safe'};

/// Check whether a language or feature requirement is available.
bool _isAvailable(String requirement) {
  final key = _normaliseLanguage(requirement).replaceAll('_', '-');
  if (key == 'gql' || key.isEmpty) return true;
  // Compound language key: "graphql-rdf" requires both "graphql" and "rdf"
  if (key == 'graphql-rdf') {
    return _getCompiledFeatures().containsAll(['graphql', 'rdf']);
  }
  return _getCompiledFeatures().contains(key) || _runnerCapabilities.contains(key);
}

// =============================================================================
// Query execution helpers
// =============================================================================

/// Execute a query in the given [language] via `executeLanguage`.
QueryResult _executeQuery(
  GrafeoDB db,
  String language,
  String query, {
  Map<String, String>? params,
}) {
  final lang = _normaliseLanguage(language);
  final coerced = _coerceParams(params);
  if (lang == 'gql' || lang.isEmpty) {
    return coerced != null
        ? db.executeWithParams(query, coerced)
        : db.execute(query);
  }
  return db.executeLanguage(lang, query, params: coerced);
}

// The number syntax of the Rust reference runner (crates/grafeo-spec-tests/
// build.rs): decimal only. int.tryParse and double.tryParse also read `0x1F`,
// `Infinity` and `NaN`, which the reference runner keeps as strings.
final _decimalInteger = RegExp(r'^[+-]?[0-9]+$');
final _decimalNumber =
    RegExp(r'^[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$');

/// The prefix of a JSON string that stands for an integer past 64 bits (a NUL,
/// which a JSON string can only hold escaped, so no parameter text has it).
const _wideMark = '\u0000wide:';

/// [json] with each integer past 64 bits outside a string written as a string
/// of [_wideMark] and its digits.
String _markWideIntegers(String json) {
  final out = StringBuffer();
  var i = 0;
  while (i < json.length) {
    final c = json[i];
    if (c == '"') {
      final start = i;
      i++;
      while (i < json.length && json[i] != '"') {
        i += json[i] == r'\' ? 2 : 1;
      }
      i++;
      out.write(json.substring(start, i.clamp(0, json.length)));
    } else if (c == '-' || RegExp(r'[0-9]').hasMatch(c)) {
      final match =
          RegExp(r'-?[0-9]+([.eE][-+0-9.eE]*)?').matchAsPrefix(json, i)!;
      final token = match.group(0)!;
      if (match.group(1) == null && int.tryParse(token) == null) {
        out.write(jsonEncode('$_wideMark$token'));
      } else {
        out.write(token);
      }
      i = match.end;
    } else {
      out.write(c);
      i++;
    }
  }
  return out.toString();
}

/// The value of a parameter written as [text] in a .gtest file, by the rule of
/// the Rust reference runner that every runner follows: a quoted value is a
/// string, whatever it reads like; a bare value starting with `[` or `{` is
/// JSON, whose numbers follow the rule of bare ones; a bare decimal integer
/// is an int, or a BigInt past 64 bits, which the binding types (an exact
/// DECIMAL up to 38 digits, an error past that), and any other bare decimal
/// number a double, an error past the f64 range; a bare `true` or `false` is
/// a bool; any other bare value is a string.
dynamic _paramValue(String text) {
  text = text.trim();
  if (_isQuoted(text)) return _unquote(text);
  if (text.startsWith('[') || text.startsWith('{')) {
    // jsonDecode makes an integer past 64 bits a double, so those are marked
    // first and come back as BigInts; a number past the f64 range (1e400)
    // decodes as infinity, which is an error.
    final value = jsonDecode(_markWideIntegers(text), reviver: (key, value) {
      if (value is String && value.startsWith(_wideMark)) {
        return BigInt.parse(value.substring(_wideMark.length));
      }
      return value;
    });
    if (_hasInfinity(value)) {
      throw FormatException('a number in parameter $text is out of the f64 range');
    }
    return value;
  }
  if (_decimalInteger.hasMatch(text)) {
    return int.tryParse(text) ?? BigInt.parse(text);
  }
  if (_decimalNumber.hasMatch(text)) {
    final number = double.parse(text);
    if (!number.isFinite) {
      throw FormatException('parameter $text is out of the f64 range');
    }
    return number;
  }
  if (text == 'true' || text == 'false') return text == 'true';
  // A bare null is null; a quoted 'null' is the string
  if (text == 'null') return null;
  return text;
}

/// Whether a decoded JSON [value] holds a number past the f64 range.
bool _hasInfinity(dynamic value) {
  if (value is double) return value.isInfinite;
  if (value is List) return value.any(_hasInfinity);
  if (value is Map) return value.values.any(_hasInfinity);
  return false;
}

/// Type each parameter by [_paramValue]; null when there are none.
Map<String, dynamic>? _coerceParams(Map<String, String>? raw) {
  if (raw == null || raw.isEmpty) return null;
  return raw.map((key, text) => MapEntry(key, _paramValue(text)));
}

/// Load a dataset, one statement per line: GQL from a `.setup` file, SPARQL Update from a
/// `.ru` file.
void _loadDataset(GrafeoDB db, String datasetName) {
  var setupFile = File('${_datasetsDir.path}/$datasetName.setup');
  final updateFile = File('${_datasetsDir.path}/$datasetName.ru');
  var language = 'gql';
  if (updateFile.existsSync()) {
    if (setupFile.existsSync()) {
      throw _RunnerFault(
          "Dataset '$datasetName' is both ${setupFile.path} and ${updateFile.path}");
    }
    setupFile = updateFile;
    language = 'sparql';
  }
  if (!setupFile.existsSync()) {
    throw _RunnerFault('Dataset file not found: ${setupFile.path}');
  }
  final content = setupFile.readAsStringSync();
  for (final line in content.split(RegExp(r'\r?\n'))) {
    final trimmed = line.trim();
    if (trimmed.isEmpty || trimmed.startsWith('#')) continue;
    _executeQuery(db, language, trimmed);
  }
}

// =============================================================================
// Value serialization (canonical format matching Rust runner)
// =============================================================================

/// Convert a Dart value to the canonical string representation used by
/// the Rust spec runner's `value_to_string`.
String _valueToString(dynamic val) {
  if (val == null) return 'null';
  if (val is bool) return val ? 'true' : 'false';
  // An RDF term as its lexical form, a blank node as `_:` and its label
  if (val is RdfTerm) {
    return val.type == RdfTermType.blankNode ? '_:${val.value}' : val.value;
  }
  if (val is int) return val.toString();
  if (val is double) {
    if (val.isNaN) return 'NaN';
    if (val.isInfinite) return val > 0 ? 'Infinity' : '-Infinity';
    // Rust's Display for f64 drops ".0" for whole numbers.
    if (val == val.truncateToDouble() && val.abs() < (1 << 53)) {
      return val.toInt().toString();
    }
    return val.toString();
  }
  if (val is List) {
    final inner = val.map(_valueToString).join(', ');
    return '[$inner]';
  }
  if (val is Map) {
    // Temporal type-tagged objects from C FFI: {"$date": "2024-06-15"}
    if (val.length == 1) {
      final key = val.keys.first.toString();
      switch (key) {
        case r'$date':
        case r'$time':
        case r'$datetime':
        case r'$zoned_datetime':
        case r'$duration':
          return val.values.first.toString();
        case r'$timestamp_us':
          return (val.values.first as num).toInt().toString();
      }
    }
    // Duration: {months, days, nanos} -> ISO 8601
    if (val.length == 3 &&
        val.containsKey('months') &&
        val.containsKey('days') &&
        val.containsKey('nanos')) {
      return _durationToIso(
        (val['months'] as num).toInt(),
        (val['days'] as num).toInt(),
        (val['nanos'] as num).toInt(),
      );
    }
    final entries = val.entries
        .map((e) => '${e.key}: ${_valueToString(e.value)}')
        .toList()
      ..sort();
    return '{${entries.join(', ')}}';
  }
  if (val is DateTime) return val.toIso8601String();
  if (val is Duration) {
    // Format as ISO duration
    final hours = val.inHours;
    final minutes = val.inMinutes.remainder(60);
    final seconds = val.inSeconds.remainder(60);
    final buf = StringBuffer('PT');
    if (hours > 0) buf.write('${hours}H');
    if (minutes > 0) buf.write('${minutes}M');
    if (seconds > 0 || (hours == 0 && minutes == 0)) buf.write('${seconds}S');
    return buf.toString();
  }
  return val.toString();
}

/// Convert {months, days, nanos} to ISO 8601 duration string.
String _durationToIso(int totalMonths, int days, int nanos) {
  final years = totalMonths ~/ 12;
  final months = totalMonths % 12;
  final hours = nanos ~/ 3600000000000;
  var rem = nanos % 3600000000000;
  final minutes = rem ~/ 60000000000;
  rem = rem % 60000000000;
  final seconds = rem ~/ 1000000000;
  final subNanos = rem % 1000000000;

  final buf = StringBuffer('P');
  if (years != 0) buf.write('${years}Y');
  if (months != 0) buf.write('${months}M');
  if (days != 0) buf.write('${days}D');

  final timeBuf = StringBuffer();
  if (hours != 0) timeBuf.write('${hours}H');
  if (minutes != 0) timeBuf.write('${minutes}M');
  if (seconds != 0 || subNanos != 0) {
    if (subNanos != 0) {
      final frac = subNanos.toString().padLeft(9, '0').replaceAll(RegExp(r'0+$'), '');
      timeBuf.write('$seconds.${frac}S');
    } else {
      timeBuf.write('${seconds}S');
    }
  }
  if (timeBuf.isNotEmpty) {
    buf.write('T');
    buf.write(timeBuf);
  }

  final result = buf.toString();
  return result == 'P' ? 'P0D' : result;
}

// =============================================================================
// RDF terms (mirrors term_to_string, normalize_expected_term and assert_terms
// in grafeo-spec-tests/src/lib.rs)
// =============================================================================

const _xsd = 'http://www.w3.org/2001/XMLSchema#';
const _rdf = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#';

/// A literal's text as N-Triples writes it, between the quotes.
String _escapeLexical(String text) => text
    .replaceAll('\\', '\\\\')
    .replaceAll('"', '\\"')
    .replaceAll('\n', '\\n')
    .replaceAll('\r', '\\r')
    .replaceAll('\t', '\\t');

/// A result cell as the N-Triples form of the RDF term it holds: `<iri>`,
/// `_:label`, `"text"` (an xsd:string), `"text"@tag` or `"text"^^<datatype>`;
/// `null` when unbound. Anything that is not an RDF term fails: a `terms:`
/// expectation compares terms only.
String _termToString(dynamic val) {
  if (val == null) return 'null';
  if (val is! RdfTerm) {
    fail('a terms: expectation got a value that is not an RDF term: $val');
  }
  switch (val.type) {
    case RdfTermType.iri:
      return '<${val.value}>';
    case RdfTermType.blankNode:
      return '_:${val.value}';
    case RdfTermType.literal:
      final text = _escapeLexical(val.value);
      final language = val.language;
      if (language != null && language.isNotEmpty) {
        return '"$text"@${language.toLowerCase()}';
      }
      final datatype = val.literalDatatype ?? '${_xsd}string';
      return datatype == '${_xsd}string' ? '"$text"' : '"$text"^^<$datatype>';
  }
}

/// An expected term in the form [_termToString] gives: an `xsd:` or `rdf:`
/// datatype expanded, an explicit xsd:string dropped and a language tag
/// lowercased.
String _normalizeExpectedTerm(String expected) {
  if (expected.isEmpty || expected == 'null') return 'null';
  if (!expected.startsWith('"')) return expected;
  final end = expected.lastIndexOf('"');
  if (end == 0) return expected;
  final text = expected.substring(1, end);
  final suffix = expected.substring(end + 1);
  if (suffix.startsWith('@'))
    return '"$text"@${suffix.substring(1).toLowerCase()}';
  if (suffix.startsWith('^^')) {
    final datatype = suffix.substring(2);
    final String iri;
    if (datatype.startsWith('xsd:')) {
      iri = _xsd + datatype.substring(4);
    } else if (datatype.startsWith('rdf:')) {
      iri = _rdf + datatype.substring(4);
    } else {
      iri = datatype
          .replaceFirst(RegExp(r'^<'), '')
          .replaceFirst(RegExp(r'>$'), '');
    }
    return iri == '${_xsd}string' ? '"$text"' : '"$text"^^<$iri>';
  }
  return expected;
}

/// Assert that each cell holds the exact RDF term [expected] names, in order
/// when [ordered], as a multiset otherwise. A blank node matches a blank node;
/// in order, the labels must also correspond one to one.
void _assertTerms(
  QueryResult result,
  List<List<String>> expected,
  bool ordered,
) {
  final columns = result.columns;
  final actual = [
    for (final row in result.rows)
      [for (final col in columns) _termToString(row[col])],
  ];
  final want = [
    for (final row in expected)
      [for (final cell in row) _normalizeExpectedTerm(cell)],
  ];
  List<String> withoutLabels(List<List<String>> rows) => [
    for (final row in rows)
      [
        for (final cell in row) cell.startsWith('_:') ? '_:' : cell,
      ].join('\u0001'),
  ];
  final got = withoutLabels(actual);
  final exp = withoutLabels(want);
  if (!ordered) {
    got.sort();
    exp.sort();
  }
  expect(
    got,
    equals(exp),
    reason: 'terms differ\nactual:   $actual\nexpected: $want',
  );
  if (!ordered) return;
  final pairs = <String, String>{};
  final back = <String, String>{};
  for (var i = 0; i < actual.length; i++) {
    for (var j = 0; j < actual[i].length; j++) {
      final a = actual[i][j];
      if (!a.startsWith('_:')) continue;
      final e = want[i][j];
      expect(
        pairs.putIfAbsent(e, () => a),
        equals(a),
        reason: '$e names two blank nodes',
      );
      expect(
        back.putIfAbsent(a, () => e),
        equals(e),
        reason: 'blank node $a has two names',
      );
    }
  }
}

/// Convert a QueryResult to rows of canonical strings.
List<List<String>> _resultToRows(QueryResult result) {
  final columns = result.columns;
  final rows = <List<String>>[];
  for (final row in result.rows) {
    final r = <String>[];
    for (final col in columns) {
      r.add(_valueToString(row[col]));
    }
    rows.add(r);
  }
  return rows;
}

// =============================================================================
// Assertions
// =============================================================================

/// Assert rows match after sorting both sides.
void _assertRowsSorted(QueryResult result, List<List<String>> expected) {
  final actual = _resultToRows(result);
  final sortedActual = List<List<String>>.from(actual)
    ..sort((a, b) => a.join('|').compareTo(b.join('|')));
  final sortedExpected = List<List<String>>.from(expected)
    ..sort((a, b) => a.join('|').compareTo(b.join('|')));

  expect(sortedActual.length, equals(sortedExpected.length),
      reason:
          'Row count mismatch: got ${sortedActual.length}, '
          'expected ${sortedExpected.length}\n'
          'Actual: $sortedActual\nExpected: $sortedExpected');

  for (var i = 0; i < sortedActual.length; i++) {
    for (var j = 0; j < sortedActual[i].length; j++) {
      expect(sortedActual[i][j], equals(sortedExpected[i][j]),
          reason:
              'Mismatch at sorted row $i, col $j: '
              "got '${sortedActual[i][j]}', expected '${sortedExpected[i][j]}'\n"
              'Actual row: ${sortedActual[i]}\n'
              'Expected row: ${sortedExpected[i]}');
    }
  }
}

/// Assert rows match in exact order.
void _assertRowsOrdered(QueryResult result, List<List<String>> expected) {
  final actual = _resultToRows(result);

  expect(actual.length, equals(expected.length),
      reason:
          'Row count mismatch: got ${actual.length}, '
          'expected ${expected.length}\n'
          'Actual: $actual\nExpected: $expected');

  for (var i = 0; i < actual.length; i++) {
    for (var j = 0; j < actual[i].length; j++) {
      expect(actual[i][j], equals(expected[i][j]),
          reason:
              'Mismatch at row $i, col $j: '
              "got '${actual[i][j]}', expected '${expected[i][j]}'\n"
              'Actual row: ${actual[i]}\n'
              'Expected row: ${expected[i]}');
    }
  }
}

/// Assert rows match with floating-point tolerance.
void _assertRowsWithPrecision(
  QueryResult result,
  List<List<String>> expected,
  int precision,
) {
  final actual = _resultToRows(result);
  final tolerance = math.pow(10, -precision).toDouble();

  expect(actual.length, equals(expected.length),
      reason:
          'Row count mismatch: got ${actual.length}, '
          'expected ${expected.length}');

  for (var i = 0; i < actual.length; i++) {
    for (var j = 0; j < actual[i].length; j++) {
      final a = actual[i][j];
      final e = expected[i][j];
      final af = double.tryParse(a);
      final ef = double.tryParse(e);
      if (af != null && ef != null) {
        expect((af - ef).abs() < tolerance, isTrue,
            reason:
                'Float mismatch at row $i, col $j: '
                'got $af, expected $ef (tolerance $tolerance)');
      } else {
        expect(a, equals(e),
            reason: "Mismatch at row $i, col $j: got '$a', expected '$e'");
      }
    }
  }
}

/// Assert that columns match.
void _assertColumns(QueryResult result, List<String> expected) {
  expect(result.columns, equals(expected),
      reason:
          'Column mismatch: got ${result.columns}, expected $expected');
}

/// Assert that the MD5 hash of sorted, pipe-delimited rows matches.
/// Mirrors assert_hash in the Rust runner.
void _assertHash(QueryResult result, String expectedHash) {
  final rows = _resultToRows(result);
  rows.sort((a, b) => a.join('|').compareTo(b.join('|')));

  final sink = AccumulatorSink<crypto.Digest>();
  final output = crypto.md5.startChunkedConversion(sink);
  for (final row in rows) {
    output.add(utf8.encode('${row.join('|')}\n'));
  }
  output.close();
  final actualHash = sink.events.single.toString();

  expect(actualHash, equals(expectedHash),
      reason: 'Hash mismatch: got $actualHash, expected $expectedHash\n'
          'Rows: $rows');
}

/// Accumulator sink for chunked hash computation.
class AccumulatorSink<T> implements Sink<T> {
  final events = <T>[];

  @override
  void add(T event) => events.add(event);

  @override
  void close() {}
}

// =============================================================================
// .gtest line-based parsing (no YAML dependency)
// =============================================================================

/// Parsed metadata from a .gtest file.
class _Meta {
  String language;
  String dataset;
  List<String> requires;
  List<String> tags;

  /// How `values:` cells read: `strict`, or `tck`, where a quoted cell also matches a
  /// temporal by its Cypher toString().
  String valuesDialect = 'strict';

  /// The data model, `lpg` or `rdf`.
  String model = '';

  _Meta({
    this.language = 'gql',
    this.dataset = 'empty',
    List<String>? requires,
    List<String>? tags,
  })  : requires = requires ?? [],
        tags = tags ?? [];
}

/// Parsed expect block from a test case.
class _Expect {
  List<List<String>> rows;
  bool ordered;
  int? count;
  bool empty;
  String? error;
  String? gqlStatus;
  String? hash;
  int? precision;
  List<String> columns;

  /// Rows of RDF terms in N-Triples form, each cell compared as the exact term.
  List<List<String>> terms = [];

  /// The codes of the warnings the statement raises, in the result's order (by
  /// code): none without the key, so every test that runs to a result also
  /// checks that it raises no other warning.
  List<String> warnings = [];

  /// An expect key no runner reads: the test fails on it, as it would
  /// otherwise check nothing.
  String? unknownKey;

  /// A `values:` table in the TCK's value notation, its first row the columns.
  String? values;

  /// Whether every list in [values] compares as a bag.
  bool unorderedLists = false;

  /// The statement's side effects (`side_effects:`), null when not checked; a key not
  /// named is 0.
  Map<String, int>? sideEffects;

  _Expect({
    List<List<String>>? rows,
    this.ordered = false,
    this.count,
    this.empty = false,
    this.error,
    this.gqlStatus,
    this.hash,
    this.precision,
    List<String>? columns,
  })  : rows = rows ?? [],
        columns = columns ?? [];
}

/// Parsed test case.
class _TestCase {
  String name;
  String? query;
  List<String> statements;
  List<String> setup;

  /// GQL statements run before [setup], whatever the file's language.
  List<String> setupGql = [];
  String? skip;

  /// Runners that skip the case for a gap of their binding (`runner_gap:`).
  _RunnerGap? runnerGap;

  /// The settings the case's database opens with (`config:`), by their gtest
  /// key; the defaults when empty.
  Map<String, int> config = {};

  /// The spec and the issue of a case expected to fail (`xfail:`), null otherwise.
  _Xfail? xfail;

  /// A runner probe (`probe:`), only in a file under a spec-probes directory.
  String? probe;
  String? language;
  String? dataset;
  _Expect expect;
  Map<String, String> variants;
  List<String> tags;
  List<String> requires;

  /// Each parameter value as the file writes it, quotes included: whether it
  /// was quoted decides its type (see [_paramValue]).
  Map<String, String> params;

  _TestCase({
    this.name = '',
    this.query,
    List<String>? statements,
    List<String>? setup,
    this.skip,
    this.probe,
    this.language,
    this.dataset,
    _Expect? expect,
    Map<String, String>? variants,
    List<String>? tags,
    List<String>? requires,
    Map<String, String>? params,
  })  : statements = statements ?? [],
        setup = setup ?? [],
        expect = expect ?? _Expect(),
        variants = variants ?? {},
        tags = tags ?? [],
        requires = requires ?? [],
        params = params ?? {};
}

/// The spec a case's expected result is held against and the issue that fixes it (`#N` or
/// `fix in X.Y.Z`).
class _Xfail {
  String spec = '';
  String issue = '';

  /// The runners where the case passes all the same and must (`passes_in:`).
  List<String> passesIn = [];
}

/// A gap of some runners' bindings: those runners skip the case, naming the reason and the
/// issue that closes the gap.
class _RunnerGap {
  List<String> runners = [];
  String issue = '';
  String reason = '';
}

/// The runners a `runner_gap:` or `passes_in:` may name.
const _knownRunners = {'rust', 'python', 'node', 'wasm', 'go', 'csharp', 'dart'};

/// The keys a `config:` may set: Config settings every binding exposes.
const _configKeys = ['path_search_budget'];

/// A `config:` value as the file writes it: an inline map of [_configKeys] to
/// positive integers (`{path_search_budget: 1048576}`). An unknown or repeated
/// key is refused, never ignored.
Map<String, int> _parseConfig(String text) {
  final inner = text.trim();
  if (!inner.startsWith('{') ||
      !inner.endsWith('}') ||
      inner.substring(1, inner.length - 1).trim().isEmpty) {
    throw FormatException("config must be an inline map of settings, got '$text'");
  }
  final settings = <String, int>{};
  for (final entry in inner.substring(1, inner.length - 1).split(',')) {
    final colon = entry.indexOf(':');
    final key = colon < 0 ? '' : entry.substring(0, colon).trim();
    final value = colon < 0 ? '' : entry.substring(colon + 1).trim();
    if (key.isEmpty) {
      throw FormatException("config entry '${entry.trim()}' is not 'key: value'");
    }
    if (settings.containsKey(key)) {
      throw FormatException("config sets '$key' twice");
    }
    if (!_configKeys.contains(key)) {
      throw FormatException("unknown config key '$key' (known: ${_configKeys.join(', ')})");
    }
    final number = RegExp(r'^[0-9]+$').hasMatch(value) ? int.tryParse(value) : null;
    if (number == null || number == 0) {
      throw FormatException("config '$key' needs a positive integer, got '$value'");
    }
    settings[key] = number;
  }
  return settings;
}

/// A case's fresh in-memory database, with its `config:` settings when it has
/// any.
GrafeoDB _openCase(Map<String, int> config) {
  if (config.isEmpty) return GrafeoDB.memory();
  int? pathSearchBudget;
  for (final MapEntry(:key, :value) in config.entries) {
    switch (key) {
      case 'path_search_budget':
        pathSearchBudget = value;
      default:
        throw FormatException("unknown config key '$key'");
    }
  }
  return GrafeoDB.openWithOptions(
      null, GrafeoOptions(pathSearchBudget: pathSearchBudget));
}

/// The keys of `side_effects:`, as the openCypher TCK names them.
const _sideEffectKeys = {
  '+nodes', '-nodes', '+relationships', '-relationships',
  '+labels', '-labels', '+properties', '-properties',
};

List<String> _knownRunnersOf(List<String> runners) {
  for (final runner in runners) {
    if (!_knownRunners.contains(runner)) throw FormatException("unknown runner '$runner'");
  }
  return runners;
}

/// The `key: value` lines indented under the key at `ctx.lines[ctx.idx]`.
List<(String, String)> _nestedPairs(_ParseContext ctx) {
  int indent(String line) => line.length - line.trimLeft().length;
  final own = indent(ctx.lines[ctx.idx]);
  ctx.idx++;
  final pairs = <(String, String)>[];
  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.isEmpty || trimmed.startsWith('#')) {
      ctx.idx++;
      continue;
    }
    if (indent(line) <= own) break;
    final kv = _parseKV(trimmed);
    if (kv == null) throw FormatException("not a key at line ${ctx.idx + 1}: '$trimmed'");
    pairs.add(kv);
    ctx.idx++;
  }
  return pairs;
}

/// A `runner_gap:` at `ctx.lines[ctx.idx]`: its runners, issue and reason, all required.
_RunnerGap _parseRunnerGap(_ParseContext ctx) {
  final gap = _RunnerGap();
  for (final (key, value) in _nestedPairs(ctx)) {
    switch (key) {
      case 'runners':
        gap.runners = _knownRunnersOf(_parseYamlList(value));
      case 'issue':
        gap.issue = _unquote(value);
      case 'reason':
        gap.reason = _unquote(value);
      default:
        throw FormatException("unknown runner_gap key '$key'");
    }
  }
  if (gap.runners.isEmpty || gap.issue.trim().isEmpty || gap.reason.trim().isEmpty) {
    throw FormatException('a runner_gap names its `runners:`, `issue:` and `reason:`');
  }
  return gap;
}

/// The counts of a `side_effects:` key whose value is [value]: `{}`, or one key per line below.
Map<String, int> _parseSideEffects(_ParseContext ctx, String value) {
  if (value == '{}') {
    ctx.idx++;
    return {};
  }
  if (value.isNotEmpty) throw FormatException("`side_effects:` is `{}` or one key per line, not '$value'");
  final counts = <String, int>{};
  for (final (key, count) in _nestedPairs(ctx)) {
    final n = int.tryParse(count);
    if (!_sideEffectKeys.contains(key) || n == null) throw FormatException("bad side effect '$key: $count'");
    counts[key] = n;
  }
  return counts;
}

/// Parsed .gtest file.
class _GtestFile {
  final _Meta meta;
  final List<_TestCase> tests;

  _GtestFile(this.meta, this.tests);
}

/// Mutable parse context that tracks the current line position.
class _ParseContext {
  final List<String> lines;
  int idx;

  _ParseContext(this.lines, [this.idx = 0]);
}

// ---------------------------------------------------------------------------
// Top-level parser
// ---------------------------------------------------------------------------

/// Parse a .gtest file using the line-based parser.
_GtestFile _parseGtestFile(File file) {
  final content = file.readAsStringSync();
  final lines = content.split(RegExp(r'\r?\n'));
  final ctx = _ParseContext(lines);

  _skipBlankAndComments(ctx);
  final meta = _parseMeta(ctx);
  _skipBlankAndComments(ctx);
  final tests = _parseTests(ctx);
  for (final tc in tests) {
    _checkMarks(tc, file.path);
  }
  if (meta.model == 'rdf') {
    for (final tc in tests) {
      if ((tc.language ?? meta.language) == 'graphql' || tc.variants.containsKey('graphql')) {
        throw FormatException("test '${tc.name}': $_graphqlOnRdf");
      }
    }
  }
  return _GtestFile(meta, tests);
}

/// Why a `graphql` case in a `model: rdf` file is refused: `graphql` reads the property graph.
/// Every runner says the same.
const _graphqlOnRdf =
    '`language: graphql` reads the property graph; on `model: rdf` write `language: graphql-rdf`';

/// The rules of the marks, as every runner checks them: an `xfail:` names its spec and its
/// issue, a case is never both `skip:` and `xfail:`, and `probe:` is for the runner probes
/// only, in a file under a `spec-probes` directory.
void _checkMarks(_TestCase tc, String path) {
  final xfail = tc.xfail;
  if (xfail != null) {
    if (xfail.spec.trim().isEmpty) {
      throw FormatException("test '${tc.name}': an xfail names its `spec:`");
    }
    if (xfail.issue.trim().isEmpty) {
      throw FormatException("test '${tc.name}': an xfail names its `issue:`");
    }
  }
  if (tc.skip != null && xfail != null) {
    throw FormatException(
        "test '${tc.name}': a case is either skipped or expected to fail, not both");
  }
  final probe = tc.probe;
  if (probe != null) {
    if (!path.split(RegExp(r'[\\/]')).contains('spec-probes')) {
      throw FormatException("test '${tc.name}': `probe:` is for the runner probes only, "
          'under a `spec-probes` directory, not in $path');
    }
    if (probe != 'runner_error') {
      throw FormatException("test '${tc.name}': unknown probe '$probe' (known: runner_error)");
    }
  }
}

/// The `spec:` and `issue:` under an `xfail:` at `ctx.lines[ctx.idx]`, checked by
/// [_checkMarks].
_Xfail _parseXfail(_ParseContext ctx) {
  int indent(String line) => line.length - line.trimLeft().length;
  final own = indent(ctx.lines[ctx.idx]);
  ctx.idx++;
  final xfail = _Xfail();
  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.isEmpty || trimmed.startsWith('#')) {
      ctx.idx++;
      continue;
    }
    if (indent(line) <= own) break;
    final kv = _parseKV(trimmed);
    switch (kv?.$1) {
      case 'spec':
        xfail.spec = _unquote(kv!.$2);
      case 'issue':
        xfail.issue = _unquote(kv!.$2);
      case 'passes_in':
        xfail.passesIn = _knownRunnersOf(_parseYamlList(kv!.$2));
      default:
        throw FormatException("unknown xfail key at line ${ctx.idx + 1}: '$trimmed'");
    }
    ctx.idx++;
  }
  return xfail;
}

// ---------------------------------------------------------------------------
// Meta block
// ---------------------------------------------------------------------------

_Meta _parseMeta(_ParseContext ctx) {
  final meta = _Meta();
  _expectLine(ctx, 'meta:');
  while (ctx.idx < ctx.lines.length) {
    _skipBlankAndComments(ctx);
    if (ctx.idx >= ctx.lines.length) break;
    final line = ctx.lines[ctx.idx];
    if (!line.startsWith(' ') && !line.startsWith('\t')) break;
    final kv = _parseKV(line.trim());
    if (kv == null) {
      ctx.idx++;
      continue;
    }
    final (key, value) = kv;
    switch (key) {
      case 'language':
        meta.language = value;
      case 'model':
        meta.model = value;
      case 'dataset':
        meta.dataset = value;
      case 'requires':
        meta.requires = _parseYamlList(value);
      case 'tags':
        meta.tags = _parseYamlList(value);
      case 'values_dialect':
        meta.valuesDialect = _unquote(value);
        if (meta.valuesDialect != 'strict' && meta.valuesDialect != 'tck') {
          throw FormatException("unknown values_dialect '${meta.valuesDialect}' (known: strict, tck)");
        }
    }
    ctx.idx++;
  }
  return meta;
}

// ---------------------------------------------------------------------------
// Tests list
// ---------------------------------------------------------------------------

List<_TestCase> _parseTests(_ParseContext ctx) {
  _skipBlankAndComments(ctx);
  _expectLine(ctx, 'tests:');
  final tests = <_TestCase>[];
  while (ctx.idx < ctx.lines.length) {
    _skipBlankAndComments(ctx);
    if (ctx.idx >= ctx.lines.length) break;
    final trimmed = ctx.lines[ctx.idx].trim();
    if (trimmed.startsWith('- name:')) {
      tests.add(_parseSingleTest(ctx));
    } else {
      break;
    }
  }
  return tests;
}

_TestCase _parseSingleTest(_ParseContext ctx) {
  final tc = _TestCase();

  // First line: "- name: xxx"
  final first = ctx.lines[ctx.idx].trim();
  final kv = _parseKV(first.substring(2)); // strip "- "
  if (kv != null) tc.name = _unquote(kv.$2);
  ctx.idx++;

  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.startsWith('#')) {
      ctx.idx++;
      continue;
    }
    if (trimmed.startsWith('- name:')) break;
    if (trimmed.isEmpty) {
      ctx.idx++;
      continue;
    }

    final kv2 = _parseKV(trimmed);
    if (kv2 == null) {
      ctx.idx++;
      continue;
    }
    final (key, value) = kv2;
    switch (key) {
      case 'query':
        if (value == '|') {
          tc.query = _parseBlockScalar(ctx);
        } else {
          tc.query = _unquote(value);
          ctx.idx++;
        }
      case 'skip':
        tc.skip = _unquote(value);
        ctx.idx++;
      case 'xfail':
        tc.xfail = _parseXfail(ctx);
      case 'probe':
        tc.probe = _unquote(value);
        ctx.idx++;
      case 'language':
        tc.language = _unquote(value);
        ctx.idx++;
      case 'dataset':
        tc.dataset = _unquote(value);
        ctx.idx++;
      case 'setup':
        ctx.idx++;
        tc.setup = _parseStringList(ctx);
      case 'setup_gql':
        ctx.idx++;
        tc.setupGql = _parseStringList(ctx);
      case 'runner_gap':
        tc.runnerGap = _parseRunnerGap(ctx);
      case 'config':
        tc.config = _parseConfig(value);
        ctx.idx++;
      case 'statements':
        ctx.idx++;
        tc.statements = _parseStringList(ctx);
      case 'tags':
        tc.tags = _parseYamlList(value);
        ctx.idx++;
      case 'requires':
        tc.requires = _parseYamlList(value);
        ctx.idx++;
      case 'params':
        ctx.idx++;
        tc.params = _parseParams(ctx);
      case 'expect':
        ctx.idx++;
        tc.expect = _parseExpectBlock(ctx);
      case 'variants':
        ctx.idx++;
        tc.variants = _parseMap(ctx, 6);
      default:
        ctx.idx++;
    }
  }
  return tc;
}

// ---------------------------------------------------------------------------
// Expect block
// ---------------------------------------------------------------------------

_Expect _parseExpectBlock(_ParseContext ctx) {
  final e = _Expect();
  // The indent of the expectation's own keys: a line indented less is the
  // test's next key (a skip: or note: after expect:).
  int? childIndent;
  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.startsWith('#')) {
      ctx.idx++;
      continue;
    }
    if (trimmed.startsWith('- name:')) break;
    if (!line.startsWith(' ') && !line.startsWith('\t') && trimmed.isNotEmpty) {
      break;
    }
    if (trimmed.isEmpty) {
      ctx.idx++;
      continue;
    }
    final indent = line.length - line.trimLeft().length;
    childIndent ??= indent;
    if (indent < childIndent) break;

    final kv = _parseKV(trimmed);
    if (kv == null) break;
    final (key, value) = kv;
    switch (key) {
      case 'ordered':
        e.ordered = value == 'true';
        ctx.idx++;
      case 'count':
        e.count = int.parse(value);
        ctx.idx++;
      case 'empty':
        e.empty = value == 'true';
        ctx.idx++;
      case 'error':
        e.error = _unquote(value);
        ctx.idx++;
      case 'gql_status':
        e.gqlStatus = _unquote(value);
        ctx.idx++;
      case 'hash':
        e.hash = _unquote(value);
        ctx.idx++;
      case 'precision':
        e.precision = int.parse(value);
        ctx.idx++;
      case 'columns':
        e.columns = _parseYamlList(value);
        ctx.idx++;
      case 'warnings':
        e.warnings = _parseYamlList(value);
        ctx.idx++;
      case 'rows':
        ctx.idx++;
        e.rows = _parseRows(ctx);
      case 'terms':
        ctx.idx++;
        e.terms = _parseRows(ctx);
      case 'values':
        if (value != '|') throw FormatException('`values:` is a block scalar (`|`)');
        e.values = _parseBlockScalar(ctx).trim();
      case 'unordered_lists':
        e.unorderedLists = value == 'true';
        ctx.idx++;
      case 'side_effects':
        e.sideEffects = _parseSideEffects(ctx, value);
      default:
        e.unknownKey ??= key;
        ctx.idx++;
    }
  }
  final others = e.rows.isNotEmpty || e.terms.isNotEmpty || e.count != null || e.empty;
  if (e.values != null && (others || e.error != null || e.gqlStatus != null)) {
    throw FormatException('`values:` excludes `rows`, `terms`, `count`, `empty`, `error` and `gql_status`');
  }
  return e;
}

List<List<String>> _parseRows(_ParseContext ctx) {
  final rows = <List<String>>[];
  while (ctx.idx < ctx.lines.length) {
    final trimmed = ctx.lines[ctx.idx].trim();
    if (trimmed.startsWith('#')) {
      ctx.idx++;
      continue;
    }
    if (trimmed.isEmpty) {
      ctx.idx++;
      continue;
    }
    if (trimmed.startsWith('- [')) {
      rows.add(_parseInlineList(trimmed.substring(2)));
      ctx.idx++;
    } else {
      break;
    }
  }
  return rows;
}

// ---------------------------------------------------------------------------
// Line-based primitives
// ---------------------------------------------------------------------------

/// Split a string on the first unquoted colon. Returns (key, value) or null.
(String, String)? _parseKV(String s) {
  var inSingle = false;
  var inDouble = false;
  for (var i = 0; i < s.length; i++) {
    final c = s[i];
    if (c == "'" && !inDouble) {
      inSingle = !inSingle;
    } else if (c == '"' && !inSingle) {
      inDouble = !inDouble;
    } else if (c == ':' && !inSingle && !inDouble) {
      final key = s.substring(0, i).trim();
      final value = s.substring(i + 1).trim();
      if (key.isNotEmpty) return (key, value);
    }
  }
  return null;
}

/// Whether [s] is written in single or double quotes.
bool _isQuoted(String s) {
  s = s.trim();
  return s.length >= 2 &&
      ((s.startsWith('"') && s.endsWith('"')) ||
          (s.startsWith("'") && s.endsWith("'")));
}

/// Strip surrounding quotes and unescape YAML-level escapes only.
/// Do NOT process `\n` or `\t`: those are GQL string escapes handled
/// by the engine's parser.
String _unquote(String s) {
  s = s.trim();
  if (_isQuoted(s)) {
    return s
        .substring(1, s.length - 1)
        .replaceAll(r'\\', '\x00')
        .replaceAll(r'\"', '"')
        .replaceAll(r"\'", "'")
        .replaceAll('\x00', r'\');
  }
  return s;
}

/// Parse a YAML-style inline list like `[a, b, c]` into strings.
List<String> _parseYamlList(String s) {
  s = s.trim();
  if (s == '[]' || s.isEmpty) return [];
  if (s.startsWith('[') && s.endsWith(']')) {
    return s
        .substring(1, s.length - 1)
        .split(',')
        .map((v) => _unquote(v.trim()))
        .where((v) => v.isNotEmpty)
        .toList();
  }
  return [_unquote(s)];
}

/// Parse an inline list with nested bracket awareness, e.g. `[val1, [a, b]]`.
List<String> _parseInlineList(String s) {
  s = s.trim();
  if (!s.startsWith('[') || !s.endsWith(']')) return [_unquote(s)];
  final inner = s.substring(1, s.length - 1);
  final items = <String>[];
  var current = StringBuffer();
  var depth = 0;
  var inSingle = false;
  var inDouble = false;
  for (final c in inner.split('')) {
    if (c == "'" && !inDouble && depth == 0) {
      inSingle = !inSingle;
      current.write(c);
    } else if (c == '"' && !inSingle && depth == 0) {
      inDouble = !inDouble;
      current.write(c);
    } else if ((c == '[' || c == '{') && !inSingle && !inDouble) {
      depth++;
      current.write(c);
    } else if ((c == ']' || c == '}') && !inSingle && !inDouble) {
      depth--;
      current.write(c);
    } else if (c == ',' && depth == 0 && !inSingle && !inDouble) {
      items.add(_unquote(current.toString().trim()));
      current = StringBuffer();
    } else {
      current.write(c);
    }
  }
  final last = current.toString().trim();
  if (last.isNotEmpty) items.add(_unquote(last));
  return items;
}

/// Parse a YAML-style dash list (lines starting with `- `).
List<String> _parseStringList(_ParseContext ctx) {
  final items = <String>[];
  while (ctx.idx < ctx.lines.length) {
    final trimmed = ctx.lines[ctx.idx].trim();
    if (trimmed.startsWith('#')) {
      ctx.idx++;
      continue;
    }
    if (trimmed.isEmpty) {
      ctx.idx++;
      continue;
    }
    if (trimmed.startsWith('- ')) {
      final value = trimmed.substring(2);
      if (value == '|') {
        items.add(_parseBlockScalar(ctx));
      } else {
        items.add(_unquote(value));
        ctx.idx++;
      }
    } else {
      break;
    }
  }
  return items;
}

/// Parse a key-value map at the given minimum indentation level.
Map<String, String> _parseMap(_ParseContext ctx, int minIndent) {
  final map = <String, String>{};
  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.startsWith('#') || trimmed.isEmpty) {
      ctx.idx++;
      continue;
    }
    if (trimmed.startsWith('- name:')) break;
    final indent = line.length - line.trimLeft().length;
    if (indent < minIndent) break;
    final kv = _parseKV(trimmed);
    if (kv != null) {
      if (kv.$2 == '|') {
        map[kv.$1] = _parseBlockScalar(ctx);
      } else {
        map[kv.$1] = _unquote(kv.$2);
        ctx.idx++;
      }
    } else {
      break;
    }
  }
  return map;
}

/// Parse the params entries (indent 6 or deeper). Each value keeps its quotes,
/// so [_paramValue] can tell a quoted string from a bare value.
Map<String, String> _parseParams(_ParseContext ctx) {
  final params = <String, String>{};
  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.startsWith('#') || trimmed.isEmpty) {
      ctx.idx++;
      continue;
    }
    final indent = line.length - line.trimLeft().length;
    if (indent < 6) break;
    final kv = _parseKV(trimmed);
    if (kv == null) break;
    params[kv.$1] = kv.$2;
    ctx.idx++;
  }
  return params;
}

/// Parse a YAML block scalar (lines after `|`).
String _parseBlockScalar(_ParseContext ctx) {
  ctx.idx++; // skip the "|" line
  if (ctx.idx >= ctx.lines.length) return '';
  final blockIndent =
      ctx.lines[ctx.idx].length - ctx.lines[ctx.idx].trimLeft().length;
  final parts = <String>[];
  while (ctx.idx < ctx.lines.length) {
    final line = ctx.lines[ctx.idx];
    final trimmed = line.trim();
    if (trimmed.isEmpty) {
      parts.add('');
      ctx.idx++;
      continue;
    }
    final indent = line.length - line.trimLeft().length;
    if (indent < blockIndent) break;
    parts.add(line.substring(blockIndent));
    ctx.idx++;
  }
  // Trim trailing empty lines, then join
  while (parts.isNotEmpty && parts.last.isEmpty) {
    parts.removeLast();
  }
  return parts.join('\n');
}

// ---------------------------------------------------------------------------
// Navigation helpers
// ---------------------------------------------------------------------------

/// Skip blank lines and comment lines (starting with #).
void _skipBlankAndComments(_ParseContext ctx) {
  while (ctx.idx < ctx.lines.length) {
    final trimmed = ctx.lines[ctx.idx].trim();
    if (trimmed.isEmpty || trimmed.startsWith('#')) {
      ctx.idx++;
    } else {
      break;
    }
  }
}

/// Assert the current line matches [expected], then advance.
void _expectLine(_ParseContext ctx, String expected) {
  _skipBlankAndComments(ctx);
  if (ctx.idx >= ctx.lines.length ||
      ctx.lines[ctx.idx].trim() != expected) {
    final got = ctx.idx < ctx.lines.length
        ? ctx.lines[ctx.idx].trim()
        : '<EOF>';
    throw FormatException(
      "Expected '$expected' at line ${ctx.idx + 1}, got '$got'",
    );
  }
  ctx.idx++;
}

// =============================================================================
// File discovery
// =============================================================================

/// Recursively find all .gtest files under [dir].
List<File> _findGtestFiles(Directory dir) {
  final results = <File>[];
  if (!dir.existsSync()) return results;
  for (final entity in dir.listSync(recursive: true, followLinks: false)) {
    if (entity is File && entity.path.endsWith('.gtest')) {
      // Skip anything inside the runners directory.
      final normalized = entity.path.replaceAll('\\', '/');
      if (normalized.contains('/runners/')) continue;
      results.add(entity);
    }
  }
  results.sort((a, b) => a.path.compareTo(b.path));
  return results;
}

// =============================================================================
// Test runner core
// =============================================================================

/// Run a single test case against [db].
/// The run's counts for the `gtest summary` line.
var _skipped = 0;
var _xfailed = 0;

/// Skips the running case for [reason], counting it in the summary: every skip counts,
/// whichever check skips the case (`skip:`, a runner gap, a language or feature the build
/// lacks), so a runner that skips a whole language shows it.
void _skipCase(String reason) {
  _skipped++;
  markTestSkipped(reason);
}

/// Whether [failure] is a spec case's failure, the only one an `xfail:` absorbs: a check that
/// does not hold, or an error the binding raises. Any other error, a fault of the runner, goes
/// on.
bool _isExpectedFailure(Object failure) => failure is TestFailure || failure is GrafeoException;

/// The runner could not run the case at all (its dataset is missing, it has no query): a fault
/// of the gtest or the runner, which fails the case even when it is marked `xfail:`.
class _RunnerFault implements Exception {
  _RunnerFault(this.message);

  final String message;

  @override
  String toString() => 'runner fault: $message';
}

/// Runs [run], the case [tc]: as it is without an `xfail:`; with one, a spec failure is the
/// expected failure, a pass an XPASS, and any other error goes on.
void _runMarked(_TestCase tc, void Function() run) {
  final xfail = tc.xfail;
  // An xfail that names this runner in `passes_in` does not hold here: the case runs
  if (xfail == null || xfail.passesIn.contains('dart')) {
    run();
    return;
  }
  try {
    run();
  } catch (failure) {
    if (!_isExpectedFailure(failure)) rethrow;
    _xfailed++;
    return;
  }
  fail('XPASS: the case passes, but it is marked xfail against ${xfail.spec} '
      '(${xfail.issue}); take the mark off');
}

void _runTestCase(GrafeoDB db, _TestCase tc, String language,
    [String? setupLanguage, String valuesDialect = 'strict']) {
  // A probe of the runner: it fails as the runner itself fails, which no `xfail:` may take
  // for the expected failure.
  if (tc.probe == 'runner_error') {
    throw StateError('runner error probe: the runner fails, not the case');
  }
  // GQL statements first (the TCK's test procedures), then the setup queries in the file's
  // declared language (not the variant language)
  for (final statement in tc.setupGql) {
    _executeQuery(db, 'gql', statement);
  }
  final setupLang = setupLanguage ?? language;
  for (final setupQ in tc.setup) {
    _executeQuery(db, setupLang, setupQ);
  }

  final exp = tc.expect;
  if (exp.unknownKey != null) {
    fail("unknown expect key '${exp.unknownKey}'");
  }

  // Determine queries
  final queries = tc.statements.isNotEmpty
      ? tc.statements
      : tc.query != null
          ? [tc.query!]
          : <String>[];
  if (queries.isEmpty) {
    throw _RunnerFault("No query or statements in test '${tc.name}'");
  }

  // The graph before the statements, when their side effects are checked
  final before = exp.sideEffects != null ? observeGraph(db) : null;

  // Error case
  if (exp.error != null || exp.gqlStatus != null) {
    _runErrorTest(db, language, queries, exp.error, exp.gqlStatus,
        params: tc.params.isNotEmpty ? tc.params : null);
    if (before != null) assertSideEffects(before, observeGraph(db), exp.sideEffects!);
    return;
  }

  // Execute all queries, capture last result
  late QueryResult result;
  for (final q in queries) {
    result = _executeQuery(db, language, q,
        params: tc.params.isNotEmpty ? tc.params : null);
  }

  if (before != null) assertSideEffects(before, observeGraph(db), exp.sideEffects!);

  // The warnings, also when none are expected
  expect([for (final w in result.warnings) w.code], equals(exp.warnings),
      reason: 'Warning mismatch: ${result.warnings}');

  // Typed rows in the TCK's value notation
  if (exp.values != null) {
    assertValues(db, result, exp.values!, exp.ordered, exp.unorderedLists, valuesDialect == 'tck');
    return;
  }

  // Column assertion (checked before value assertions)
  if (exp.columns.isNotEmpty) {
    _assertColumns(result, exp.columns);
  }

  // Empty check
  if (exp.empty) {
    expect(result.rows.length, equals(0),
        reason: 'Expected empty result, got ${result.rows.length} row(s)');
    return;
  }

  // Count check
  if (exp.count != null) {
    expect(result.rows.length, equals(exp.count),
        reason:
            'Row count mismatch: got ${result.rows.length}, '
            'expected ${exp.count}');
    return;
  }

  // Hash check
  if (exp.hash != null) {
    _assertHash(result, exp.hash!);
    return;
  }

  // Terms check
  if (exp.terms.isNotEmpty) {
    _assertTerms(result, exp.terms, exp.ordered);
    return;
  }

  // Rows check
  if (exp.rows.isNotEmpty) {
    if (exp.precision != null) {
      _assertRowsWithPrecision(result, exp.rows, exp.precision!);
    } else if (exp.ordered) {
      _assertRowsOrdered(result, exp.rows);
    } else {
      _assertRowsSorted(result, exp.rows);
    }
  }
}

/// Run the error test path: execute queries expecting the last to throw.
/// Runs [queries], expecting the last one to fail with an error whose message
/// contains [expectedSubstring] and whose GQLSTATUS is [expectedStatus], for
/// each that is given.
void _runErrorTest(
  GrafeoDB db,
  String language,
  List<String> queries,
  String? expectedSubstring,
  String? expectedStatus, {
  Map<String, String>? params,
}) {
  // Execute all-but-last normally
  for (var i = 0; i < queries.length - 1; i++) {
    _executeQuery(db, language, queries[i], params: params);
  }

  // Last query should fail
  final expected = [
    if (expectedSubstring != null) "containing '$expectedSubstring'",
    if (expectedStatus != null) 'with GQLSTATUS $expectedStatus',
  ].join(' ');
  try {
    _executeQuery(db, language, queries.last, params: params);
    fail('Expected error $expected but query succeeded');
  } on GrafeoException catch (e) {
    if (expectedSubstring != null) {
      expect(e.message, contains(expectedSubstring),
          reason:
              "Error '${e.message}' does not contain '$expectedSubstring'");
    }
    if (expectedStatus != null) {
      // An error without a status fails the case: a status the binding does
      // not expose is a gap, not a pass.
      expect(e.gqlStatus, isNotNull,
          reason: "Error '${e.message}' has no GQLSTATUS");
      // Two characters name a class (42), five a status (42001)
      expect(e.gqlStatus, expectedStatus.length == 2 ? startsWith(expectedStatus) : equals(expectedStatus),
          reason: "Error '${e.message}' has GQLSTATUS ${e.gqlStatus}, "
              'expected $expectedStatus');
    }
  }
}

// =============================================================================
// Main: discover files and register tests
// =============================================================================

void main() {
  _sharedValueCases();
  // A case's `config:`, by the rule every runner applies: an unknown or
  // repeated key is refused, never ignored.
  group('config:', () {
    test('names the settings the case opens with', () {
      expect(_parseConfig('{path_search_budget: 1048576}'),
          {'path_search_budget': 1048576});
    });
    for (final text in [
      '{path_budget: 1048576}',
      '{path_search_budget: 0}',
      '{path_search_budget: big}',
      '{path_search_budget: +1048576}',
      '{path_search_budget: 1048576, path_search_budget: 2}',
      'path_search_budget: 1048576',
      '{}',
    ]) {
      test('refuses $text', () {
        expect(() => _parseConfig(text), throwsFormatException);
      });
    }
  });
  // The typing of parameter values that no .gtest file can hold: a number
  // past the f64 range fails the Rust runner's build, so it is tested here.
  group('parameter values', () {
    test('a JSON integer that fits 64 bits is an int', () {
      expect(_paramValue('[3, -5000000000, 9223372036854775807]'),
          [3, -5000000000, 9223372036854775807]);
    });
    test('a JSON integer past 64 bits is a BigInt, which the binding types', () {
      expect(
          _paramValue(
              '[9223372036854775808, {"big": -9223372036854775809}, "1e999 99999999999999999999"]'),
          equals([
            BigInt.parse('9223372036854775808'),
            {'big': BigInt.parse('-9223372036854775809')},
            '1e999 99999999999999999999',
          ]));
      expect(_paramValue('1${'0' * 38}'), equals(BigInt.from(10).pow(38)));
    });
    test('a number past the f64 range is an error', () {
      for (final text in ['[1e400]', '{"tiny": [-1e400]}', '1e999']) {
        expect(
            () => _paramValue(text),
            throwsA(isA<FormatException>().having(
                (error) => error.message, 'message', contains('out of the f64 range'))),
            reason: text);
      }
    });
  });

  final gtestFiles = _findGtestFiles(_specDir);

  // One line with the run's skipped and expected-failure counts.
  tearDownAll(() => print('gtest summary: skipped=$_skipped xfailed=$_xfailed'));

  if (gtestFiles.isEmpty) {
    test('no .gtest files found', () {
      fail('No .gtest files found under ${_specDir.path}');
    });
    return;
  }

  for (final file in gtestFiles) {
    final relPath = file.path
        .replaceAll('\\', '/')
        .replaceFirst('${_specDir.path.replaceAll('\\', '/')}/', '');

    late _GtestFile parsed;
    try {
      parsed = _parseGtestFile(file);
    } catch (e) {
      group(relPath, () {
        test('should parse without errors', () {
          fail('Parse error: $e');
        });
      });
      continue;
    }

    final meta = parsed.meta;

    group(relPath, () {
      for (final tc in parsed.tests) {
        // Handle rosetta variants
        if (tc.variants.isNotEmpty) {
          for (final entry in tc.variants.entries) {
            final lang = entry.key;
            final variantQuery = entry.value;
            test('${tc.name}_$lang', () {
              if (tc.skip != null) {
                _skipCase('skipped in .gtest: ${tc.skip}');
                return;
              }
              final gap = tc.runnerGap;
              if (gap != null && gap.runners.contains('dart')) {
                _skipCase('runner gap: ${gap.reason} (${gap.issue})');
                return;
              }
              if (!_isAvailable(lang)) {
                _skipCase('Language "$lang" not available');
                return;
              }
              final db = _openCase(tc.config);
              try {
                final effectiveDataset = tc.dataset ?? meta.dataset;
                if (effectiveDataset.isNotEmpty && effectiveDataset != 'empty') {
                  _loadDataset(db, effectiveDataset);
                }
                // Create a copy of the test case with the variant query
                final variantTc = _TestCase(
                  name: '${tc.name}_$lang',
                  query: variantQuery,
                  setup: tc.setup,
                  expect: tc.expect,
                  tags: tc.tags,
                  params: tc.params,
                  probe: tc.probe,
                )..setupGql = tc.setupGql;
                _runMarked(tc, () => _runTestCase(db, variantTc, lang, meta.language, meta.valuesDialect));
              } finally {
                db.close();
              }
            });
          }
          continue;
        }

        test(tc.name, () {
          // Skip if test has a skip field
          if (tc.skip != null) {
            _skipCase('skipped in .gtest: ${tc.skip}');
            return;
          }
          // A gap of this binding (`runner_gap:`) skips the case here, as `skip:` does
          final gap = tc.runnerGap;
          if (gap != null && gap.runners.contains('dart')) {
            _skipCase('runner gap: ${gap.reason} (${gap.issue})');
            return;
          }

          // Check language availability (file-level and per-test)
          if (!_isAvailable(meta.language)) {
            _skipCase(
              'Language "${meta.language}" not available',
            );
            return;
          }
          if (tc.language != null && !_isAvailable(tc.language!)) {
            _skipCase(
              'Language "${tc.language}" not available',
            );
            return;
          }

          // Check requires
          for (final req in meta.requires) {
            if (!_isAvailable(req)) {
              _skipCase(
                'Required capability "$req" not available',
              );
              return;
            }
          }
          for (final req in tc.requires) {
            if (!_isAvailable(req)) {
              _skipCase(
                'Required capability "$req" not available',
              );
              return;
            }
          }

          final db = _openCase(tc.config);
          try {
            // Load dataset (per-test override takes priority)
            final effectiveDataset = tc.dataset ?? meta.dataset;
            if (effectiveDataset.isNotEmpty && effectiveDataset != 'empty') {
              _loadDataset(db, effectiveDataset);
            }

            _runMarked(
                tc,
                () => _runTestCase(
                    db, tc, tc.language ?? meta.language, meta.language, meta.valuesDialect));
          } finally {
            db.close();
          }
        });
      }
    });
  }
}

// ---------------------------------------------------------------------------
// The shared value cases (tests/spec/runners/values_cases.json): this runner's
// `values:` comparison, temporal round trips and parameter typing agree with
// every other runner's, a gap of this binding giving the opposite verdict.
// ---------------------------------------------------------------------------

/// A neutral value of the case file as the Dart binding returns it.
dynamic _nativeValue(GrafeoDB db, dynamic actual) {
  if (actual == null || actual is bool) return actual;
  if (actual is List) return [for (final a in actual) _nativeValue(db, a)];
  final entry = (actual as Map).entries.single;
  final inner = entry.value;
  Map<String, dynamic> props(Map p) => {for (final e in p.entries) e.key as String: _nativeValue(db, e.value)};
  switch (entry.key) {
    case 'int':
      return int.parse(inner as String);
    case 'float':
      return switch (inner as String) {
        'NaN' => double.nan,
        'Inf' => double.infinity,
        '-Inf' => double.negativeInfinity,
        final t => double.parse(t),
      };
    case 'string':
      return inner;
    case 'map':
      return props(inner as Map);
    case 'node':
      return {...props(inner['properties'] as Map), '_id': inner['id'], '_labels': inner['labels']};
    case 'relationship':
      return {
        ...props(inner['properties'] as Map),
        '_id': inner['id'],
        '_type': inner['type'],
        '_source': inner['source'],
        '_target': inner['target'],
      };
    case 'path':
      return {
        r'$path': {
          'nodes': [for (final n in inner['nodes'] as List) _nativeValue(db, {'node': n})],
          'edges': [for (final r in inner['relationships'] as List) _nativeValue(db, {'relationship': r})],
        },
      };
    case 'cypher':
      return db.executeLanguage('cypher', 'RETURN $inner AS v').rows.first['v'];
  }
  throw StateError('unknown neutral kind ${entry.key}');
}

void _sharedValueCases() {
  final file = jsonDecode(File('${_resolveRepoRoot().path}/tests/spec/runners/values_cases.json').readAsStringSync()) as Map;
  group('values_cases.json', () {
    for (final c in file['cases'] as List) {
      test('${c['cell']} vs ${jsonEncode(c['actual'])}', () {
        final db = GrafeoDB.memory();
        try {
          var value = _nativeValue(db, c['actual']);
          if (c['dialect'] == 'tck') value = temporalsAsText(db, value);
          final verdict = matchTck(parseTck(c['cell'] as String), value, c['unordered_lists'] == true);
          // A gap of this binding gives the opposite verdict until fixed
          final gap = (c['runner_gaps'] as Map?)?.containsKey('dart') ?? false;
          expect(verdict, equals(c['match'] != gap));
        } finally {
          db.close();
        }
      });
    }
    for (final trip in file['round_trips'] as List) {
      test('round trip ${trip['cypher']}', () {
        final db = GrafeoDB.memory();
        try {
          final text = temporalsAsText(db, _nativeValue(db, {'cypher': trip['cypher']}));
          expect(text == trip['text'], equals(!(trip['runner_gaps'] as Map).containsKey('dart')));
        } finally {
          db.close();
        }
      });
    }
    for (final p in file['params'] as List) {
      test('param ${p['param']}', () {
        final value = _paramValue(p['param'] as String);
        expect(value, equals(p['value'] == null ? null : (p['value'] as Map)['string']));
      });
    }
  });
}
