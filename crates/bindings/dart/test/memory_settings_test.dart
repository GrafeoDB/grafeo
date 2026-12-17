/// The memory settings through Dart (#751): `GrafeoOptions` with the memory limit, the query
/// memory limit and the spill limit (null is the default; a zero spill limit means nothing
/// spills) and `unlimitedSpill`, opened with `GrafeoDB.openWithOptions(path or null, options)`.
/// Default options are the defaults, a zero memory limit fails at the open, the settings read
/// back through `memoryUsage()`, and a file opened over its limit opens, reads and warns.
library;

import 'dart:io';

import 'package:grafeo/grafeo.dart';
import 'package:test/test.dart';

const mib = 1024 * 1024;

Map<String, dynamic> _spill(Map<String, dynamic> usage) =>
    usage['spill'] as Map<String, dynamic>;

bool _warns(GrafeoDB db, String code) =>
    db.openWarnings().any((warning) => warning['code'] == code);

void main() {
  group('memory settings (#751)', () {
    test('each setting reads back through the report', () {
      final db = GrafeoDB.openWithOptions(
        null,
        GrafeoOptions(
          memoryLimit: 64 * mib,
          queryMemoryLimit: 8 * mib,
          spillLimit: 0,
        ),
      );
      try {
        final usage = db.memoryUsage();
        expect(usage['limit_bytes'], equals(64 * mib));
        expect(usage['query_limit_bytes'], equals(8 * mib));
        expect(_spill(usage)['limit_bytes'], equals(0));
      } finally {
        db.close();
      }
    });

    test('unlimited spill reads back as no limit', () {
      // A database file has a spill directory.
      final dir = Directory.systemTemp.createTempSync('grafeo-dart-');
      final db = GrafeoDB.openWithOptions(
        '${dir.path}${Platform.pathSeparator}unlimited.grafeo',
        GrafeoOptions(spillLimit: 16 * mib, unlimitedSpill: true),
      );
      try {
        expect(_spill(db.memoryUsage())['limit_bytes'], isNull);
      } finally {
        db.close();
        dir.deleteSync(recursive: true);
      }
    });

    test('an in-memory open spills nothing whatever the settings', () {
      final db = GrafeoDB.openWithOptions(
        null,
        GrafeoOptions(unlimitedSpill: true),
      );
      try {
        expect(_spill(db.memoryUsage())['limit_bytes'], equals(0));
      } finally {
        db.close();
      }
    });

    test('default options are the defaults', () {
      final defaults = GrafeoDB.memory();
      final db = GrafeoDB.openWithOptions(null, GrafeoOptions());
      try {
        expect(
          db.memoryUsage()['limit_bytes'],
          equals(defaults.memoryUsage()['limit_bytes']),
        );
        expect(
          db.memoryUsage()['query_limit_bytes'],
          equals(defaults.memoryUsage()['query_limit_bytes']),
        );
      } finally {
        db.close();
        defaults.close();
      }
    });

    test('the CDC memory limit reads back, a sixteenth by default, capped (#679)', () {
      for (final (memory, limit, want) in [
        (64 * mib, 512 * 1024, 512 * 1024),
        (64 * mib, null, 4 * mib),
        (32 * mib, 1024 * mib, 32 * mib),
      ]) {
        final db = GrafeoDB.openWithOptions(
          null,
          GrafeoOptions(memoryLimit: memory, cdcMemoryLimit: limit),
        );
        try {
          final cdc = db.memoryUsage()['cdc'] as Map<String, dynamic>;
          expect(cdc['limit_bytes'], equals(want), reason: '$limit under $memory');
        } finally {
          db.close();
        }
      }
      expect(
        () => GrafeoDB.openWithOptions(null, GrafeoOptions(cdcMemoryLimit: 0)),
        throwsA(isA<GrafeoException>()),
      );
    });

    test('a zero memory limit fails at the open', () {
      expect(
        () => GrafeoDB.openWithOptions(null, GrafeoOptions(memoryLimit: 0)),
        throwsA(isA<GrafeoException>()),
      );
    });

    // The open leaves the data in the file, so it holds less than the limit
    // and lists no MEMORY_LIMIT_PASSED; every node reads.
    test('an open of a file past the limit leaves it on file and reads', () {
      final dir = Directory.systemTemp.createTempSync('grafeo-dart-');
      final path = '${dir.path}${Platform.pathSeparator}over.grafeo';
      try {
        final db = GrafeoDB.open(path);
        // Distinct 1 KiB strings: 20 MB of data, far past a 1 MiB limit once read.
        db.execute(
          "UNWIND range(1, 20000) AS i INSERT (:Fill {i: i, text: CAST(i AS STRING) || '${'x' * 1000}'})",
        );
        db.close();

        final tight = GrafeoDB.openWithOptions(
          path,
          GrafeoOptions(memoryLimit: mib),
        );
        try {
          expect(_warns(tight, 'MEMORY_LIMIT_PASSED'), isFalse);
          expect(tight.nodeCount, equals(20000));
        } finally {
          tight.close();
        }
      } finally {
        try {
          dir.deleteSync(recursive: true);
        } catch (_) {
          // Windows may hold file locks briefly after close.
        }
      }
    });

    // What an open keeps resident counts in grants of 4 KiB at least, so a
    // 1 KiB limit is passed at the open: it lists MEMORY_LIMIT_PASSED, and reads.
    test('an open that holds more than the limit warns and reads', () {
      final dir = Directory.systemTemp.createTempSync('grafeo-dart-');
      final path = '${dir.path}${Platform.pathSeparator}small.grafeo';
      try {
        final db = GrafeoDB.open(path);
        db.execute('UNWIND range(1, 100) AS i INSERT (:Fill {i: i})');
        db.close();

        final tiny = GrafeoDB.openWithOptions(
          path,
          GrafeoOptions(memoryLimit: 1024),
        );
        try {
          expect(_warns(tiny, 'MEMORY_LIMIT_PASSED'), isTrue);
          expect(tiny.nodeCount, equals(100));
        } finally {
          tiny.close();
        }
      } finally {
        try {
          dir.deleteSync(recursive: true);
        } catch (_) {
          // Windows may hold file locks briefly after close.
        }
      }
    });

    test(
      'the plan cache limit reads back, capped, 0 turning it off (#674)',
      () {
        for (final (memory, limit, want) in [
          (64 * mib, 8 * mib, 8 * mib),
          (32 * mib, 1024 * mib, 32 * mib),
          (64 * mib, 0, 0),
        ]) {
          final db = GrafeoDB.openWithOptions(
            null,
            GrafeoOptions(memoryLimit: memory, planCacheLimit: limit),
          );
          try {
            final caches = db.memoryUsage()['caches'] as Map<String, dynamic>;
            expect(
              caches['plan_cache_limit_bytes'],
              equals(want),
              reason: '$limit under $memory',
            );
          } finally {
            db.close();
          }
        }
      },
    );

    test('a negative plan cache limit is refused (#674)', () {
      expect(
        () => GrafeoDB.openWithOptions(
          null,
          const GrafeoOptions(planCacheLimit: -1),
        ),
        throwsArgumentError,
      );
    });
  });
}
