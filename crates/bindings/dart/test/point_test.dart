import 'package:grafeo/grafeo.dart';
import 'package:grafeo/src/value.dart';
import 'package:test/test.dart';

/// Points round-trip as [GrafeoPoint] (experimental, new in 0.6.4).
void main() {
  late GrafeoDB db;
  setUp(() => db = GrafeoDB.memory());
  tearDown(() => db.close());

  for (final (point, crs, text) in [
    (
      GrafeoPoint.wgs84(4.9041, 52.3676),
      'wgs-84',
      'point({srid: 4326, x: 4.9041, y: 52.3676})',
    ),
    (
      GrafeoPoint.wgs84(5, 52, -2),
      'wgs-84-3d',
      'point({srid: 4979, x: 5.0, y: 52.0, z: -2.0})',
    ),
    (
      GrafeoPoint.cartesian(1, -2.5),
      'cartesian',
      'point({srid: 7203, x: 1.0, y: -2.5})',
    ),
    (
      GrafeoPoint.cartesian(1e300, 0, 0),
      'cartesian-3d',
      'point({srid: 9157, x: 1e300, y: 0.0, z: 0.0})',
    ),
  ]) {
    test('a $crs point round-trips alone, in a list and in a map', () {
      expect(point.crs, equals(crs));
      final row = db
          .executeWithParams(
            r'INSERT (n:Place {at: $p}) '
            r'RETURN n.at AS at, toString($p) AS text, $l AS l, $m AS m',
            {
              'p': point,
              'l': [point],
              'm': {'at': point},
            },
          )
          .rows
          .single;
      expect(row['at'], isA<GrafeoPoint>());
      expect(
        row,
        equals({
          'at': point,
          'text': text,
          'l': [point],
          'm': {'at': point},
        }),
      );
      final stream = db.executeStream('MATCH (n:Place) RETURN n.at AS at');
      addTearDown(stream.close);
      expect(stream.toList().single['at'], equals(point));
    });
  }

  test('points are equal by system and coordinates', () {
    final zero = GrafeoPoint.cartesian(0.0, 1);
    final negative = GrafeoPoint.cartesian(-0.0, 1);
    expect(zero, equals(negative));
    expect(zero.hashCode, equals(negative.hashCode));
    expect(GrafeoPoint.cartesian(1, 2), isNot(equals(GrafeoPoint.wgs84(1, 2))));
    expect(
      GrafeoPoint.cartesian(1, 2),
      isNot(equals(GrafeoPoint.cartesian(1, 2, 0))),
    );
  });

  test('a coordinate out of range or not finite is refused', () {
    Matcher refuses(String name) => throwsA(
          isA<ArgumentError>().having((e) => e.name, 'name', equals(name)),
        );
    expect(() => GrafeoPoint.wgs84(180.5, 0), refuses('longitude'));
    expect(() => GrafeoPoint.wgs84(0, -90.5), refuses('latitude'));
    expect(() => GrafeoPoint.wgs84(0, 0, double.nan), refuses('height'));
    expect(() => GrafeoPoint.cartesian(double.infinity, 0), refuses('x'));
    expect(() => GrafeoPoint.cartesian(0, double.nan), refuses('y'));
    expect(
      () => GrafeoPoint.cartesian(0, 0, double.negativeInfinity),
      refuses('z'),
    );
    // The bounds themselves are points
    expect(GrafeoPoint.wgs84(-180, 90).y, equals(90));
  });

  // A map under `$point` that is no point as the engine writes one.
  for (final content in <Object?>[
    {'crs': 'wgs-84', 'longitude': 4.5, 'latitude': 90.5},
    {'crs': 'cartesian', 'x': 1.5},
    {'crs': 'cartesian', 'x': 1.5, 'y': 2.5, 'z': 3.5},
    {'crs': 'mercator', 'x': 1.5, 'y': 2.5},
    {'x': 1.5, 'y': 2.5},
    'cartesian',
    null,
  ]) {
    test('a map shaped like a point stays a map: $content', () {
      expect(decodeValue({r'$point': content}), equals({r'$point': content}));
    });
  }
}
