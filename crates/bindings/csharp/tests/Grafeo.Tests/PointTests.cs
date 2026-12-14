// Points round-trip as GrafeoPoint (experimental, new in 0.6.4).

using Xunit;

namespace Grafeo.Tests;

public sealed class PointTests : IDisposable
{
    private readonly GrafeoDB _db = GrafeoDB.Memory();

    public void Dispose() => _db.Dispose();

    public static TheoryData<GrafeoPoint, string, string> EachSystem() => new()
    {
        { GrafeoPoint.Wgs84(4.9041, 52.3676), "wgs-84", "point({srid: 4326, x: 4.9041, y: 52.3676})" },
        { GrafeoPoint.Wgs84(5, 52, -2), "wgs-84-3d", "point({srid: 4979, x: 5.0, y: 52.0, z: -2.0})" },
        { GrafeoPoint.Cartesian(1, -2.5), "cartesian", "point({srid: 7203, x: 1.0, y: -2.5})" },
        { GrafeoPoint.Cartesian(1e300, 0, 0), "cartesian-3d", "point({srid: 9157, x: 1e300, y: 0.0, z: 0.0})" },
    };

    /// <summary>A point parameter is the engine's point, and comes back alone, in a list and in a map.</summary>
    [Theory]
    [MemberData(nameof(EachSystem))]
    public void APointRoundTrips(GrafeoPoint point, string crs, string text)
    {
        Assert.Equal(crs, point.Crs);
        var row = _db.ExecuteWithParams(
            "INSERT (n:Place {at: $p}) RETURN n.at AS at, toString($p) AS text, $l AS l, $m AS m",
            new Dictionary<string, object?>
            {
                ["p"] = point,
                ["l"] = new List<object?> { point },
                ["m"] = new Dictionary<string, object?> { ["at"] = point },
            }).Rows[0];
        Assert.Equal(point, row["at"]);
        Assert.Equal(text, row["text"]);
        Assert.Equal(point, Assert.Single(Assert.IsAssignableFrom<IReadOnlyList<object?>>(row["l"])));
        Assert.Equal(point, Assert.IsAssignableFrom<IReadOnlyDictionary<string, object?>>(row["m"])["at"]);

        using var stream = _db.ExecuteStream("MATCH (n:Place) RETURN n.at AS at");
        Assert.Equal(point, Assert.Single(stream.ToList())["at"]);
    }

    [Fact]
    public void PointsAreEqualBySystemAndCoordinates()
    {
        Assert.Equal(GrafeoPoint.Cartesian(0.0, 1), GrafeoPoint.Cartesian(-0.0, 1));
        Assert.Equal(
            GrafeoPoint.Cartesian(0.0, 1).GetHashCode(),
            GrafeoPoint.Cartesian(-0.0, 1).GetHashCode());
        Assert.NotEqual(GrafeoPoint.Cartesian(1, 2), GrafeoPoint.Wgs84(1, 2));
        Assert.NotEqual(GrafeoPoint.Cartesian(1, 2), GrafeoPoint.Cartesian(1, 2, 0));
    }

    [Fact]
    public void ACoordinateOutOfRangeIsRefused()
    {
        void Refused(string name, Func<GrafeoPoint> make) =>
            Assert.Equal(name, Assert.Throws<ArgumentOutOfRangeException>(make).ParamName);

        Refused("longitude", () => GrafeoPoint.Wgs84(180.5, 0));
        Refused("latitude", () => GrafeoPoint.Wgs84(0, -90.5));
        Refused("height", () => GrafeoPoint.Wgs84(0, 0, double.NaN));
        Refused("x", () => GrafeoPoint.Cartesian(double.PositiveInfinity, 0));
        Refused("y", () => GrafeoPoint.Cartesian(0, double.NaN));
        Refused("z", () => GrafeoPoint.Cartesian(0, 0, double.NegativeInfinity));
        // The bounds themselves are points
        Assert.Equal(90, GrafeoPoint.Wgs84(-180, 90).Y);
    }

    public static TheoryData<string> LookalikeContents() => new()
    {
        "{crs: 'wgs-84', longitude: 4.5, latitude: 90.5}",
        "{crs: 'cartesian', x: 1.5}",
        "{crs: 'cartesian', x: 1.5, y: 2.5, z: 3.5}",
        "{crs: 'mercator', x: 1.5, y: 2.5}",
        "{x: 1.5, y: 2.5}",
        "'cartesian'",
    };

    /// <summary>A map under "$point" that is no point as the engine writes one stays a map.</summary>
    [Theory]
    [MemberData(nameof(LookalikeContents))]
    public void AMapShapedLikeAPointStaysAMap(string content)
    {
        var row = _db.Execute($"RETURN {{`$point`: {content}}} AS m").Rows[0];
        var back = Assert.IsAssignableFrom<IReadOnlyDictionary<string, object?>>(row["m"]);
        Assert.Equal("$point", Assert.Single(back).Key);
    }
}
