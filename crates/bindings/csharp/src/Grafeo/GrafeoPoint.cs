// A point as Grafeo stores it: a coordinate reference system and its coordinates.

using System.Text.Json;
using System.Text.Json.Nodes;

namespace Grafeo;

/// <summary>
/// A POINT from Grafeo: a coordinate reference system and two or three
/// coordinates. As a query parameter it is the same point again. Two points
/// are equal when their system and coordinates are.
/// </summary>
/// <remarks>Experimental, new in 0.6.4.</remarks>
public sealed record GrafeoPoint
{
    private GrafeoPoint(string crs, double x, double y, double? z) => (Crs, X, Y, Z) = (crs, x, y, z);

    /// <summary>
    /// The coordinate reference system: <c>wgs-84</c>, <c>wgs-84-3d</c>,
    /// <c>cartesian</c> or <c>cartesian-3d</c>.
    /// </summary>
    public string Crs { get; }

    /// <summary>The x coordinate: on WGS84 the longitude, in degrees.</summary>
    public double X { get; }

    /// <summary>The y coordinate: on WGS84 the latitude, in degrees.</summary>
    public double Y { get; }

    /// <summary>The z coordinate, null in two dimensions: on WGS84 the height, in metres.</summary>
    public double? Z { get; }

    /// <summary>A point on the globe (WGS84), in degrees, with an optional height in metres.</summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The longitude is outside -180 to 180, the latitude outside -90 to 90, or
    /// a coordinate is not finite.
    /// </exception>
    public static GrafeoPoint Wgs84(double longitude, double latitude, double? height = null) =>
        new(height is null ? "wgs-84" : "wgs-84-3d",
            Within(longitude, 180, nameof(longitude)),
            Within(latitude, 90, nameof(latitude)),
            height is { } h ? Within(h, double.MaxValue, nameof(height)) : null);

    /// <summary>A point on a plane, or in space with <paramref name="z"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A coordinate is not finite.</exception>
    public static GrafeoPoint Cartesian(double x, double y, double? z = null) =>
        new(z is null ? "cartesian" : "cartesian-3d",
            Within(x, double.MaxValue, nameof(x)),
            Within(y, double.MaxValue, nameof(y)),
            z is { } third ? Within(third, double.MaxValue, nameof(z)) : null);

    private static double Within(double value, double limit, string name) =>
        // False for NaN too
        Math.Abs(value) <= limit
            ? value
            : throw new ArgumentOutOfRangeException(name, value, $"a point's {name} is a finite number"
                + (limit < double.MaxValue ? $" from -{limit} to {limit}" : ""));

    /// <summary>The names of the x, y and z coordinates in the tag.</summary>
    private static (string X, string Y, string Z) Keys(string crs) =>
        crs.StartsWith("wgs", StringComparison.Ordinal) ? ("longitude", "latitude", "height") : ("x", "y", "z");

    /// <summary>The {"$point": {"crs": "wgs-84", ...}} tag the engine reads.</summary>
    internal JsonObject ToJson()
    {
        var keys = Keys(Crs);
        var content = new JsonObject
        {
            ["crs"] = Crs,
            [keys.X] = ValueConverter.FloatNode(X),
            [keys.Y] = ValueConverter.FloatNode(Y),
        };
        if (Z is { } z)
            content[keys.Z] = ValueConverter.FloatNode(z);
        return new JsonObject { ["$point"] = content };
    }

    /// <summary>
    /// The point of a tag as the engine writes it, with "$point" as the
    /// object's only key; null for any other object, which stays a map.
    /// </summary>
    internal static GrafeoPoint? FromJson(JsonElement element)
    {
        if (!element.TryGetProperty("$point", out var content)
            || element.EnumerateObject().Count() != 1
            || content.ValueKind != JsonValueKind.Object
            || !content.TryGetProperty("crs", out var name)
            || name.ValueKind != JsonValueKind.String)
            return null;
        var crs = name.GetString()!;
        var keys = Keys(crs);
        var z = Coordinate(content, keys.Z);
        if (Coordinate(content, keys.X) is not { } x
            || Coordinate(content, keys.Y) is not { } y
            || content.EnumerateObject().Count() != (z is null ? 3 : 4))
            return null;
        try
        {
            var point = keys.X == "longitude" ? Wgs84(x, y, z) : Cartesian(x, y, z);
            return point.Crs == crs ? point : null;
        }
        catch (ArgumentOutOfRangeException)
        {
            return null;
        }
    }

    private static double? Coordinate(JsonElement content, string key) =>
        content.TryGetProperty(key, out var number)
        && number.ValueKind == JsonValueKind.Number
        && number.TryGetDouble(out var value)
            ? value
            : null;
}
