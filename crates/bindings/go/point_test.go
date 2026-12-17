package grafeo

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

var eachSystem = []struct {
	point Point
	text  string
}{
	{Point{CRS: WGS84, X: 4.9041, Y: 52.3676}, "point({srid: 4326, x: 4.9041, y: 52.3676})"},
	{Point{CRS: WGS843D, X: 5, Y: 52, Z: -2}, "point({srid: 4979, x: 5.0, y: 52.0, z: -2.0})"},
	{Point{CRS: Cartesian, X: 1, Y: -2.5}, "point({srid: 7203, x: 1.0, y: -2.5})"},
	{Point{CRS: Cartesian3D, X: 1e300, Y: 0}, "point({srid: 9157, x: 1e300, y: 0.0, z: 0.0})"},
}

// A Point parameter is a point of the engine, and comes back as the same
// Point: alone, by pointer, in lists and maps, stored, and from a stream.
func TestPointsRoundTrip(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, c := range eachSystem {
		point := c.point
		result, err := db.ExecuteParams(
			"INSERT (n:Place {at: $p}) "+
				"RETURN n.at AS stored, toString($p) AS text, $ptr AS ptr, $list AS list, $map AS map, id(n) AS id",
			map[string]any{
				"p":    point,
				"ptr":  &point,
				"list": []Point{point},
				"map":  map[string]any{"at": point},
			},
		)
		if err != nil {
			t.Fatalf("%v: %v", point, err)
		}
		row := result.Rows[0]
		if row["text"] != c.text {
			t.Errorf("%v: the engine has %v", point, row["text"])
		}
		for column, want := range map[string]any{
			"stored": point,
			"ptr":    point,
			"list":   []any{point},
			"map":    map[string]any{"at": point},
		} {
			if !reflect.DeepEqual(row[column], want) {
				t.Errorf("%s: %v came back as %#v", column, point, row[column])
			}
		}
		node, err := db.GetNode(idOf(t, row["id"]))
		if err != nil {
			t.Fatal(err)
		}
		if node.Properties["at"] != point {
			t.Errorf("GetNode: %v came back as %#v", point, node.Properties["at"])
		}
	}

	// A stream has no order, so its points are looked up.
	stream, err := db.ExecuteStream("MATCH (n:Place) RETURN n.at AS at")
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	streamed := map[any]bool{}
	for {
		row, err := stream.Next()
		if err != nil {
			t.Fatal(err)
		}
		if row == nil {
			break
		}
		streamed[row["at"]] = true
	}
	for _, c := range eachSystem {
		if !streamed[c.point] {
			t.Errorf("stream: %v is not in %v", c.point, streamed)
		}
	}
}

// A nil *Point is null, as any nil pointer is.
func TestANilPointPointerIsNull(t *testing.T) {
	data, err := marshalJSON(map[string]any{"p": (*Point)(nil)})
	if err != nil || string(data) != `{"p":null}` {
		t.Errorf("%s (%v)", data, err)
	}
}

// A Point Grafeo does not have fails the statement: the engine would keep its
// tag as a map and store that.
func TestABadPointIsRefused(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, c := range []struct {
		point Point
		named string
	}{
		{Point{}, "coordinate reference system"},
		{Point{CRS: "mercator"}, "mercator"},
		{Point{CRS: Cartesian, X: 1, Y: 2, Z: 3}, "third coordinate"},
		{Point{CRS: WGS84, Y: 90.5}, "latitude 90.5"},
		{Point{CRS: WGS84, X: -180.5}, "longitude -180.5"},
		{Point{CRS: Cartesian, X: math.NaN()}, "x is NaN"},
		{Point{CRS: Cartesian3D, Z: math.Inf(1)}, "z is +Inf"},
	} {
		_, err := db.ExecuteParams("RETURN $p AS p", map[string]any{"p": c.point})
		if err == nil || !strings.Contains(err.Error(), c.named) {
			t.Errorf("%#v: %v", c.point, err)
		}
	}
}

// A map that only looks like a point's tag stays a map.
func TestMapsShapedLikePointsStayMaps(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, given := range []map[string]any{
		{"crs": "cartesian", "x": 1.5, "y": 2.5},
		{"$point": "cartesian"},
		{"$point": map[string]any{"crs": "wgs-84", "longitude": 4.5, "latitude": 90.5}},
		{"$point": map[string]any{"crs": "cartesian", "x": 1.5, "y": 2.5}, "name": "Mia"},
	} {
		result, err := db.ExecuteParams("RETURN $m AS m", map[string]any{"m": given})
		if err != nil {
			t.Fatalf("%#v: %v", given, err)
		}
		back, ok := result.Rows[0]["m"].(map[string]any)
		if !ok || len(back) != len(given) {
			t.Errorf("%#v came back as %#v", given, result.Rows[0]["m"])
		}
	}
}
