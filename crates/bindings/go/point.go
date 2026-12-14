package grafeo

import (
	"encoding/json"
	"fmt"
	"math"
)

// The coordinate reference systems of a Point.
const (
	WGS84       = "wgs-84"       // longitude and latitude in degrees
	WGS843D     = "wgs-84-3d"    // and a height in metres
	Cartesian   = "cartesian"    // x and y
	Cartesian3D = "cartesian-3d" // x, y and z
)

// Point is a POINT from Grafeo: a coordinate reference system and its
// coordinates. X is the longitude, Y the latitude and Z the height in the two
// WGS84 systems; Z is 0 in a system of two dimensions. As a query parameter
// it is the same point again:
//
//	grafeo.Point{CRS: grafeo.WGS84, X: 4.9041, Y: 52.3676}
//
// Experimental, new in 0.6.4.
type Point struct {
	CRS     string
	X, Y, Z float64
}

// pointKeys is the names of the coordinates in the system crs, nil when no
// system has that name.
func pointKeys(crs string) []string {
	switch crs {
	case WGS84:
		return []string{"longitude", "latitude"}
	case WGS843D:
		return []string{"longitude", "latitude", "height"}
	case Cartesian:
		return []string{"x", "y"}
	case Cartesian3D:
		return []string{"x", "y", "z"}
	}
	return nil
}

// check is the reason Grafeo has no such point, nil when it has.
func (p Point) check() error {
	keys := pointKeys(p.CRS)
	if keys == nil {
		return fmt.Errorf("grafeo: a point has no coordinate reference system %q", p.CRS)
	}
	if len(keys) == 2 && p.Z != 0 {
		return fmt.Errorf("grafeo: a %s point has no third coordinate", p.CRS)
	}
	for i, value := range []float64{p.X, p.Y, p.Z}[:len(keys)] {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("grafeo: a point's %s is %v, not a finite number", keys[i], value)
		}
		limit := math.Inf(1)
		switch keys[i] {
		case "longitude":
			limit = 180
		case "latitude":
			limit = 90
		}
		if math.Abs(value) > limit {
			return fmt.Errorf("grafeo: a point's %s %v is outside -%v to %v", keys[i], value, limit, limit)
		}
	}
	return nil
}

// MarshalJSON writes the {"$point": {"crs": "wgs-84", ...}} tag the engine
// reads. It fails on a point Grafeo does not have (an unknown CRS, a
// coordinate that is not finite, degrees out of range), which the engine
// would keep as a map.
func (p Point) MarshalJSON() ([]byte, error) {
	if err := p.check(); err != nil {
		return nil, err
	}
	content := map[string]any{"crs": p.CRS}
	values := []float64{p.X, p.Y, p.Z}
	for i, key := range pointKeys(p.CRS) {
		content[key] = floatNumber(values[i])
	}
	return json.Marshal(map[string]any{"$point": content})
}

// pointOf is the Point of a {"$point": {...}} map, when v is one as the engine
// writes it: the tag as its only key, the CRS and that system's coordinates.
func pointOf(v map[string]any) (Point, bool) {
	content, ok := v["$point"].(map[string]any)
	if !ok || len(v) != 1 {
		return Point{}, false
	}
	crs, _ := content["crs"].(string)
	keys := pointKeys(crs)
	if keys == nil || len(content) != len(keys)+1 {
		return Point{}, false
	}
	p := Point{CRS: crs}
	for i, slot := range []*float64{&p.X, &p.Y, &p.Z}[:len(keys)] {
		switch number := content[keys[i]].(type) {
		case json.Number:
			value, err := number.Float64()
			if err != nil {
				return Point{}, false
			}
			*slot = value
		case float64:
			*slot = number
		default:
			return Point{}, false
		}
	}
	return p, p.check() == nil
}
