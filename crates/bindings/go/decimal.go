package grafeo

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"math"
	"math/big"
	"regexp"
)

// Decimal is an exact decimal from Grafeo: up to 38 digits, kept as its text
// with the scale it was written with ("1.50"). Compare decimals with Equal,
// which ignores the scale; == compares the text. As a query parameter it is
// passed exactly.
type Decimal struct {
	text string
}

var decimalPattern = regexp.MustCompile(`^[+-]?(\d+(\.\d*)?|\.\d+)$`)

// ParseDecimal reads [+-]digits[.digits].
func ParseDecimal(text string) (Decimal, error) {
	if !decimalPattern.MatchString(text) {
		return Decimal{}, errors.New("grafeo: not a decimal number: " + text)
	}
	return Decimal{text: text}, nil
}

// String returns the text with its scale, as Grafeo writes it.
func (d Decimal) String() string {
	if d.text == "" {
		return "0"
	}
	return d.text
}

// Rat returns the exact value as a rational number.
func (d Decimal) Rat() *big.Rat {
	r, ok := new(big.Rat).SetString(d.String())
	if !ok {
		return new(big.Rat)
	}
	return r
}

// Equal reports whether two decimals have the same value, whatever their scale.
func (d Decimal) Equal(other Decimal) bool {
	return d.Rat().Cmp(other.Rat()) == 0
}

// MarshalJSON writes the {"$decimal": "1.50"} tag the engine reads.
func (d Decimal) MarshalJSON() ([]byte, error) {
	return json.Marshal(map[string]string{"$decimal": d.String()})
}

// decodeFields decodes the tags in each value of fields, a map of named
// values (a row, a node's or an edge's properties), never the map itself: a
// one-column row named "$bytes" stays a row.
func decodeFields(fields map[string]any) map[string]any {
	for key, value := range fields {
		fields[key] = decodeTags(value)
	}
	return fields
}

// decodeTags turns every {"$decimal": "..."} map (the tag as its only key)
// inside value into a Decimal, every {"$bytes": "..."} map into its
// []byte, every {"$float": "NaN"} (or "Infinity",
// "-Infinity") map into that float64, every {"$term": {...}} map into an
// RdfTerm, every {"$point": {...}} map into a Point, and every temporal tag
// into its value (see temporalOf): a time.Time, Date, Time or Duration,
// through lists and maps.
func decodeTags(value any) any {
	switch v := value.(type) {
	case map[string]any:
		if text, ok := v["$decimal"].(string); ok && len(v) == 1 {
			if d, err := ParseDecimal(text); err == nil {
				return d
			}
		}
		if text, ok := v["$bytes"].(string); ok && len(v) == 1 {
			// Canonical standard base64 only, as the engine reads it: a text
			// it kept as a map (whitespace, unused bits set) stays a map
			if b, err := base64.StdEncoding.DecodeString(text); err == nil &&
				base64.StdEncoding.EncodeToString(b) == text {
				return b
			}
		}
		if text, ok := v["$float"].(string); ok && len(v) == 1 {
			switch text {
			case "NaN":
				return math.NaN()
			case "Infinity":
				return math.Inf(1)
			case "-Infinity":
				return math.Inf(-1)
			}
		}
		if term, ok := rdfTermOf(v); ok {
			return term
		}
		if point, ok := pointOf(v); ok {
			return point
		}
		if temporal, ok := temporalOf(v); ok {
			return temporal
		}
		for key, item := range v {
			v[key] = decodeTags(item)
		}
		return v
	case []any:
		for i, item := range v {
			v[i] = decodeTags(item)
		}
		return v
	default:
		return value
	}
}
