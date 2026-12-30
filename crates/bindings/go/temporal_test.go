package grafeo

import (
	"encoding/json"
	"errors"
	"testing"
	"time"
	_ "time/tzdata" // Europe/Amsterdam on every machine
)

// typedBack runs RETURN $v IS TYPED <gqlType>, $v and returns whether the
// parameter arrived as that type and the value it came back as.
func typedBack(t *testing.T, db *Database, gqlType string, value any) (bool, any) {
	t.Helper()
	result, err := db.ExecuteParams(
		"RETURN $v IS TYPED "+gqlType+" AS typed, $v AS back", map[string]any{"v": value})
	if err != nil {
		t.Fatalf("%s %#v: %v", gqlType, value, err)
	}
	typed, _ := result.Rows[0]["typed"].(bool)
	return typed, result.Rows[0]["back"]
}

// must is value, for a call that cannot fail here.
func must[T any](value T, err error) T {
	if err != nil {
		panic(err)
	}
	return value
}

// Each temporal value goes in as its GQL type and comes back as the Go value
// it went in as, and that value goes in again as the same type.
func TestTemporalValuesRoundTripAsTheirTypes(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	cet := time.FixedZone("CET", 3600)
	cases := []struct {
		gqlType string
		value   any
		same    func(back any) bool
	}{
		{"LOCAL DATETIME", time.Date(2024, 3, 5, 10, 30, 0, 123456000, time.UTC), nil},
		{"TIMESTAMP", time.Date(1969, 7, 20, 20, 17, 40, 654321000, time.UTC), nil},
		{"ZONED DATETIME", time.Date(2024, 3, 5, 10, 30, 0, 250000000, cet), nil},
		{"ZONED DATETIME", time.Date(2024, 3, 5, 10, 30, 0, 0, time.FixedZone("", 0)), nil},
		{"ZONED DATETIME", time.Date(2024, 3, 5, 10, 30, 0, 0, time.FixedZone("", -(5*3600+1800))), nil},
		{"DATE", Date{Year: 2024, Month: time.February, Day: 29}, nil},
		{"DATE", Date{Year: -44, Month: time.March, Day: 15}, nil},
		{"TIME", must(NewLocalTime(14, 30, 15, 500000000)), nil},
		{"TIME", must(NewZonedTime(12, 30, 0, 0, 7200)), nil},
		{"TIME", must(NewZonedTime(23, 59, 59, 999999999, 0)), nil},
		{"DURATION", Duration{Months: 14, Days: 3, Nanos: 4*nanosPerHour + 5*nanosPerMinute + 6*nanosPerSecond + 5e8}, nil},
		{"DURATION", Duration{Months: -1, Days: -2, Nanos: -3}, nil},
		{"DURATION", Duration{Days: 1}, nil},
		{"DURATION", Duration{}, nil},
	}
	for _, c := range cases {
		typed, back := typedBack(t, db, c.gqlType, c.value)
		if !typed {
			t.Errorf("%#v did not arrive as %s", c.value, c.gqlType)
		}
		if !sameTemporal(c.value, back) {
			t.Errorf("%s %#v came back as %#v", c.gqlType, c.value, back)
			continue
		}
		again, _ := typedBack(t, db, c.gqlType, back)
		if !again {
			t.Errorf("%#v, read back, did not arrive as %s again", back, c.gqlType)
		}
	}
}

// sameTemporal reports whether back is want: a time.Time at the same instant
// with the same offset (a UTC one for UTC), or the same Date, Time or Duration.
func sameTemporal(want, back any) bool {
	wantTime, ok := want.(time.Time)
	if !ok {
		return want == back
	}
	backTime, ok := back.(time.Time)
	if !ok || !backTime.Equal(wantTime) {
		return false
	}
	_, wantOffset := wantTime.Zone()
	_, backOffset := backTime.Zone()
	return wantOffset == backOffset && (wantTime.Location() == time.UTC) == (backTime.Location() == time.UTC)
}

// A time in the local zone, as time.Now gives it, is a TIMESTAMP, and comes
// back in UTC; a time.Duration is a DURATION of its nanoseconds.
func TestLocalTimesAndTimeDurations(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	local := time.Date(2024, 3, 5, 10, 30, 0, 123456789, time.Local)
	typed, back := typedBack(t, db, "TIMESTAMP", local)
	if !typed {
		t.Errorf("a local time.Time did not arrive as a TIMESTAMP")
	}
	backTime, ok := back.(time.Time)
	if !ok || !backTime.Equal(local.Truncate(time.Microsecond)) || backTime.Location() != time.UTC {
		t.Errorf("a local time.Time came back as %#v", back)
	}
	typed, back = typedBack(t, db, "DURATION", 90*time.Minute+500*time.Microsecond)
	if !typed || back != (Duration{Nanos: int64(90*time.Minute + 500*time.Microsecond)}) {
		t.Errorf("a time.Duration arrived typed %v, came back as %#v", typed, back)
	}
	if d, ok := back.(Duration).TimeDuration(); !ok || d != 90*time.Minute+500*time.Microsecond {
		t.Errorf("TimeDuration gave %v, %v", d, ok)
	}
	if _, ok := (Duration{Days: 1}).TimeDuration(); ok {
		t.Errorf("P1D has no fixed length, but TimeDuration gave ok")
	}
}

// Temporal values a query makes come back typed, and go in again as their
// type, alone and inside lists and maps.
func TestTemporalResultsDecodeInListsAndMaps(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	result, err := db.Execute("RETURN DATE '2024-03-05' AS d, TIME '12:30:00+02:00' AS zt, " +
		"TIME '08:15:30.25' AS lt, DURATION 'P1Y2M3DT4H5M6.5S' AS dur, " +
		"ZONED DATETIME '2024-03-05T10:30:00.5+05:30' AS zdt, " +
		"local_datetime('2024-03-05T10:30:00.000001') AS ldt, " +
		"[DATE '2024-03-05', DATE '2024-03-06'] AS dates, " +
		"{at: TIME '12:30:00Z', took: DURATION 'PT1M'} AS m")
	if err != nil {
		t.Fatal(err)
	}
	row := result.Rows[0]
	if row["d"] != (Date{Year: 2024, Month: time.March, Day: 5}) {
		t.Errorf("DATE came back as %#v", row["d"])
	}
	zt, ok := row["zt"].(Time)
	if offset, zoned := zt.Offset(); !ok || zt.Hour() != 12 || zt.Minute() != 30 || !zoned || offset != 7200 {
		t.Errorf("TIME with an offset came back as %#v", row["zt"])
	}
	lt, ok := row["lt"].(Time)
	if _, zoned := lt.Offset(); !ok || zoned || lt.String() != "08:15:30.25" || lt.Nanosecond() != 250000000 {
		t.Errorf("TIME without an offset came back as %#v", row["lt"])
	}
	wantDuration := Duration{Months: 14, Days: 3, Nanos: 4*nanosPerHour + 5*nanosPerMinute + 6*nanosPerSecond + 5e8}
	if row["dur"] != wantDuration {
		t.Errorf("DURATION came back as %#v", row["dur"])
	}
	zdt, ok := row["zdt"].(time.Time)
	if _, offset := zdt.Zone(); !ok || offset != 5*3600+1800 ||
		!zdt.Equal(time.Date(2024, 3, 5, 5, 0, 0, 500000000, time.UTC)) {
		t.Errorf("ZONED DATETIME came back as %#v", row["zdt"])
	}
	ldt, ok := row["ldt"].(time.Time)
	if !ok || ldt.Location() != time.UTC || !ldt.Equal(time.Date(2024, 3, 5, 10, 30, 0, 1000, time.UTC)) {
		t.Errorf("LOCAL DATETIME came back as %#v", row["ldt"])
	}
	dates, ok := row["dates"].([]any)
	if !ok || len(dates) != 2 || dates[1] != (Date{Year: 2024, Month: time.March, Day: 6}) {
		t.Errorf("a list of dates came back as %#v", row["dates"])
	}
	m, ok := row["m"].(map[string]any)
	if !ok || m["took"] != (Duration{Nanos: nanosPerMinute}) {
		t.Errorf("a map came back as %#v", row["m"])
	}
	if at, ok := m["at"].(Time); !ok || at.String() != "12:30:00Z" {
		t.Errorf("a time in a map came back as %#v", m["at"])
	}

	// The values read go back in as their types.
	again, err := db.ExecuteParams("RETURN $d IS TYPED DATE AND $zt IS TYPED TIME AND "+
		"$lt IS TYPED TIME AND $dur IS TYPED DURATION AND $zdt IS TYPED ZONED DATETIME AND "+
		"$ldt IS TYPED LOCAL DATETIME AND $dates IS TYPED LIST<DATE> AND "+
		"$m.at IS TYPED TIME AND $m.took IS TYPED DURATION AS typed, "+
		"$zt = TIME '12:30:00+02:00' AND $lt = TIME '08:15:30.25' AND "+
		"$zdt = ZONED DATETIME '2024-03-05T10:30:00.5+05:30' AS equal",
		map[string]any(row))
	if err != nil {
		t.Fatal(err)
	}
	if again.Rows[0]["typed"] != true || again.Rows[0]["equal"] != true {
		t.Errorf("read values went back as %#v", again.Rows[0])
	}
}

// Stored temporal properties come back typed from GetNode, a stream and an
// AsOf read.
func TestStoredTemporalPropertiesDecodeEverywhere(t *testing.T) {
	db, err := OpenInMemoryWithHistory(HistoryForever)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	born := Date{Year: 1994, Month: time.May, Day: 12}
	wakes := must(NewZonedTime(7, 30, 0, 0, 3600))
	result, err := db.ExecuteParams(
		"INSERT (p:Person {name: 'Shosanna', born: $born, wakes: $wakes, seen: $seen}) RETURN id(p) AS id",
		map[string]any{"born": born, "wakes": wakes, "seen": []any{time.Date(2024, 3, 5, 10, 30, 0, 1000, time.UTC)}})
	if err != nil {
		t.Fatal(err)
	}
	id := idOf(t, result.Rows[0]["id"])
	check := func(where string, props map[string]any) {
		t.Helper()
		if props["born"] != born || props["wakes"] != wakes {
			t.Errorf("%s: born %#v, wakes %#v", where, props["born"], props["wakes"])
		}
		seen, ok := props["seen"].([]any)
		if !ok || len(seen) != 1 {
			t.Errorf("%s: seen %#v", where, props["seen"])
			return
		}
		if at, ok := seen[0].(time.Time); !ok || !at.Equal(time.Date(2024, 3, 5, 10, 30, 0, 1000, time.UTC)) {
			t.Errorf("%s: seen %#v", where, seen[0])
		}
	}
	node, err := db.GetNode(id)
	if err != nil {
		t.Fatal(err)
	}
	check("GetNode", node.Properties)

	stream, err := db.ExecuteStream("MATCH (p:Person) RETURN p.born AS born, p.wakes AS wakes, p.seen AS seen")
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	rows, err := stream.Collect()
	if err != nil {
		t.Fatal(err)
	}
	check("stream", rows[0])

	view, err := db.AsOf(AtEpoch(db.CurrentEpoch()))
	if err != nil {
		t.Fatal(err)
	}
	defer view.Close()
	props := map[string]any{}
	for _, key := range []string{"born", "wakes", "seen"} {
		if props[key], err = view.GetNodeProperty(id, key); err != nil {
			t.Fatal(err)
		}
	}
	check("AsOf", props)
}

// The texts read and written agree with the engine's: each parses to its
// value and writes back as the same text.
func TestTemporalTexts(t *testing.T) {
	for _, text := range []string{"2024-01-15", "-0044-03-15", "0001-01-01"} {
		d, err := ParseDate(text)
		if err != nil || d.String() != text {
			t.Errorf("date %q: %v %v", text, d, err)
		}
	}
	for _, text := range []string{"2024-02-30", "2024-13-01", "2024-1-1x", "", "+2024-01-01"} {
		if _, err := ParseDate(text); err == nil {
			t.Errorf("date %q was read", text)
		}
	}
	for _, text := range []string{"14:30:00", "14:30:00.5", "00:00:00.000000001", "12:30:00Z", "12:30:00+02:00", "12:30:00-05:30"} {
		v, err := ParseTime(text)
		if err != nil || v.String() != text {
			t.Errorf("time %q: %v %v", text, v, err)
		}
	}
	if v, err := ParseTime("14:30"); err != nil || v.String() != "14:30:00" {
		t.Errorf("time 14:30: %v %v", v, err)
	}
	for _, text := range []string{"24:00:00", "12:60:00", "12:30:00.", "12", "12:30:00+02:60", "noon"} {
		if _, err := ParseTime(text); err == nil {
			t.Errorf("time %q was read", text)
		}
	}
	for _, text := range []string{
		"P1Y2M3DT4H5M6.5S", "PT0S", "-P1M2DT0.000000003S", "P1D", "PT24H", "P1M-2D",
		"P1MT-1.5S", "P1MT-0.5S", "P1MT-1S", "P2DT-0.005S", "P1MT-1H-30M-1.25S", "-P1DT0.5S", "P-1MT1.5S",
	} {
		v, err := ParseDuration(text)
		if err != nil || v.String() != text {
			t.Errorf("duration %q: %#v %v", text, v, err)
		}
	}
	if v, err := ParseDuration("P2W"); err != nil || v != (Duration{Days: 14}) {
		t.Errorf("duration P2W: %#v %v", v, err)
	}
	for _, text := range []string{"P", "1D", "P1X", "PT1D", "P+1D"} {
		if _, err := ParseDuration(text); err == nil {
			t.Errorf("duration %q was read", text)
		}
	}
	// A fraction of a second takes the sign of its seconds, and the text
	// 0.6.0 wrote for a negative fraction in a duration of mixed signs reads
	// as the duration it was written for
	for text, want := range map[string]Duration{
		"PT-1.5S":           {Nanos: -1_500_000_000},
		"PT-0.5S":           {Nanos: -500_000_000},
		"-PT-1.5S":          {Nanos: 1_500_000_000},
		"P1MT-1.5S":         {Months: 1, Nanos: -1_500_000_000},
		"P1MT-1.-5S":        {Months: 1, Nanos: -1_500_000_000},
		"P1MT0.-5S":         {Months: 1, Nanos: -500_000_000},
		"P1MT0.-05S":        {Months: 1, Nanos: -5_000_000},
		"P1MT0.-0000001S":   {Months: 1, Nanos: -10},
		"P1MT0.-123456789S": {Months: 1, Nanos: -123_456_789},
	} {
		if v, err := ParseDuration(text); err != nil || v != want {
			t.Errorf("duration %q: %#v %v", text, v, err)
		}
	}
	for d, want := range map[Duration]string{
		{Months: 1, Nanos: -1_500_000_000}: "P1MT-1.5S",
		{Months: 1, Nanos: -500_000_000}:   "P1MT-0.5S",
		{Days: 2, Nanos: -1}:               "P2DT-0.000000001S",
	} {
		if got := d.String(); got != want {
			t.Errorf("duration %#v: %q, want %q", d, got, want)
		}
	}
	// 0.6.0 never wrote a negative fraction after positive seconds
	if v, err := ParseDuration("P1MT1.-5S"); err == nil {
		t.Errorf("duration P1MT1.-5S was read as %#v", v)
	}
	if _, err := NewZonedTime(12, 0, 0, 0, 90); err == nil {
		t.Errorf("an offset of 90 seconds was taken")
	}
	if _, err := json.Marshal(Date{}); err == nil {
		t.Errorf("the zero Date marshaled")
	}
}

// A pointer parameter arrives as the type of the value it points to, and a
// nil pointer as null: *time.Time is a TIMESTAMP or ZONED DATETIME, not the
// STRING encoding/json writes, and *time.Duration a DURATION, not an INT64.
func TestPointerParametersArriveAsTheirValues(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	at := time.Date(2024, 3, 5, 10, 30, 0, 123456000, time.UTC)
	zoned := time.Date(2024, 3, 5, 10, 30, 0, 0, time.FixedZone("CET", 3600))
	took := 90 * time.Second
	whole := 3.0
	pointed := &took
	cases := []struct {
		gqlType string
		value   any
		want    any
	}{
		{"TIMESTAMP", &at, at},
		{"ZONED DATETIME", &zoned, zoned},
		{"DURATION", &took, Duration{Nanos: int64(took)}},
		{"DURATION", &pointed, Duration{Nanos: int64(took)}},
		{"FLOAT64", &whole, nil},
	}
	for _, c := range cases {
		typed, back := typedBack(t, db, c.gqlType, c.value)
		if !typed {
			t.Errorf("%T arrived as %#v, not as a %s", c.value, back, c.gqlType)
		}
		if c.want != nil && !sameTemporal(c.want, back) {
			t.Errorf("%T came back as %#v", c.value, back)
		}
	}
	for _, value := range []any{(*time.Time)(nil), (*time.Duration)(nil), (*float64)(nil)} {
		result, err := db.ExecuteParams("RETURN $v IS NULL AS null", map[string]any{"v": value})
		if err != nil || result.Rows[0]["null"] != true {
			t.Errorf("a nil %T did not arrive as null: %v %v", value, result, err)
		}
	}
	// Inside a list and a map too
	result, err := db.ExecuteParams(
		"RETURN $xs[0] IS TYPED TIMESTAMP AND $m.took IS TYPED DURATION AS typed",
		map[string]any{"xs": []any{&at}, "m": map[string]any{"took": &took}})
	if err != nil || result.Rows[0]["typed"] != true {
		t.Errorf("nested pointers: %v %v", result, err)
	}
}

// TimeOf of a time.Time whose offset has seconds keeps the instant, as a
// ZONED DATETIME does: the clock reading at the offset's whole minutes.
func TestTimeOfAnOffsetWithSecondsKeepsTheInstant(t *testing.T) {
	amsterdam1900 := time.Date(1900, 6, 1, 12, 0, 0, 0, time.FixedZone("AMT", 1172))
	want := must(NewZonedTime(11, 59, 28, 0, 1140))
	if got := TimeOf(amsterdam1900); got != want {
		t.Errorf("TimeOf gave %v, want %v", got, want)
	}
	behind := time.Date(1900, 6, 1, 12, 0, 0, 0, time.FixedZone("", -(3600+30)))
	want = must(NewZonedTime(12, 0, 30, 0, -3600))
	if got := TimeOf(behind); got != want {
		t.Errorf("TimeOf gave %v, want %v", got, want)
	}
}

// An offset whose hour or minute field carries a sign is not a time, as a
// sign in any other field is not.
func TestSignedOffsetFieldsAreRefused(t *testing.T) {
	for _, text := range []string{"12:30:00+-1:00", "12:30:00++1:00", "12:30:00--1:00", "12:30:00+01:-1", "12:30:00+01:+1"} {
		if v, err := ParseTime(text); err == nil {
			t.Errorf("time %q was read as %v", text, v)
		}
	}
}

// A duration whose components do not fit 64 bits is refused, not wrapped
// around to another duration.
func TestDurationOverflowIsRefused(t *testing.T) {
	for _, text := range []string{
		"P768614336404564651Y",    // 12 times this passes 2^63 months
		"P1317624576693539402W",   // 7 times this passes 2^63 days
		"PT2562048H",              // past 2^63 nanoseconds
		"PT153722867M281S",        // the sum passes 2^63 nanoseconds
		"PT9223372037S",           // the seconds alone pass it
		"P9223372036854775807M1Y", // the months' sum passes it
		"-P-9223372036854775808D", // the negation passes it
		"PT-9223372037S",          // the negative seconds pass it
	} {
		if v, err := ParseDuration(text); err == nil {
			t.Errorf("duration %q was read as %#v", text, v)
		}
	}
	for text, want := range map[string]Duration{
		"P9223372036854775807M":    {Months: 9223372036854775807},
		"P-9223372036854775808D":   {Days: -9223372036854775808},
		"PT2562047H":               {Nanos: 2562047 * nanosPerHour},
		"PT9223372036.854775807S":  {Nanos: 9223372036854775807},
		"PT-9223372036.854775808S": {Nanos: -9223372036854775808},
	} {
		if v, err := ParseDuration(text); err != nil || v != want {
			t.Errorf("duration %q: %#v %v", text, v, err)
		}
	}
}

// An offset that is not whole minutes (Amsterdam's local mean time before
// 1937, +00:19:32) is refused with GQLSTATUS 22009 as a FixedZone, and in
// the named zone where the system's zone data gives Amsterdam that offset in
// 1936 (some give it Brussels' +01:00, a whole-minute offset that is kept);
// a whole-minute offset in a zone the caller chose is kept.
func TestAnOffsetThatIsNotWholeMinutesIsRefused(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	refused := func(v time.Time) {
		_, err := db.ExecuteParams("RETURN $v AS v", map[string]any{"v": v})
		var grafeoErr *Error
		if !errors.As(err, &grafeoErr) || grafeoErr.GQLStatus != "22009" {
			t.Errorf("%v: got %v, want GQLSTATUS 22009", v, err)
		}
	}
	refused(time.Date(1936, 5, 1, 12, 0, 0, 0, time.FixedZone("LMT", 19*60+32)))
	amsterdam, err := time.LoadLocation("Europe/Amsterdam")
	if err != nil {
		t.Fatal(err)
	}
	named := time.Date(1936, 5, 1, 12, 0, 0, 0, amsterdam)
	if _, offset := named.Zone(); offset%60 != 0 {
		refused(named)
	} else {
		typed, back := typedBack(t, db, "ZONED DATETIME", named)
		if backTime, ok := back.(time.Time); !typed || !ok || !backTime.Equal(named) {
			t.Errorf("%v (whole minutes in this zone data) arrived typed %v, came back as %#v", named, typed, back)
		}
	}
	// A whole-minute offset off the hour is kept. No European zone has one
	// today, so the case is Kathmandu (+05:45).
	kathmandu := time.Date(2024, 1, 15, 12, 0, 0, 0, time.FixedZone("NPT", 5*3600+45*60))
	typed, back := typedBack(t, db, "ZONED DATETIME", kathmandu)
	if backTime, ok := back.(time.Time); !typed || !ok || !backTime.Equal(kathmandu) {
		t.Errorf("a +05:45 time arrived typed %v, came back as %#v", typed, back)
	}
}

// A property write refuses an offset that is not whole minutes as a query
// parameter does, with GQLSTATUS 22009.
func TestAPropertyWriteRefusesAnOffsetThatIsNotWholeMinutes(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	node, err := db.CreateNode([]string{"Person"}, map[string]any{"name": "Alix"})
	if err != nil {
		t.Fatal(err)
	}
	mean := time.Date(1936, 5, 1, 12, 0, 0, 0, time.FixedZone("LMT", 19*60+32))
	err = db.SetNodeProperty(node.ID, "since", mean)
	var grafeoErr *Error
	if !errors.As(err, &grafeoErr) || grafeoErr.GQLStatus != "22009" {
		t.Errorf("got %v, want GQLSTATUS 22009", err)
	}
}

// A time in a daylight saving gap (02:30 on 2024-03-31 does not exist in
// Amsterdam) is the instant Go gives it, and comes back as that instant.
func TestATimeInADaylightSavingGapKeepsItsInstant(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	amsterdam, err := time.LoadLocation("Europe/Amsterdam")
	if err != nil {
		t.Fatal(err)
	}
	gap := time.Date(2024, 3, 31, 2, 30, 0, 0, amsterdam)
	typed, back := typedBack(t, db, "ZONED DATETIME", gap)
	if backTime, ok := back.(time.Time); !typed || !ok || !backTime.Equal(gap) {
		t.Errorf("%v arrived typed %v, came back as %#v", gap, typed, back)
	}
}

// An offset with seconds, which openCypher has and the types here do not
// hold, comes back as its tag, and the tag goes in again as the value.
func TestAnOffsetWithSecondsComesBackAsItsTag(t *testing.T) {
	db, err := OpenInMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, c := range []struct{ gqlType, tag, text string }{
		{"TIME", "$time", "12:34:56+02:05:59"},
		{"ZONED DATETIME", "$zoned_datetime", "2024-03-15T12:34:56-02:05:07"},
	} {
		var value any = map[string]any{c.tag: c.text}
		for range 2 {
			typed, back := typedBack(t, db, c.gqlType, value)
			tagged, ok := back.(map[string]any)
			if !typed || !ok || len(tagged) != 1 || tagged[c.tag] != c.text {
				t.Errorf("%s %s arrived typed %v, came back as %#v", c.gqlType, c.text, typed, back)
			}
			value = back
		}
	}
}
