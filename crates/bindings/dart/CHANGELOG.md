# Changelog

## 0.6.6

- Version bump to match workspace release

## 0.6.5

- Version bump to match workspace release

## 0.6.4

- Version bump to match workspace release

## 0.6.3

- Version bump to match workspace release

## 0.6.2

- Version bump to match workspace release

## 0.6.1

- Dates, times, durations and zoned datetimes come back as `GrafeoDate`, `GrafeoTime`, `GrafeoDuration` and `GrafeoZonedDateTime`, and go back in as the same GQL type; a `Duration` parameter keeps its fraction of a second and its sign.
- Bytes, NaN and infinities arrive as native values, also in streamed rows; a map with a tag beside other keys stays a map.
- `rollback()` after a failed `commit()` does nothing, as in the other bindings.

## 0.6.0-beta.1

- Version bump to match workspace release

## 0.5.44

- Version bump to match workspace release

## 0.5.43

- Version bump to match workspace release

## 0.5.42

- Version bump to match workspace release

## 0.5.41

- Version bump to match workspace release

## 0.5.40

- Version bump to match workspace release

## 0.5.39

- Version bump to match workspace release

## 0.5.38

- Version bump to match workspace release

## 0.5.37

- Version bump to match workspace release

## 0.5.36

- Version bump to match workspace release

## 0.5.35

- Version bump to match workspace release

## 0.5.34

- Version bump to match workspace release

## 0.5.33

- Version bump to match workspace release

## 0.5.32

- Version bump to match workspace release

## 0.5.31

- Version bump to match workspace release

## 0.5.30

- Version bump to match workspace release

## 0.5.29

- Version bump to match workspace release

## 0.5.28

- Version bump to match workspace release

## 0.5.27

- Version bump to match workspace release

## 0.5.26

- Version bump to match workspace release

## 0.5.25

- Version bump to match workspace release

## 0.5.24

- Version bump to match workspace release

## 0.5.23

- Version bump to match workspace release

## 0.5.22

- Version bump to match workspace release

## 0.5.21

- Initial release of Dart FFI bindings for Grafeo
- Full API: GQL query execution, parameterized queries, ACID transactions, typed node/edge CRUD, vector search (k-NN + MMR)
- `NativeFinalizer` for automatic native resource cleanup
- Sealed exception hierarchy matching C status codes
- Based on community contribution by @CorvusYe (PR #138)
