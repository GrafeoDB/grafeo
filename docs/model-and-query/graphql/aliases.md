---
title: Aliases & Fragments
description: Advanced GraphQL query composition with aliases and fragments.
tags:
  - graphql
  - aliases
  - fragments
---

# Aliases & Fragments

This guide covers advanced GraphQL query composition using aliases, named fragments and inline fragments.

## Aliases

Aliases rename fields in the result or query the same type multiple times:

### Renaming Fields

```graphql
{
  Person(name: "Alix") {
    fullName: name
    yearsOld: age
  }
}
```

Returns `fullName` and `yearsOld` instead of `name` and `age`.

### Multiple Queries

Query the same type with different filters using aliases:

```graphql
{
  alix: Person(name: "Alix") {
    name
    age
  }
  gus: Person(name: "Gus") {
    name
    age
  }
}
```

### Aliasing Nested Fields

```graphql
{
  Person(name: "Alix") {
    name
    closeFriends: friends {
      name
    }
  }
}
```

## Named Fragments

Fragments define reusable sets of fields:

### Defining and Using Fragments

```graphql
query {
  Person(name: "Alix") {
    ...PersonFields
  }
}

fragment PersonFields on Person {
  name
  age
  email
}
```

The fragment's fields are included wherever the spread (`...PersonFields`) appears, as if they were written there. A fragment can hold relationships, aggregates and other fragments, and a field that is selected twice (the same name, field and arguments) is returned once.

A query fails with an error that names the fragment when it spreads one that is not defined, or one that includes itself, also through another fragment. Fields and fragments together nest up to 128 levels deep, and a query with its fragments written out may be as long as a query itself (16 MiB by default, `max_query_length`). The types around each field count too, and so do the columns each root field gets from the others.

### Fragments Across Multiple Queries

```graphql
query {
  alix: Person(name: "Alix") {
    ...PersonInfo
  }
  gus: Person(name: "Gus") {
    ...PersonInfo
  }
}

fragment PersonInfo on Person {
  name
  age
  city
}
```

## Type Conditions

The type after `on` is a condition on the node's labels, for a named and an inline fragment alike. An inline fragment applies it directly in the selection set:

```graphql
{
  Person {
    name
    ... on Employee {
      department
      salary
    }
  }
}
```

This returns every person, with `department` and `salary` only for nodes that also have the `Employee` label and null for the others.

- A row in which none of the fields is selected is left out: `{ Person { ... on Employee { salary } } }` returns employees only.
- A condition around a relationship is part of its match: `... on Employee { manages { name } }` returns a row per match, and none for the other people. Selecting one relationship under two different conditions is not supported; give each its own alias.
- In a query over RDF every selected field has to match for a row to exist, and so does the type of a fragment.

### Without Type Condition

Inline fragments can also be used without a type condition for grouping with directives:

```graphql
{
  Person {
    name
    ... @include(if: true) {
      age
      email
    }
  }
}
```

## Directives

Grafeo supports the standard GraphQL directives on fields (root fields and mutations too), fragment spreads and inline fragments. The value of `if` is `true`, `false` or a variable, which takes the parameter's value or else its declared default; a variable without a boolean value is an error.

### @include

Conditionally include fields:

```graphql
query GetPerson($withAge: Boolean!) {
  Person(name: "Alix") {
    name
    age @include(if: $withAge)
  }
}
```

### @skip

Conditionally skip fields:

```graphql
query GetPerson($hideEmail: Boolean!) {
  Person(name: "Alix") {
    name
    email @skip(if: $hideEmail)
  }
}
```

A field whose selection is left empty by its directives returns no column.

## Several Root Fields

The rows of several root fields follow each other in one result. Its columns are those of all of them, by name, with null where a root field has no such column:

```graphql
{
  Person { name age }
  Company { name founded }
}
```

This returns the columns `name`, `age` and `founded`: a person's row has a null `founded`, a company's a null `age`.

A mutation has one root field: one with several is refused before anything is written. Send one mutation per field, in a transaction if they belong together.

## Python Example

```python
import grafeo

db = grafeo.GrafeoDB()

# Create data
db.execute("INSERT (:Person {name: 'Alix', age: 30, city: 'Utrecht'})")
db.execute("INSERT (:Person {name: 'Gus', age: 25, city: 'Portland'})")

# Using aliases
result = db.execute_graphql("""
{
  alix: Person(name: "Alix") {
    name
    age
  }
  gus: Person(name: "Gus") {
    name
    age
  }
}
""")
for row in result:
    print(row)

# Using fragments
result = db.execute_graphql("""
query {
  Person(name: "Alix") {
    ...PersonDetails
  }
}

fragment PersonDetails on Person {
  name
  age
  city
}
""")
for row in result:
    print(row)
```

## Feature Summary

| Feature | Syntax | Description |
|---------|--------|-------------|
| Field alias | `alias: field` | Rename a field in the result |
| Query alias | `alias: Type(args) { ... }` | Query same type multiple times |
| Named fragment | `fragment Name on Type { ... }` | Reusable field set |
| Fragment spread | `...FragmentName` | Include a named fragment |
| Inline fragment | `... on Type { ... }` | Fields of one type, null for others |
| @include | `@include(if: $var)` | Conditionally include |
| @skip | `@skip(if: $var)` | Conditionally skip |
