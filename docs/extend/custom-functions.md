---
title: Custom Functions
description: Functions of your own, through procedures.
tags:
  - extending
  - functions
---

# Custom Functions

Grafeo has no registration for scalar or aggregate functions of your own: an expression calls the built-in functions only.

Code of your own runs as a [procedure](procedures.md): registered in Rust with `Config::with_procedure` and called with `CALL` from GQL, Cypher and SQL/PGQ.
