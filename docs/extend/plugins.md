---
title: Plugins
description: Extending Grafeo with code of your own, through procedures.
tags:
  - extending
  - plugins
---

# Plugins

Grafeo loads no plugins: it has no plugin directory, and its plugin registry is internal.

Code of your own runs as a [procedure](procedures.md): registered in Rust with `Config::with_procedure` and called with `CALL` from GQL, Cypher and SQL/PGQ. A [storage backend](storage-backends.md) of your own holds the graph in a store you write.
