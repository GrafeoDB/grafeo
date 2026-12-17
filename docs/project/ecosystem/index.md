# Ecosystem

The GrafeoDB ecosystem extends beyond the core database with a server and its wire protocols, AI integrations, visualization, browser apps and benchmarking.

<div class="grid cards" markdown>

-   :material-server:{ .lg .middle } **grafeo-server**

    ---

    HTTP server & web UI for Grafeo: REST API, transactions, single binary (about 48 MB Docker image).

    [:octicons-arrow-right-24: Learn more](grafeo-server.md)

-   :material-lan-connect:{ .lg .middle } **gwp**

    ---

    GQL Wire Protocol: a pure Rust gRPC wire protocol for GQL (ISO/IEC 39075), with client bindings; grafeo-server speaks it.

    [:octicons-mark-github-16: GitHub](https://github.com/GrafeoDB/gwp)

-   :material-power-plug:{ .lg .middle } **boltr**

    ---

    A pure Rust implementation of the Bolt v5.x wire protocol, so Bolt drivers connect to grafeo-server.

    [:octicons-mark-github-16: GitHub](https://github.com/GrafeoDB/boltr)

-   :material-chart-line:{ .lg .middle } **graph-bench**

    ---

    Head-to-head benchmark of embedded graph databases, with every answer checked before it is timed.

    [:octicons-arrow-right-24: Learn more](graph-bench.md)

-   :material-vector-point:{ .lg .middle } **anywidget-vector**

    ---

    Interactive 3D vector visualization for embeddings in Python notebooks.

    [:octicons-arrow-right-24: Learn more](anywidget-vector.md)

-   :material-graph:{ .lg .middle } **anywidget-graph**

    ---

    Interactive graph visualization widget for Python notebooks with multi-backend support.

    [:octicons-arrow-right-24: Learn more](anywidget-graph.md)

-   :material-web:{ .lg .middle } **grafeo-web**

    ---

    Browser-based Grafeo via WebAssembly with IndexedDB persistence.

    [:octicons-arrow-right-24: Learn more](grafeo-web.md)

-   :material-play-box-outline:{ .lg .middle } **Playground**

    ---

    Write GQL, Cypher, SPARQL, Gremlin, GraphQL or SQL/PGQ and see the graph, with Grafeo running in the browser: no install, no server.

    [:octicons-arrow-right-24: Open](https://playground.grafeo.dev/)

-   :material-code-braces-box:{ .lg .middle } **IDE**

    ---

    A graph database IDE in the browser: query tabs, transactions, vector search and 3D views; the data stays on the machine.

    [:octicons-arrow-right-24: Open](https://ide.grafeo.dev/)

-   :material-robot:{ .lg .middle } **Grafeo AI**

    ---

    Agent memory, MCP tools and LangChain and LlamaIndex stores on Grafeo, in one file.

    [:octicons-arrow-right-24: Open](https://grafeo.ai/)

-   :material-brain:{ .lg .middle } **grafeo-memory**

    ---

    Memory for agents and LLM applications in one Grafeo file: facts, entities, search and change history, with any LLM.

    [:octicons-arrow-right-24: Learn more](grafeo-memory.md)

-   :material-chip:{ .lg .middle } **grafeo-mcp**

    ---

    Model Context Protocol server: expose a graph database as tools for LLM agents.

    [:octicons-arrow-right-24: Learn more](grafeo-mcp.md)

-   :material-link-variant:{ .lg .middle } **grafeo-langchain**

    ---

    LangChain integration for Grafeo: graph store, question answering, and a vector store with graph traversal for Graph RAG.

    [:octicons-arrow-right-24: Learn more](grafeo-langchain.md)

-   :material-book-search:{ .lg .middle } **grafeo-llamaindex**

    ---

    LlamaIndex integration: PropertyGraphStore, vector search and knowledge graph construction.

    [:octicons-arrow-right-24: Learn more](grafeo-llamaindex.md)

-   :material-view-dashboard:{ .lg .middle } **grafeo-ui**

    ---

    `@grafeo-db/ui`: the Grafeo apps' React parts: the workbench, the query editor and the graph in 2D and 3D.

    [:octicons-mark-github-16: GitHub](https://github.com/GrafeoDB/grafeo-ui)

-   :material-scatter-plot:{ .lg .middle } **kosmeo and kosmeo-view**

    ---

    Force-directed graph layout for node-link views in 2D, 2.5D and 3D, in Rust, WebAssembly and Python; kosmeo-view draws it in React in 2D and 3D, with a legend and controls.

    [:octicons-mark-github-16: GitHub](https://github.com/GrafeoDB/kosmeo)

-   :material-expansion-card:{ .lg .middle } **grafeo-cuda**

    ---

    GPU graph algorithms for Grafeo on NVIDIA GPUs (PageRank, BFS, triangle counting, k-truss), in Rust with Python bindings.

    [:octicons-mark-github-16: GitHub](https://github.com/GrafeoDB/grafeo-cuda)

-   :material-table-arrow-right:{ .lg .middle } **Arrow / Polars / pandas**

    ---

    Zero-copy bulk export via Arrow IPC for analytics workflows. `nodes_to_arrow()`, `nodes_to_polars()`, DuckDB integration.

    [:octicons-arrow-right-24: Arrow export tutorial](../../get-started/examples/arrow-export-example.md)

</div>
