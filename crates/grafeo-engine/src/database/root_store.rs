//! The root store a database's loads, replays and standalone changes write:
//! its named graphs, their indexes, its epoch, and its rows
//! ([`LoadTarget`]): the row-group store. The readers of earlier formats (a
//! 0.5.x file and its WAL, a 0.5.x WAL directory, a snapshot, the embeddings
//! an older build spilled), the replay of a standalone change and a graph
//! copy are written against this trait, which the row-group store answers
//! by its inherent methods of the same names (H4, #416, settles the store
//! contract these become part of).

#[cfg(feature = "gql")]
use grafeo_common::change::DataOp;
#[cfg(any(feature = "gql", feature = "wal", feature = "grafeo-file"))]
use grafeo_common::types::EpochId;
use grafeo_core::graph::apply::GraphBackend;
use grafeo_core::graph::load::LoadTarget;
use grafeo_core::graph::rowgroup::RowGroupStore;

use super::catalog_section::CatalogStore;

/// See the module docs.
pub(crate) trait RootStore: CatalogStore + LoadTarget + GraphBackend {
    /// Drops the named graph `name`; `false` when there is none.
    fn drop_graph(&self, name: &str) -> bool;

    /// The named graph `name`, created when there is none.
    ///
    /// # Errors
    ///
    /// When every graph id was given out.
    #[cfg(feature = "wal")]
    fn graph_or_create(
        &self,
        name: &str,
    ) -> grafeo_common::utils::error::Result<std::sync::Arc<Self>>;

    /// Creates the property index on `key`, built from the data.
    ///
    /// # Errors
    ///
    /// The error of reading a part on file: no index is created.
    fn create_property_index(&self, key: &str) -> grafeo_common::utils::error::Result<()>;

    /// The buffer manager its memory comes from, once a database attached
    /// it: an index build reserves its estimate there first.
    fn memory_manager_of(
        &self,
    ) -> Option<std::sync::Arc<grafeo_common::memory::buffer::BufferManager>>;

    /// The nodes it holds, counted without a scan (an index build's
    /// estimate).
    fn nodes_held(&self) -> usize;

    /// Whether its values, or those of its named graphs, may hold a point:
    /// a group that logs them goes into a segment flagged for points.
    #[cfg(all(feature = "wal", feature = "gql"))]
    fn holds_points(&self) -> bool;

    /// Drops the property index on `key`; `false` when there is none.
    fn drop_property_index(&self, key: &str) -> bool;

    /// Creates the property index on `key` of `label`, built from the data.
    ///
    /// # Errors
    ///
    /// As [`create_property_index`](Self::create_property_index).
    fn create_label_index(&self, label: &str, key: &str)
    -> grafeo_common::utils::error::Result<()>;

    /// Reads the parts on file an index on `key` of `label` (`None`: of every node) is created
    /// from, so creating it after its log record cannot fail on them.
    ///
    /// # Errors
    ///
    /// The error of reading a part.
    fn load_index_parts(
        &self,
        label: Option<&str>,
        key: &str,
    ) -> grafeo_common::utils::error::Result<()>;

    /// Holds the property index on `key` of `label` (`None`: of every label) by its definition,
    /// for its first use to build: what an open does.
    fn declare_index(&self, label: Option<&str>, key: &str);

    /// Drops the property index on `key` of `label`; `false` when there is none.
    fn drop_label_index(&self, label: &str, key: &str) -> bool;

    /// Installs `index` as the vector index on `label:property`.
    ///
    /// # Errors
    ///
    /// As [`create_property_index`](Self::create_property_index).
    #[cfg(feature = "vector-index")]
    fn add_vector_index(
        &self,
        label: &str,
        property: &str,
        index: std::sync::Arc<grafeo_core::index::vector::VectorIndexKind>,
    ) -> grafeo_common::utils::error::Result<()>;

    /// Holds the vector index on `label:property` by its definition, for its first use to build in
    /// `index`, one without a vector: what an open does. An index there already is kept.
    #[cfg(feature = "vector-index")]
    fn declare_vector_index(
        &self,
        label: &str,
        property: &str,
        index: grafeo_core::index::vector::VectorIndexKind,
    );

    /// Removes the vector index on `label:property`; `false` when there is
    /// none.
    #[cfg(feature = "vector-index")]
    fn remove_vector_index(&self, label: &str, property: &str) -> bool;

    /// The quantization of the vector index on `label:property`, built or declared.
    #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
    fn vector_index_quantization(
        &self,
        label: &str,
        property: &str,
    ) -> Option<grafeo_core::index::vector::QuantizationType>;

    /// Fills values of `key` an older build spilled (#594) into the nodes
    /// of `label` that have none; returns how many it filled (see
    /// `RowGroupStore::fill_missing_node_values`).
    ///
    /// # Errors
    ///
    /// The error of reading a stored value, or of a value the store refuses.
    #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
    fn fill_missing_node_values(
        &self,
        label: &str,
        key: &grafeo_common::types::PropertyKey,
        values: Vec<(grafeo_common::types::NodeId, grafeo_common::types::Value)>,
    ) -> grafeo_common::utils::error::Result<usize>;

    /// Installs `index` as the text index on `label:property`.
    ///
    /// # Errors
    ///
    /// As [`create_property_index`](Self::create_property_index).
    #[cfg(feature = "text-index")]
    fn add_text_index(
        &self,
        label: &str,
        property: &str,
        index: std::sync::Arc<parking_lot::RwLock<grafeo_core::index::text::InvertedIndex>>,
    ) -> grafeo_common::utils::error::Result<()>;

    /// Holds the text index on `label:property` by its definition, for its first use to build: what
    /// an open does. An index there already is kept.
    #[cfg(feature = "text-index")]
    fn declare_text_index(
        &self,
        label: &str,
        property: &str,
        options: grafeo_core::index::text::TextIndexOptions,
    );

    /// Removes the text index on `label:property`; `false` when there is
    /// none.
    #[cfg(feature = "text-index")]
    fn remove_text_index(&self, label: &str, property: &str) -> bool;

    /// Moves the store's epoch to `epoch` when it is later.
    #[cfg(any(feature = "gql", feature = "wal", feature = "grafeo-file"))]
    fn sync_epoch(&self, epoch: EpochId);

    /// A commit of the WAL of the first log format, replayed: the store
    /// moves to a new epoch, so the rows the next commit writes are stamped
    /// after it.
    #[cfg(feature = "wal")]
    fn replayed_commit(&self);

    /// The create ops of every node, then every edge, a reader at `epoch`
    /// sees, with their ids, labels and values at `epoch`: what a graph copy
    /// logs and applies. An item is the error of a read the store cannot
    /// do.
    #[cfg(feature = "gql")]
    fn copied(
        &self,
        epoch: EpochId,
    ) -> Box<dyn Iterator<Item = grafeo_common::utils::error::Result<DataOp>> + '_>;

    /// Loads the sections of `image`, the image of the database file `file`
    /// (`None` for a copy in memory), into `store`, `catalog` and the RDF
    /// store, as an open loads them (see `sections::load_sections`).
    ///
    /// # Errors
    ///
    /// The errors of reading a section, and the refusal of data this build
    /// cannot read.
    #[cfg(feature = "grafeo-file")]
    fn load_image(
        store: &std::sync::Arc<Self>,
        image: &dyn grafeo_common::storage::ImageSource,
        file: Option<&std::path::Path>,
        catalog: &std::sync::Arc<crate::catalog::Catalog>,
        #[cfg(feature = "triple-store")] rdf_store: &std::sync::Arc<
            grafeo_core::graph::rdf::RdfStore,
        >,
    ) -> grafeo_common::utils::error::Result<super::sections::LoadedSections>;
}

/// Implements the index and graph methods of [`RootStore`] for a store by
/// its inherent methods of the same names.
macro_rules! root_store_indexes {
    () => {
        fn drop_graph(&self, name: &str) -> bool {
            Self::drop_graph(self, name)
        }

        #[cfg(feature = "wal")]
        fn graph_or_create(
            &self,
            name: &str,
        ) -> grafeo_common::utils::error::Result<std::sync::Arc<Self>> {
            Ok(Self::graph_or_create(self, name)?)
        }

        fn create_property_index(&self, key: &str) -> grafeo_common::utils::error::Result<()> {
            Self::create_property_index(self, key)
        }

        fn drop_property_index(&self, key: &str) -> bool {
            Self::drop_property_index(self, key)
        }

        fn create_label_index(
            &self,
            label: &str,
            key: &str,
        ) -> grafeo_common::utils::error::Result<()> {
            Self::create_label_index(self, label, key)
        }

        fn load_index_parts(
            &self,
            label: Option<&str>,
            key: &str,
        ) -> grafeo_common::utils::error::Result<()> {
            Self::load_index_parts(self, label, key)
        }

        fn declare_index(&self, label: Option<&str>, key: &str) {
            Self::declare_index(self, label, key);
        }

        fn drop_label_index(&self, label: &str, key: &str) -> bool {
            Self::drop_label_index(self, label, key)
        }

        #[cfg(feature = "vector-index")]
        fn add_vector_index(
            &self,
            label: &str,
            property: &str,
            index: std::sync::Arc<grafeo_core::index::vector::VectorIndexKind>,
        ) -> grafeo_common::utils::error::Result<()> {
            Self::add_vector_index(self, label, property, index)
        }

        #[cfg(feature = "vector-index")]
        fn declare_vector_index(
            &self,
            label: &str,
            property: &str,
            index: grafeo_core::index::vector::VectorIndexKind,
        ) {
            Self::declare_vector_index(self, label, property, index);
        }

        #[cfg(feature = "vector-index")]
        fn remove_vector_index(&self, label: &str, property: &str) -> bool {
            Self::remove_vector_index(self, label, property)
        }

        #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
        fn vector_index_quantization(
            &self,
            label: &str,
            property: &str,
        ) -> Option<grafeo_core::index::vector::QuantizationType> {
            Self::vector_index_quantization(self, label, property)
        }

        #[cfg(all(feature = "grafeo-file", feature = "vector-index"))]
        fn fill_missing_node_values(
            &self,
            label: &str,
            key: &grafeo_common::types::PropertyKey,
            values: Vec<(grafeo_common::types::NodeId, grafeo_common::types::Value)>,
        ) -> grafeo_common::utils::error::Result<usize> {
            Self::fill_missing_node_values(self, label, key, values)
        }

        #[cfg(feature = "text-index")]
        fn add_text_index(
            &self,
            label: &str,
            property: &str,
            index: std::sync::Arc<parking_lot::RwLock<grafeo_core::index::text::InvertedIndex>>,
        ) -> grafeo_common::utils::error::Result<()> {
            Self::add_text_index(self, label, property, index)
        }

        #[cfg(feature = "text-index")]
        fn declare_text_index(
            &self,
            label: &str,
            property: &str,
            options: grafeo_core::index::text::TextIndexOptions,
        ) {
            Self::declare_text_index(self, label, property, options);
        }

        #[cfg(feature = "text-index")]
        fn remove_text_index(&self, label: &str, property: &str) -> bool {
            Self::remove_text_index(self, label, property)
        }

        #[cfg(any(feature = "gql", feature = "wal", feature = "grafeo-file"))]
        fn sync_epoch(&self, epoch: EpochId) {
            Self::sync_epoch(self, epoch);
        }
    };
}

impl RootStore for RowGroupStore {
    root_store_indexes!();

    fn memory_manager_of(
        &self,
    ) -> Option<std::sync::Arc<grafeo_common::memory::buffer::BufferManager>> {
        self.memory_manager().cloned()
    }

    fn nodes_held(&self) -> usize {
        self.nodes_counted()
    }

    #[cfg(all(feature = "wal", feature = "gql"))]
    fn holds_points(&self) -> bool {
        Self::holds_points(self)
    }

    /// Loads the sections into the root (see
    /// `row_group_sections::load_row_group_sections`), which also puts the
    /// catalog's indexes in it.
    #[cfg(feature = "grafeo-file")]
    fn load_image(
        store: &std::sync::Arc<Self>,
        image: &dyn grafeo_common::storage::ImageSource,
        file: Option<&std::path::Path>,
        catalog: &std::sync::Arc<crate::catalog::Catalog>,
        #[cfg(feature = "triple-store")] rdf_store: &std::sync::Arc<
            grafeo_core::graph::rdf::RdfStore,
        >,
    ) -> grafeo_common::utils::error::Result<super::sections::LoadedSections> {
        super::row_group_sections::load_row_group_sections(
            image,
            file,
            store,
            catalog,
            #[cfg(feature = "triple-store")]
            rdf_store,
        )
    }

    /// Each replayed commit gets an epoch of its own, as a commit of the
    /// log does: the rows the next one writes are stamped after it.
    #[cfg(feature = "wal")]
    fn replayed_commit(&self) {
        self.new_epoch();
    }

    #[cfg(feature = "gql")]
    fn copied(
        &self,
        epoch: EpochId,
    ) -> Box<dyn Iterator<Item = grafeo_common::utils::error::Result<DataOp>> + '_> {
        let nodes = self.nodes_at(epoch).map(|node| {
            node.map(|node| DataOp::CreateNode {
                id: node.id,
                labels: node.labels,
                properties: node.properties.into_iter().collect(),
            })
        });
        let edges = self.edges_at(epoch).map(|edge| {
            edge.map(|edge| DataOp::CreateEdge {
                id: edge.id,
                src: edge.src,
                dst: edge.dst,
                edge_type: edge.edge_type,
                properties: edge.properties.into_iter().collect(),
            })
        });
        Box::new(nodes.chain(edges))
    }
}
