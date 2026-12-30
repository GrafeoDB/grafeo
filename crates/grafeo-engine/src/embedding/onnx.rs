//! ONNX Runtime embedding model implementation.

use grafeo_common::utils::error::{Error, Result};
use ort::environment::Environment;
use ort::session::Session;
use parking_lot::Mutex;
use std::path::Path;
use std::sync::OnceLock;
use tokenizers::{EncodeOptions, Tokenizer, TruncationParams};

use super::{EmbeddingModel, EmbeddingOptions, Pooling};

/// The process's ONNX Runtime environment, built on first use and kept for the
/// life of the process: ONNX Runtime allows one environment per process, and
/// every session is built in it.
///
/// # Errors
///
/// When the environment cannot be built, for example because the application
/// built its own ONNX Runtime environment first: Grafeo cannot share it.
fn onnx_environment() -> Result<&'static Environment> {
    static ENVIRONMENT: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            ort::init()
                .with_name("grafeo")
                .build()
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| {
            Error::Internal(format!(
                "Failed to create the ONNX Runtime environment: {e} (an application that builds \
                 its own ONNX Runtime environment cannot load Grafeo embedding models in the same \
                 process)"
            ))
        })
}

/// The inputs Grafeo can give a model, by name.
const INPUTS: [&str; 3] = ["input_ids", "attention_mask", "token_type_ids"];

/// An embedding model backed by an ONNX session and a Hugging Face tokenizer.
///
/// Load from local files using [`from_files()`](Self::from_files). The model
/// must accept `input_ids`, and may ask for `attention_mask` and
/// `token_type_ids`, as i64 tensors. Its first output is one vector per text,
/// or one per token, which a [`Pooling`] makes the vector of the text.
pub struct OnnxEmbeddingModel {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    /// With the special tokens, and without padding: a batch pads itself.
    encode: EncodeOptions,
    /// Those of [`INPUTS`] the model asks for.
    inputs: Vec<&'static str>,
    pooling: Option<Pooling>,
    normalize: bool,
    dimensions: usize,
    name: String,
    batch_size: usize,
}

impl std::fmt::Debug for OnnxEmbeddingModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxEmbeddingModel")
            .field("name", &self.name)
            .field("dimensions", &self.dimensions)
            .field("batch_size", &self.batch_size)
            .finish()
    }
}

impl OnnxEmbeddingModel {
    /// Loads a pre-configured embedding model, downloading from HuggingFace Hub if needed.
    ///
    /// For preset models, the ONNX model and tokenizer are automatically downloaded
    /// on first use and cached locally. See [`EmbeddingModelConfig`](super::EmbeddingModelConfig)
    /// for available presets.
    ///
    /// # Errors
    ///
    /// Returns an error if the model fails to download, load, or initialize.
    #[cfg(feature = "embed")]
    pub fn from_config(config: super::EmbeddingModelConfig) -> Result<Self> {
        Self::from_config_with_options(config, EmbeddingOptions::default())
    }

    /// Loads a pre-configured embedding model with custom options.
    ///
    /// See [`EmbeddingOptions`] for batch size, threads, pooling and normalization. An option
    /// that is set wins over what a preset states.
    ///
    /// # Errors
    ///
    /// Returns an error if the model fails to download, and those of
    /// [`from_files_with_options()`](Self::from_files_with_options).
    #[cfg(feature = "embed")]
    pub fn from_config_with_options(
        config: super::EmbeddingModelConfig,
        mut options: EmbeddingOptions,
    ) -> Result<Self> {
        let spec = config.model_spec();
        if let Some(spec) = spec {
            options.pooling.get_or_insert(spec.pooling);
            options.normalize.get_or_insert(true);
        }
        let files = super::download::resolve(&config)?;
        let max_tokens = spec.map(|spec| spec.max_tokens);
        Self::load(
            files.name,
            &files.model_path,
            &files.tokenizer_path,
            &options,
            max_tokens,
        )
    }

    /// Loads an embedding model from local ONNX model and tokenizer files.
    ///
    /// # Arguments
    ///
    /// * `name` - Human-readable model name (e.g., "all-MiniLM-L6-v2")
    /// * `model_path` - Path to the `.onnx` model file
    /// * `tokenizer_path` - Path to the `tokenizer.json` file
    ///
    /// # Errors
    ///
    /// As [`from_files_with_options()`](Self::from_files_with_options): a model that gives one
    /// vector per token needs a pooling, so load it with that.
    pub fn from_files(
        name: impl Into<String>,
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::from_files_with_options(
            name,
            model_path,
            tokenizer_path,
            EmbeddingOptions::default(),
        )
    }

    /// Loads an embedding model from local files with custom options.
    ///
    /// # Errors
    ///
    /// Returns an error if the files cannot be loaded, if the model asks for an input Grafeo does
    /// not give, or if it gives one vector per token and the options state no pooling.
    pub fn from_files_with_options(
        name: impl Into<String>,
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        options: EmbeddingOptions,
    ) -> Result<Self> {
        Self::load(
            name.into(),
            model_path.as_ref(),
            tokenizer_path.as_ref(),
            &options,
            None,
        )
    }

    /// Loads a model, which cuts a text after `max_tokens`, or where its tokenizer file says.
    fn load(
        name: String,
        model_path: &Path,
        tokenizer_path: &Path,
        options: &EmbeddingOptions,
        max_tokens: Option<usize>,
    ) -> Result<Self> {
        let session = Session::builder(onnx_environment()?)
            .map_err(|e| Error::Internal(format!("Failed to create ONNX session builder: {e}")))?
            .with_inter_threads(options.inter_threads)
            .map_err(|e| Error::Internal(format!("Failed to set inter threads: {e}")))?
            .with_intra_threads(options.intra_threads)
            .map_err(|e| Error::Internal(format!("Failed to set intra threads: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| Error::Internal(format!("Failed to load ONNX model: {e}")))?;
        let tokenizer = tokenizers::from_file(tokenizer_path)
            .map_err(|e| Error::Internal(format!("Failed to load tokenizer: {e}")))?;
        let mut encode = EncodeOptions::default().without_padding();
        if let Some(max_length) = max_tokens {
            let mut cut = TruncationParams::default();
            cut.max_length = max_length;
            encode = encode.with_truncation(cut);
        }
        let inputs = inputs_of(session.inputs().iter().map(|input| input.name()))?;
        let mut model = Self {
            session: Mutex::new(session),
            tokenizer,
            encode,
            inputs,
            pooling: options.pooling,
            normalize: options.normalize.unwrap_or(false),
            dimensions: 0,
            name,
            batch_size: options.batch_size,
        };
        model.dimensions = model.embed_batch(&["hello"])?[0].len();
        Ok(model)
    }

    /// Sets the maximum batch size for embedding generation. A model without an `attention_mask`
    /// input gets its texts one by one.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Embeds a single batch of texts.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let encodings = self
            .tokenizer
            .encode(texts, &self.encode)
            .wait()
            .map_err(|e| Error::Internal(format!("Tokenizer encode error: {e}")))?;
        if let Some(text) = encodings.iter().position(|encoding| encoding.is_empty()) {
            return Err(Error::InvalidValue(format!(
                "the text '{}' has no token for the embedding model '{}'",
                texts[text], self.name
            )));
        }

        // Pad to uniform length: the mask is 0 there
        let tokens = encodings.iter().map(|e| e.len()).max().unwrap_or(0);
        let mut ids = vec![0i64; texts.len() * tokens];
        let (mut mask, mut types) = (ids.clone(), ids.clone());
        for (row, encoding) in encodings.iter().enumerate() {
            let start = row * tokens;
            for (at, &id) in encoding.ids().iter().enumerate() {
                ids[start + at] = i64::from(id);
                mask[start + at] = 1;
            }
            for (at, &kind) in encoding.type_ids().unwrap_or_default().iter().enumerate() {
                types[start + at] = i64::from(kind);
            }
        }
        let mut given = Vec::with_capacity(self.inputs.len());
        for &name in &self.inputs {
            let data = match name {
                "input_ids" => &ids,
                "attention_mask" => &mask,
                _ => &types,
            };
            let shape = vec![texts.len(), tokens];
            let tensor = ort::value::Tensor::from_array((shape, data.clone().into_boxed_slice()))
                .map_err(|e| Error::Internal(format!("Failed to create tensor: {e}")))?;
            given.push((name, tensor));
        }

        let mut session = self.session.lock();
        let outputs = session
            .run(given)
            .map_err(|e| Error::Internal(format!("Model inference failed: {e}")))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Internal(format!("Failed to extract output tensor: {e}")))?;
        let vectors = vectors_of(shape, data, &mask, texts.len(), self.pooling)?;
        if self.normalize {
            return Ok(vectors.into_iter().map(normalized).collect());
        }
        Ok(vectors)
    }
}

/// Those of [`INPUTS`] that a model asks for by `names`.
fn inputs_of<'n>(names: impl Iterator<Item = &'n str>) -> Result<Vec<&'static str>> {
    let inputs = names
        .map(|name| {
            let known = INPUTS.into_iter().find(|known| *known == name);
            known.ok_or_else(|| {
                Error::InvalidValue(format!(
                    "the embedding model asks for the input '{name}'; Grafeo gives {}",
                    INPUTS.join(", ")
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if !inputs.contains(&"input_ids") {
        return Err(Error::InvalidValue(
            "the embedding model has no input 'input_ids'".to_string(),
        ));
    }
    Ok(inputs)
}

/// The vector of each of `texts` texts from the output `data` of a model: its own row, or its
/// tokens' rows, those where `mask` is 1, as `pooling` says.
fn vectors_of(
    shape: &[i64],
    data: &[f32],
    mask: &[i64],
    texts: usize,
    pooling: Option<Pooling>,
) -> Result<Vec<Vec<f32>>> {
    let tokens = mask.len() / texts.max(1);
    let sizes: Vec<usize> = shape
        .iter()
        .map(|&size| usize::try_from(size).unwrap_or(0))
        .collect();
    match sizes[..] {
        [rows, dims] if rows == texts && dims > 0 => {
            Ok(data.chunks_exact(dims).map(<[f32]>::to_vec).collect())
        }
        [rows, columns, dims] if rows == texts && columns == tokens && dims > 0 => {
            let pooling = pooling.ok_or_else(|| {
                Error::InvalidValue(
                    "the embedding model gives one vector per token, so it needs a pooling, \
                     'mean' or 'cls': its model card says which"
                        .to_string(),
                )
            })?;
            let of_a_text = |(data, mask): (&[f32], &[i64])| match pooling {
                Pooling::Cls => data[..dims].to_vec(),
                Pooling::Mean => mean(data.chunks_exact(dims), mask, dims),
            };
            let texts = data
                .chunks_exact(tokens * dims)
                .zip(mask.chunks_exact(tokens));
            Ok(texts.map(of_a_text).collect())
        }
        _ => Err(Error::InvalidValue(format!(
            "the embedding model gave an output of shape {shape:?} for {texts} texts of {tokens} \
             tokens: it must be one vector per text or one per token"
        ))),
    }
}

/// The mean of the vectors in `rows`, of `dims` numbers, where `mask` is 1.
fn mean<'v>(rows: impl Iterator<Item = &'v [f32]>, mask: &[i64], dims: usize) -> Vec<f32> {
    let kept: Vec<&[f32]> = (rows.zip(mask))
        .filter_map(|(row, &mask)| (mask == 1).then_some(row))
        .collect();
    let count = kept.len().max(1) as f32;
    (0..dims)
        .map(|at| kept.iter().map(|row| row[at]).sum::<f32>() / count)
        .collect()
}

/// `vector` scaled to length 1; a zero vector stays zero.
fn normalized(vector: Vec<f32>) -> Vec<f32> {
    let length = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if length == 0.0 {
        return vector;
    }
    vector.into_iter().map(|value| value / length).collect()
}

impl EmbeddingModel for OnnxEmbeddingModel {
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        // Without a mask, a model reads the padding of a shorter text as text.
        let masked = self.inputs.contains(&"attention_mask");
        let size = if masked { self.batch_size.max(1) } else { 1 };
        let mut results = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(size) {
            results.extend(self.embed_batch(chunk)?);
        }
        Ok(results)
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn name(&self) -> &str {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two texts of two numbers per token: one of three tokens, and one of two with a padded place.
    const TOKENS: [f32; 12] = [1.0, 0.0, 2.0, 4.0, 0.0, 2.0, 1.0, 0.0, 3.0, 5.0, 9.0, 9.0];
    const MASK: [i64; 6] = [1, 1, 1, 1, 1, 0];

    #[test]
    fn the_mean_leaves_out_padded_places() {
        let vectors = vectors_of(&[2, 3, 2], &TOKENS, &MASK, 2, Some(Pooling::Mean)).unwrap();
        assert_eq!(vectors, [[1.0, 2.0], [2.0, 2.5]]);
    }

    #[test]
    fn cls_is_the_first_token() {
        let texts = [5.0, 6.0, 2.0, 4.0, 7.0, 8.0, 1.0, 0.0];
        let vectors = vectors_of(&[2, 2, 2], &texts, &[1; 4], 2, Some(Pooling::Cls)).unwrap();
        assert_eq!(vectors, [[5.0, 6.0], [7.0, 8.0]]);
    }

    #[test]
    fn a_vector_per_text_needs_no_pooling_and_ignores_one() {
        let texts = [5.0, 6.0, 7.0, 8.0];
        for pooling in [None, Some(Pooling::Mean), Some(Pooling::Cls)] {
            let vectors = vectors_of(&[2, 2], &texts, &MASK, 2, pooling).unwrap();
            assert_eq!(vectors, [[5.0, 6.0], [7.0, 8.0]], "{pooling:?}");
        }
    }

    #[test]
    fn a_vector_per_token_without_a_pooling_is_refused() {
        let error = vectors_of(&[2, 3, 2], &TOKENS, &MASK, 2, None).unwrap_err();
        assert!(matches!(error, Error::InvalidValue(_)), "{error:?}");
        let text = error.to_string();
        assert!(text.contains("'mean' or 'cls'"), "{text}");
    }

    #[test]
    fn another_shape_is_refused_by_its_sizes() {
        for shape in [
            &[3, 2][..],
            &[2, 2, 3],
            &[1, 3, 4],
            &[2, 3, 0],
            &[12],
            &[2, 3, 2, 1],
        ] {
            let error = vectors_of(shape, &TOKENS, &MASK, 2, Some(Pooling::Mean)).unwrap_err();
            let text = error.to_string();
            assert!(text.contains(&format!("{shape:?}")), "{text}");
        }
    }

    #[test]
    fn a_vector_is_scaled_to_length_one_and_a_zero_one_stays() {
        assert_eq!(normalized(vec![3.0, 4.0]), [0.6, 0.8]);
        assert_eq!(normalized(vec![0.0, 0.0]), [0.0, 0.0]);
    }

    #[test]
    fn inputs_are_chosen_by_name() {
        let inputs = |names: &[&str]| inputs_of(names.iter().copied());
        let swapped = ["attention_mask", "token_type_ids", "input_ids"];
        assert_eq!(inputs(&swapped).unwrap(), swapped);
        assert_eq!(inputs(&["input_ids"]).unwrap(), ["input_ids"]);

        for (names, missing) in [
            (&["input_ids", "position_ids"][..], "'position_ids'"),
            (&["attention_mask"], "'input_ids'"),
        ] {
            let error = inputs(names).unwrap_err();
            assert!(matches!(error, Error::InvalidValue(_)), "{error:?}");
            assert!(error.to_string().contains(missing), "{error}");
        }
    }

    /// Real sessions over the tiny models of `tests/fixtures/embedding/write_models.py`, whose
    /// numbers can be worked out by hand: a token is a row of a table.
    ///
    /// | `[PAD]` | `[UNK]` | `[CLS]` | `[SEP]` | hello | Amsterdam |
    /// | --- | --- | --- | --- | --- | --- |
    /// | 100, 100 | 0, 0 | 1, 0 | 0, 2 | 2, 4 | 5, 2 |
    ///
    /// Their tokenizer cuts a text at 6 tokens and pads to 8.
    mod with_onnx_runtime {
        use super::*;

        fn load(
            model: &str,
            options: EmbeddingOptions,
            max_tokens: Option<usize>,
        ) -> Result<OnnxEmbeddingModel> {
            let files = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/embedding");
            let model_path = files.join(format!("{model}.onnx"));
            let tokenizer = files.join("tokenizer.json");
            OnnxEmbeddingModel::load(
                model.to_string(),
                &model_path,
                &tokenizer,
                &options,
                max_tokens,
            )
        }

        fn assert_close(found: &[Vec<f32>], expected: &[[f32; 2]]) {
            assert_eq!(found.len(), expected.len(), "{found:?}");
            for (found, expected) in found.iter().zip(expected) {
                assert_eq!(found.len(), 2, "{found:?}");
                let near = found
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-5);
                assert!(near, "{found:?}, expected {expected:?}");
            }
        }

        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn token_vectors_become_the_vector_of_the_text() {
            let texts = ["hello", "hello Amsterdam"];
            let mean = EmbeddingOptions::new().with_pooling(Pooling::Mean);
            let model = load("per_token", mean.clone(), None).unwrap();
            assert_eq!(model.dimensions(), 2);
            // ([CLS] + hello + [SEP]) / 3, ([CLS] + hello + Amsterdam + [SEP]) / 4
            assert_close(&model.embed(&texts).unwrap(), &[[1.0, 2.0], [2.0, 2.0]]);

            let model = load("per_token", mean.with_normalize(true), None).unwrap();
            let (short, long) = (5f32.sqrt(), 8f32.sqrt());
            assert_close(
                &model.embed(&texts).unwrap(),
                &[[1.0 / short, 2.0 / short], [2.0 / long, 2.0 / long]],
            );

            let cls = EmbeddingOptions::new().with_pooling(Pooling::Cls);
            let model = load("per_token", cls, None).unwrap();
            assert_close(&model.embed(&texts).unwrap(), &[[1.0, 0.0], [1.0, 0.0]]);
        }

        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn token_vectors_without_a_pooling_are_refused_at_load() {
            let error = load("per_token", EmbeddingOptions::new(), None).unwrap_err();
            assert!(matches!(error, Error::InvalidValue(_)), "{error:?}");
            assert!(error.to_string().contains("'mean' or 'cls'"), "{error}");
        }

        /// The sum over the tokens: without `[CLS]` and `[SEP]` it is 2, 4.
        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn a_model_that_pools_itself_gets_the_special_tokens() {
            let model = load("pooled", EmbeddingOptions::new(), None).unwrap();
            assert_close(&model.embed(&["hello"]).unwrap(), &[[3.0, 6.0]]);
        }

        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn an_input_grafeo_does_not_give_is_refused_at_load() {
            let mean = EmbeddingOptions::new().with_pooling(Pooling::Mean);
            let error = load("positions", mean, None).unwrap_err();
            assert!(matches!(error, Error::InvalidValue(_)), "{error:?}");
            assert!(error.to_string().contains("'position_ids'"), "{error}");
        }

        /// A text alone, beside a longer one, and in batches of one (or of zero, which counts as
        /// one) gives one vector, also from a model that takes no mask and would sum the padding.
        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn the_batch_does_not_change_a_vector() {
            for name in ["per_token", "pooled", "unmasked"] {
                let mean = EmbeddingOptions::new().with_pooling(Pooling::Mean);
                let mut model = load(name, mean, None).unwrap();
                let alone = model.embed(&["hello"]).unwrap();
                let texts = ["hello", "Amsterdam hello Amsterdam"];
                let beside = model.embed(&texts).unwrap();
                assert_close(&beside[..1], &[[alone[0][0], alone[0][1]]]);
                let expected = [[beside[0][0], beside[0][1]], [beside[1][0], beside[1][1]]];
                for size in [1, 0] {
                    model = model.with_batch_size(size);
                    assert_close(&model.embed(&texts).unwrap(), &expected);
                }
            }
        }

        /// Cut at the limit with the special tokens kept: of the file, or of a preset.
        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn a_longer_text_is_cut() {
            let long = "hello ".repeat(20);
            // [CLS] + n times hello + [SEP]
            for (limit, expected) in [(None, [9.0, 18.0]), (Some(4), [5.0, 10.0])] {
                let model = load("pooled", EmbeddingOptions::new(), limit).unwrap();
                assert_close(&model.embed(&[&long]).unwrap(), &[expected]);
            }
        }

        #[test]
        #[ignore = "needs ONNX Runtime, see ORT_DYLIB_PATH"]
        fn an_empty_text_is_its_special_tokens_and_no_text_is_no_vector() {
            let model = load("pooled", EmbeddingOptions::new(), None).unwrap();
            assert_close(&model.embed(&[""]).unwrap(), &[[1.0, 2.0]]);
            assert_eq!(model.embed(&[]).unwrap(), Vec::<Vec<f32>>::new());
        }
    }
}
