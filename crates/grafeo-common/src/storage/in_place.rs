//! Decoding bincode from a slice with every string and byte buffer read in
//! place.
//!
//! bincode's serde path reads a `String` or a byte buffer by allocating the
//! length its prefix claims before it reads the bytes, so a damaged or crafted
//! prefix asks for any amount of memory, and an allocation that fails aborts
//! the process. Read through `deserialize_str` and `deserialize_bytes`
//! instead, it borrows the bytes from the slice, refusing a length past the
//! bytes present, and the visitor copies only what is there. Sequences and
//! maps already take serde's cautious size hint. [`decode_in_place`] decodes
//! with every `deserialize_string` and `deserialize_byte_buf` at every depth
//! so redirected, so its allocations are bounded by a constant multiple of
//! the input, whatever its prefixes claim.
//!
//! A type decoded this way takes a string through `visit_str` or
//! `visit_borrowed_str` and a byte buffer through `visit_bytes` or
//! `visit_borrowed_bytes`, as serde's `String` and byte buffers do: a visitor
//! with only `visit_string` or `visit_byte_buf` fails with an invalid type
//! (serde's default `visit_str`), since the owned calls never reach it.

use std::fmt;

use serde::de::{
    DeserializeOwned, DeserializeSeed, Deserializer, EnumAccess, MapAccess, SeqAccess,
    VariantAccess, Visitor,
};

/// Decodes a `T` from `data` with `config`, as `bincode::serde::decode_from_slice`
/// does, returning the value and the bytes read, with every string and byte
/// buffer read in place (see the module documentation).
///
/// # Errors
///
/// The bincode error of data that does not decode as a `T`, a length past the
/// bytes present among them.
pub fn decode_in_place<T: DeserializeOwned, C: bincode::config::Config>(
    data: &[u8],
    config: C,
) -> Result<(T, usize), bincode::error::DecodeError> {
    struct Owned<T>(T);
    impl<'de, T: DeserializeOwned> serde::Deserialize<'de> for Owned<T> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            T::deserialize(InPlace(deserializer)).map(Owned)
        }
    }
    let (Owned(value), read) =
        bincode::serde::borrow_decode_from_slice::<Owned<T>, C>(data, config)?;
    Ok((value, read))
}

/// A deserializer that reads strings and byte buffers in place and wraps
/// everything it hands on, so every depth does.
struct InPlace<D>(D);

/// A visitor that wraps what it is handed: the deserializer of an option or
/// a newtype, and the access of a sequence, a map or an enum.
struct Wrapped<V>(V);

macro_rules! forward_deserialize {
    ($($method:ident($($arg:ident: $type:ty),*);)*) => {
        $(
            fn $method<V: Visitor<'de>>(self, $($arg: $type,)* visitor: V) -> Result<V::Value, D::Error> {
                self.0.$method($($arg,)* Wrapped(visitor))
            }
        )*
    };
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for InPlace<D> {
    type Error = D::Error;

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_str(Wrapped(visitor))
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_bytes(Wrapped(visitor))
    }

    forward_deserialize! {
        deserialize_any();
        deserialize_bool();
        deserialize_i8();
        deserialize_i16();
        deserialize_i32();
        deserialize_i64();
        deserialize_i128();
        deserialize_u8();
        deserialize_u16();
        deserialize_u32();
        deserialize_u64();
        deserialize_u128();
        deserialize_f32();
        deserialize_f64();
        deserialize_char();
        deserialize_str();
        deserialize_bytes();
        deserialize_option();
        deserialize_unit();
        deserialize_unit_struct(name: &'static str);
        deserialize_newtype_struct(name: &'static str);
        deserialize_seq();
        deserialize_tuple(len: usize);
        deserialize_tuple_struct(name: &'static str, len: usize);
        deserialize_map();
        deserialize_struct(name: &'static str, fields: &'static [&'static str]);
        deserialize_enum(name: &'static str, variants: &'static [&'static str]);
        deserialize_identifier();
        deserialize_ignored_any();
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! forward_visit {
    ($($method:ident($type:ty);)*) => {
        $(
            fn $method<E: serde::de::Error>(self, value: $type) -> Result<V::Value, E> {
                self.0.$method(value)
            }
        )*
    };
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Wrapped<V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.expecting(formatter)
    }

    forward_visit! {
        visit_bool(bool);
        visit_i8(i8);
        visit_i16(i16);
        visit_i32(i32);
        visit_i64(i64);
        visit_i128(i128);
        visit_u8(u8);
        visit_u16(u16);
        visit_u32(u32);
        visit_u64(u64);
        visit_u128(u128);
        visit_f32(f32);
        visit_f64(f64);
        visit_char(char);
        visit_str(&str);
        visit_borrowed_str(&'de str);
        visit_string(String);
        visit_bytes(&[u8]);
        visit_borrowed_bytes(&'de [u8]);
        visit_byte_buf(Vec<u8>);
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<V::Value, E> {
        self.0.visit_none()
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<V::Value, E> {
        self.0.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<V::Value, D::Error> {
        self.0.visit_some(InPlace(deserializer))
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<V::Value, D::Error> {
        self.0.visit_newtype_struct(InPlace(deserializer))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, access: A) -> Result<V::Value, A::Error> {
        self.0.visit_seq(Wrapped(access))
    }

    fn visit_map<A: MapAccess<'de>>(self, access: A) -> Result<V::Value, A::Error> {
        self.0.visit_map(Wrapped(access))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, access: A) -> Result<V::Value, A::Error> {
        self.0.visit_enum(Wrapped(access))
    }
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for Wrapped<S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<S::Value, D::Error> {
        self.0.deserialize(InPlace(deserializer))
    }
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Wrapped<A> {
    type Error = A::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, A::Error> {
        self.0.next_element_seed(Wrapped(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for Wrapped<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.0.next_key_seed(Wrapped(seed))
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        self.0.next_value_seed(Wrapped(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for Wrapped<A> {
    type Error = A::Error;
    type Variant = Wrapped<A::Variant>;

    fn variant_seed<S: DeserializeSeed<'de>>(
        self,
        seed: S,
    ) -> Result<(S::Value, Self::Variant), A::Error> {
        let (value, variant) = self.0.variant_seed(Wrapped(seed))?;
        Ok((value, Wrapped(variant)))
    }
}

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Wrapped<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<S: DeserializeSeed<'de>>(self, seed: S) -> Result<S::Value, A::Error> {
        self.0.newtype_variant_seed(Wrapped(seed))
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, Wrapped(visitor))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        self.0.struct_variant(fields, Wrapped(visitor))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use serde::{Deserialize, Serialize};

    use super::*;

    fn encode<T: Serialize>(value: &T) -> Vec<u8> {
        bincode::serde::encode_to_vec(value, bincode::config::standard()).unwrap()
    }

    /// A length of 2^60, which no allocation can meet: decoding it as an
    /// allocation aborts the process, so a test that returns at all shows it
    /// was not allocated.
    fn huge() -> Vec<u8> {
        encode(&(1_u64 << 60))
    }

    /// `bytes` with the length prefix of the one string `text` encodes to
    /// replaced by [`huge`]; the string's bytes stay, far fewer than claimed.
    fn claiming_too_much(bytes: &[u8], text: &str) -> Vec<u8> {
        let encoded = encode(&text);
        let at = bytes
            .windows(encoded.len())
            .position(|window| window == encoded)
            .unwrap_or_else(|| panic!("{text:?} is not in the bytes"));
        assert_eq!(
            bytes
                .windows(encoded.len())
                .filter(|window| *window == encoded)
                .count(),
            1,
            "{text:?} is in the bytes once"
        );
        let prefix = encoded.len() - text.len();
        [&bytes[..at], &huge()[..], &bytes[at + prefix..]].concat()
    }

    /// What the adapter relies on: bincode's `deserialize_str` and
    /// `deserialize_bytes` refuse a length past the bytes present before
    /// they allocate it (a bincode release that allocates there fails this
    /// test, not an import).
    #[test]
    fn bincode_refuses_a_borrowed_length_past_the_bytes_present() {
        let data = [&huge()[..], b"Pied Piper"].concat();
        let read = |data: &[u8]| {
            let mut decoder = bincode::serde::BorrowedSerdeDecoder::from_slice(
                data,
                bincode::config::standard(),
                (),
            );
            <&str>::deserialize(decoder.as_deserializer()).map(str::len)
        };
        assert!(matches!(
            read(&data),
            Err(bincode::error::DecodeError::UnexpectedEnd { .. })
        ));
        let bytes = |data: &[u8]| {
            let mut decoder = bincode::serde::BorrowedSerdeDecoder::from_slice(
                data,
                bincode::config::standard(),
                (),
            );
            <&[u8]>::deserialize(decoder.as_deserializer()).map(<[u8]>::len)
        };
        assert!(matches!(
            bytes(&data),
            Err(bincode::error::DecodeError::UnexpectedEnd { .. })
        ));
    }

    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    struct Name(String);

    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    enum Kind {
        Unit,
        Newtype(String),
        Tuple(u8, String),
        Struct { id: u64, name: String },
    }

    /// A string at every depth the adapter wraps: a field, a newtype, an
    /// option, a sequence, a tuple, a map key and value, each kind of enum
    /// variant, and a byte buffer.
    #[derive(Serialize, Deserialize, PartialEq, Debug)]
    struct Nest {
        field: String,
        newtype: Name,
        option: Option<String>,
        list: Vec<String>,
        pair: (u32, String),
        keys: BTreeMap<String, u64>,
        values: HashMap<u8, String>,
        kinds: Vec<Kind>,
        #[serde(with = "serde_bytes_buf")]
        buffer: Vec<u8>,
        signed: (i8, i16, i32, i64, i128),
        unsigned: (u8, u16, u32, u128),
        other: (f32, f64, char, bool),
        unit: (),
    }

    /// A byte buffer that goes through `deserialize_byte_buf`, as a
    /// `serde_bytes` field does.
    mod serde_bytes_buf {
        use serde::de::{Deserializer, Visitor};
        use serde::ser::Serializer;

        pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(bytes)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec<u8>, D::Error> {
            struct Buffer;
            impl Visitor<'_> for Buffer {
                type Value = Vec<u8>;
                fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    formatter.write_str("bytes")
                }
                fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Vec<u8>, E> {
                    Ok(bytes.to_vec())
                }
                fn visit_byte_buf<E: serde::de::Error>(self, bytes: Vec<u8>) -> Result<Vec<u8>, E> {
                    Ok(bytes)
                }
            }
            deserializer.deserialize_byte_buf(Buffer)
        }
    }

    fn nest() -> Nest {
        Nest {
            field: "Hooli".to_string(),
            newtype: Name("Aviato".to_string()),
            option: Some("Raviga".to_string()),
            list: vec!["Richard".to_string(), "Dinesh".to_string()],
            pair: (7, "Gilfoyle".to_string()),
            keys: BTreeMap::from([("Jared".to_string(), 1)]),
            values: HashMap::from([(2, "Monica".to_string())]),
            kinds: vec![
                Kind::Unit,
                Kind::Newtype("Erlich".to_string()),
                Kind::Tuple(3, "Bighead".to_string()),
                Kind::Struct {
                    id: 4,
                    name: "Gavin".to_string(),
                },
            ],
            buffer: b"middle-out".to_vec(),
            signed: (-1, -2, -3, -4, -5),
            unsigned: (6, 7, 8, 9),
            other: (1.5, 2.5, 'P', true),
            unit: (),
        }
    }

    /// The adapter decodes what bincode decodes, at every depth, and reads as
    /// many bytes, leaving what follows the value.
    #[test]
    fn it_decodes_as_bincode_does() {
        let config = bincode::config::standard();
        let mut bytes = encode(&nest());
        let len = bytes.len();
        bytes.extend_from_slice(b"Hooli");
        let plain: (Nest, usize) = bincode::serde::decode_from_slice(&bytes, config).unwrap();
        assert_eq!(decode_in_place::<Nest, _>(&bytes, config).unwrap(), plain);
        assert_eq!(plain, (nest(), len));
    }

    /// A string claiming more than the bytes present is refused at every
    /// depth, and so is the byte buffer, without the allocation.
    #[test]
    fn a_length_past_the_bytes_present_is_refused_at_every_depth() {
        let bytes = encode(&nest());
        for text in [
            "Hooli",
            "Aviato",
            "Raviga",
            "Dinesh",
            "Gilfoyle",
            "Jared",
            "Monica",
            "Erlich",
            "Bighead",
            "Gavin",
            "middle-out",
        ] {
            let crafted = claiming_too_much(&bytes, text);
            assert!(
                matches!(
                    decode_in_place::<Nest, _>(&crafted, bincode::config::standard()),
                    Err(bincode::error::DecodeError::UnexpectedEnd { .. })
                ),
                "{text}"
            );
        }
    }

    /// Data cut short at any byte is refused.
    #[test]
    fn truncated_data_is_refused() {
        let bytes = encode(&nest());
        for end in 0..bytes.len() {
            assert!(
                decode_in_place::<Nest, _>(&bytes[..end], bincode::config::standard()).is_err(),
                "{end}"
            );
        }
    }
}
