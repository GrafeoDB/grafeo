//! The words `inf`, `infinity` and `nan`, in any case: each is a
//! floating-point number, unless a variable in scope has that name.

/// The number `word` stands for, if it is one of the words.
fn number(word: &str) -> Option<f64> {
    if word.eq_ignore_ascii_case("inf") || word.eq_ignore_ascii_case("infinity") {
        Some(f64::INFINITY)
    } else if word.eq_ignore_ascii_case("nan") {
        Some(f64::NAN)
    } else {
        None
    }
}

/// The variables a parser has read so far whose names are such words, by
/// which it tells `RETURN inf` after `MATCH (inf)` from the number.
#[derive(Default)]
pub(crate) struct FloatWords {
    bound: Vec<String>,
}

impl FloatWords {
    /// Notes that a clause binds a variable called `name`.
    pub(crate) fn bind(&mut self, name: &str) {
        if self.read(name).is_some() {
            self.bound.push(name.to_string());
        }
    }

    /// The number `word` is where it stands in an expression: `None` for a
    /// variable's name, and for every other word.
    pub(crate) fn read(&self, word: &str) -> Option<f64> {
        number(word).filter(|_| !self.bound.iter().any(|name| name == word))
    }

    /// Where a scope starts, for [`leave`](Self::leave).
    pub(crate) fn enter(&self) -> usize {
        self.bound.len()
    }

    /// Forgets the variables bound since `scope` started.
    pub(crate) fn leave(&mut self, scope: usize) {
        self.bound.truncate(scope);
    }
}
