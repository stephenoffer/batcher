//! ROS message definitions, compiled to the column layout they decode into.
//!
//! A log carries each message type's definition as text: the type's own `.msg` file, then
//! every type it uses, separated by a line of `=` and introduced by `MSG: package/Name`.
//! This module parses that text once and resolves it into a [`Shape`] tree with no names
//! left to look up, so decoding a message is a walk over the tree.

use std::collections::HashMap;

use super::RoboticsError;

/// Nesting past this is a definition that refers to itself, which ROS forbids.
const MAX_DEPTH: usize = 32;

/// Fields one message may resolve to, counting a type again each place it is used. Without a
/// limit a few hundred bytes of text whose types each use the next one twice ask for more
/// memory than any machine has. Real messages have tens or hundreds.
const MAX_FIELDS: usize = 65_536;

/// A field's name and type are read again everywhere they are used, so their length needs a
/// limit too.
const MAX_NAME: usize = 255;

/// How the payload is laid out on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    /// ROS 2: a four-byte header, then values aligned to their own size.
    Cdr,
    /// ROS 1: little-endian values packed with no padding.
    Ros1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Prim {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

/// One value's layout, with every type name already resolved.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Shape {
    Prim(Prim),
    Str,
    /// `builtin_interfaces/Time`, or ROS 1 `time`. `signed` is whether seconds are `int32`.
    Time {
        signed: bool,
    },
    /// Seconds and nanoseconds, kept as a count of nanoseconds.
    Duration {
        signed_nanos: bool,
    },
    /// A run of single bytes: an image, a point cloud, a compressed frame.
    Bytes {
        fixed: Option<usize>,
    },
    Seq(Box<Shape>),
    Fixed(Box<Shape>, usize),
    Struct(Vec<(String, Shape)>),
    /// A type with no fields. It has no value to publish, and still occupies a byte in CDR.
    Empty,
}

impl Shape {
    /// Whether this holds no value at all: a type with no fields, or one made only of those.
    pub(super) fn is_void(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Struct(fields) => fields.iter().all(|(_, s)| s.is_void()),
            _ => false,
        }
    }
}

struct Raw {
    ty: String,
    name: String,
}

/// Compile `text`, the definition of `root`, into the layout of its fields.
pub(super) fn compile(root: &str, text: &str, wire: Wire) -> Result<Shape, RoboticsError> {
    // Its package is joined to every field type that names none.
    if root.len() > MAX_NAME {
        let start: String = root.chars().take(40).collect();
        return Err(refuse(
            &start,
            format!("the message's name is longer than {MAX_NAME} characters"),
        ));
    }
    let mut defs: HashMap<String, Vec<Raw>> = HashMap::new();
    let mut current = short_name(root);
    defs.insert(current.clone(), Vec::new());
    for line in text.lines() {
        let line = strip_comment(line);
        if line.is_empty() || line.chars().all(|c| c == '=') {
            continue;
        }
        if let Some(name) = line.strip_prefix("MSG:") {
            current = short_name(name.trim());
            defs.entry(current.clone()).or_default();
            continue;
        }
        if let Some(raw) = parse_field(line) {
            defs.entry(current.clone()).or_default().push(raw);
        }
    }
    resolve_message(&short_name(root), &defs, wire, 0, &mut 0)
}

/// `geometry_msgs/msg/Pose` and `geometry_msgs/Pose` name the same type.
fn short_name(name: &str) -> String {
    let mut parts = name.split('/');
    match (parts.next(), parts.next_back()) {
        (Some(package), Some(ty)) => format!("{package}/{ty}"),
        _ => name.to_string(),
    }
}

/// Drop a trailing comment. A `#` inside a quoted default is not one.
fn strip_comment(line: &str) -> &str {
    let mut quote = None;
    for (i, c) in line.char_indices() {
        match (quote, c) {
            (None, '#') => return line[..i].trim(),
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), _) if q == c => quote = None,
            _ => {}
        }
    }
    // An unbalanced quote means the quoting was prose, as in a ROS 1 string constant.
    match (quote, line.find('#')) {
        (Some(_), Some(i)) => line[..i].trim(),
        _ => line.trim(),
    }
}

/// `type name [default]`, or `None` for a constant (`type NAME=value`), which is not sent.
fn parse_field(line: &str) -> Option<Raw> {
    let (ty, rest) = line.split_once(char::is_whitespace)?;
    let rest = rest.trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    let (name, after) = rest.split_at(end);
    if name.is_empty() || after.trim_start().starts_with('=') {
        return None;
    }
    Some(Raw {
        ty: ty.to_string(),
        name: name.to_string(),
    })
}

fn refuse(ty: &str, reason: impl Into<String>) -> RoboticsError {
    RoboticsError::Definition {
        ty: ty.to_string(),
        reason: reason.into(),
    }
}

fn resolve_message(
    name: &str,
    defs: &HashMap<String, Vec<Raw>>,
    wire: Wire,
    depth: usize,
    used: &mut usize,
) -> Result<Shape, RoboticsError> {
    if depth > MAX_DEPTH {
        return Err(refuse(name, "the definition nests without end"));
    }
    match name {
        "builtin_interfaces/Time" => return Ok(Shape::Time { signed: true }),
        "builtin_interfaces/Duration" => {
            return Ok(Shape::Duration {
                signed_nanos: false,
            })
        }
        _ => {}
    }
    let fields = defs
        .get(name)
        .ok_or_else(|| refuse(name, "its definition is not in the log"))?;
    if fields.is_empty() {
        return Ok(Shape::Empty);
    }
    *used += fields.len();
    if *used > MAX_FIELDS {
        return Err(refuse(
            name,
            format!("the message has more than {MAX_FIELDS} fields"),
        ));
    }
    if fields
        .iter()
        .any(|f| f.name.len().max(f.ty.len()) > MAX_NAME)
    {
        return Err(refuse(
            name,
            format!("a field's name or type is longer than {MAX_NAME} characters"),
        ));
    }
    let package = name.split('/').next().unwrap_or_default();
    let mut fields = fields
        .iter()
        .map(|f| {
            Ok((
                f.name.clone(),
                resolve_type(&f.ty, package, defs, wire, depth, used)?,
            ))
        })
        .collect::<Result<Vec<_>, RoboticsError>>()?;
    if wire == Wire::Ros1 {
        // ROS 1 sends nothing for these, so there is nothing to visit for each message.
        fields.retain(|(_, s)| !s.is_void());
        if fields.is_empty() {
            return Ok(Shape::Empty);
        }
    }
    Ok(Shape::Struct(fields))
}

fn resolve_type(
    ty: &str,
    package: &str,
    defs: &HashMap<String, Vec<Raw>>,
    wire: Wire,
    depth: usize,
    used: &mut usize,
) -> Result<Shape, RoboticsError> {
    if let Some((element, bound)) = ty.strip_suffix(']').and_then(|t| t.rsplit_once('[')) {
        if element.ends_with(']') {
            return Err(refuse(ty, "ROS has no arrays of arrays"));
        }
        // `T[]` and the bounded `T[<=N]` are both length-prefixed; only `T[N]` is not.
        let fixed = if bound.is_empty() || bound.starts_with("<=") {
            None
        } else {
            let n = bound
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0 && i32::try_from(n).is_ok());
            Some(n.ok_or_else(|| refuse(ty, "the array length is not a positive number"))?)
        };
        let inner = resolve_type(element, package, defs, wire, depth, used)?;
        return match (inner, fixed) {
            (Shape::Prim(Prim::U8), fixed) => Ok(Shape::Bytes { fixed }),
            (inner, _) if inner.is_void() => Err(refuse(ty, "an array of a type with no fields")),
            (inner, Some(n)) => Ok(Shape::Fixed(Box::new(inner), n)),
            (inner, None) => Ok(Shape::Seq(Box::new(inner))),
        };
    }
    // `string<=N` bounds the length and does not change the encoding.
    let base = ty.split("<=").next().unwrap_or(ty);
    let prim = match base {
        "bool" => Prim::Bool,
        // ROS 1 documents `byte` as an alias of `int8` and `char` of `uint8`. ROS 2 made
        // both unsigned.
        "byte" if wire == Wire::Ros1 => Prim::I8,
        "uint8" | "char" | "byte" => Prim::U8,
        "int8" => Prim::I8,
        "int16" => Prim::I16,
        "uint16" => Prim::U16,
        "int32" => Prim::I32,
        "uint32" => Prim::U32,
        "int64" => Prim::I64,
        "uint64" => Prim::U64,
        "float32" => Prim::F32,
        "float64" => Prim::F64,
        "string" => return Ok(Shape::Str),
        "wstring" => return Err(refuse(ty, "wide strings are not supported")),
        "time" if wire == Wire::Ros1 => return Ok(Shape::Time { signed: false }),
        "duration" if wire == Wire::Ros1 => return Ok(Shape::Duration { signed_nanos: true }),
        // ROS 1 lets the one universal type go unqualified.
        "Header" if wire == Wire::Ros1 => {
            return resolve_message("std_msgs/Header", defs, wire, depth + 1, used)
        }
        named if named.contains('/') => {
            return resolve_message(&short_name(named), defs, wire, depth + 1, used)
        }
        named => {
            return resolve_message(&format!("{package}/{named}"), defs, wire, depth + 1, used)
        }
    };
    Ok(Shape::Prim(prim))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(s: Shape) -> Vec<(String, Shape)> {
        match s {
            Shape::Struct(f) => f,
            other => panic!("expected a struct, got {other:?}"),
        }
    }

    #[test]
    fn constants_comments_and_defaults_are_not_fields() {
        let text = "# a comment\nuint8 POINT=1\nstring TAG = \"a # b\"\nint32 x 5  # trailing\n\
                    string label \"a # b\"\nfloat64[<=3] lim\nstring<=8 s\n";
        let got = fields(compile("p/msg/T", text, Wire::Cdr).unwrap());
        let names: Vec<_> = got.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["x", "label", "lim", "s"]);
        assert_eq!(got[2].1, Shape::Seq(Box::new(Shape::Prim(Prim::F64))));
    }

    #[test]
    fn a_nested_type_resolves_in_its_own_package() {
        let text =
            "Point p\nb/Box[2] boxes\n====\nMSG: a/Point\nfloat64 x\n====\nMSG: b/Box\nSize s\n\
                    ====\nMSG: b/Size\nfloat32 w\n";
        let got = fields(compile("a/T", text, Wire::Cdr).unwrap());
        assert!(matches!(&got[1].1, Shape::Fixed(inner, 2) if matches!(**inner, Shape::Struct(_))));
    }

    #[test]
    fn a_missing_a_recursive_and_a_wide_type_are_refused() {
        for text in [
            "Gone g\n",
            "T t\n",
            "wstring w\n",
            "int32[0] z\n",
            "int8[][] n\n",
        ] {
            assert!(
                compile("a/T", text, Wire::Cdr).is_err(),
                "{text:?} compiled"
            );
        }
    }

    /// Each case is a small text that would otherwise take the process down with it.
    #[test]
    fn a_hostile_definition_is_refused_rather_than_expanded() {
        let brackets = format!("int8{} x\n", "[]".repeat(200_000));
        assert!(compile("a/T", &brackets, Wire::Cdr).is_err());

        let mut doubling = String::from("L0 a\nL0 b\n");
        for i in 0..30 {
            doubling += &format!("====\nMSG: a/L{i}\nL{0} a\nL{0} b\n", i + 1);
        }
        doubling += "====\nMSG: a/L30\nint8 x\n";
        assert!(compile("a/T", &doubling, Wire::Cdr).is_err());

        let long = "n".repeat(1 << 20);
        assert!(compile(&format!("{long}/T"), "int8 x\n", Wire::Cdr).is_err());
        for field in [format!("int8 {long}"), format!("{long} x")] {
            let text = format!(
                "{}====\nMSG: a/B\n{field}\n====\nMSG: a/{long}\nint8 x\n",
                "B a\n".repeat(32_000)
            );
            let refused = compile("a/T", &text, Wire::Cdr).unwrap_err().to_string();
            assert!(refused.contains("longer than"), "{refused}");
        }
    }

    #[test]
    fn an_array_of_a_type_that_holds_nothing_is_refused() {
        let text = "W[1000000000] w\n====\nMSG: a/W\nE e\n====\nMSG: a/E\n";
        assert!(compile("a/T", text, Wire::Ros1).is_err());
    }
}
