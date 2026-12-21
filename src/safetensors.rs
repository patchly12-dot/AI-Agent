use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::NeuralError;

const MAX_FILE_SIZE: u64 = 256 * 1024 * 1024;
const MAX_HEADER_SIZE: usize = 16 * 1024 * 1024;

type Metadata = BTreeMap<String, String>;
type TensorMap = BTreeMap<String, TensorData>;
type DescriptorMap = BTreeMap<String, Descriptor>;

pub(crate) struct TensorData {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

pub(crate) fn write(
    path: &Path,
    metadata: &[(&str, String)],
    tensors: &[(&str, Vec<usize>, &[f32])],
) -> Result<(), NeuralError> {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (index, (name, shape, values)) in tensors.iter().enumerate() {
        let expected = shape
            .iter()
            .try_fold(1usize, |count, dimension| count.checked_mul(*dimension));
        if expected != Some(values.len()) {
            return Err(invalid("tensor shape does not match its values"));
        }
        let byte_len = values
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| invalid("tensor byte length overflow"))?;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| invalid("tensor data offset overflow"))?;
        if index != 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "{}:{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_string(name),
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            offset,
            end
        ));
        offset = end;
    }

    if !metadata.is_empty() {
        if !tensors.is_empty() {
            header.push(',');
        }
        header.push_str("\"__metadata__\":{");
        for (index, (key, value)) in metadata.iter().enumerate() {
            if index != 0 {
                header.push(',');
            }
            header.push_str(&json_string(key));
            header.push(':');
            header.push_str(&json_string(value));
        }
        header.push('}');
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let header_len =
        u64::try_from(header.len()).map_err(|_| invalid("SafeTensors header is too large"))?;

    let mut file = fs::File::create(path).map_err(io_error)?;
    file.write_all(&header_len.to_le_bytes())
        .map_err(io_error)?;
    file.write_all(header.as_bytes()).map_err(io_error)?;
    for (_, _, values) in tensors {
        for value in *values {
            file.write_all(&value.to_le_bytes()).map_err(io_error)?;
        }
    }
    file.flush().map_err(io_error)
}

pub(crate) fn read(path: &Path) -> Result<(TensorMap, Metadata), NeuralError> {
    let metadata = fs::metadata(path).map_err(io_error)?;
    if metadata.len() > MAX_FILE_SIZE {
        return Err(invalid("SafeTensors file exceeds the 256 MiB safety limit"));
    }
    let bytes = fs::read(path).map_err(io_error)?;
    if bytes.len() as u64 > MAX_FILE_SIZE {
        return Err(invalid("SafeTensors file exceeds the 256 MiB safety limit"));
    }
    if bytes.len() < 8 {
        return Err(invalid(
            "SafeTensors file is truncated before its header length",
        ));
    }
    let header_len = usize::try_from(u64::from_le_bytes(
        bytes[..8]
            .try_into()
            .map_err(|_| invalid("SafeTensors header length is invalid"))?,
    ))
    .map_err(|_| invalid("SafeTensors header length is too large"))?;
    if header_len == 0 || header_len > MAX_HEADER_SIZE {
        return Err(invalid(
            "SafeTensors header length is outside supported limits",
        ));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| invalid("SafeTensors header offset overflow"))?;
    let header_bytes = bytes
        .get(8..data_start)
        .ok_or_else(|| invalid("SafeTensors header is truncated"))?;
    let header = std::str::from_utf8(header_bytes)
        .map_err(|_| invalid("SafeTensors header is not valid UTF-8"))?;
    let (descriptors, metadata) = HeaderParser::new(header).parse()?;

    let mut tensors = BTreeMap::new();
    let mut ranges = Vec::new();
    for (name, descriptor) in descriptors {
        if descriptor.dtype != "F32" {
            return Err(invalid("only F32 SafeTensors are supported by this model"));
        }
        let element_count = descriptor
            .shape
            .iter()
            .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
            .ok_or_else(|| invalid("tensor shape overflows"))?;
        let expected_len = element_count
            .checked_mul(4)
            .ok_or_else(|| invalid("tensor byte length overflows"))?;
        let (start, end) = descriptor.offsets;
        if end < start || end - start != expected_len {
            return Err(invalid("tensor offsets do not match its shape and dtype"));
        }
        let absolute_start = data_start
            .checked_add(start)
            .ok_or_else(|| invalid("tensor offset overflows"))?;
        let absolute_end = data_start
            .checked_add(end)
            .ok_or_else(|| invalid("tensor offset overflows"))?;
        let data = bytes
            .get(absolute_start..absolute_end)
            .ok_or_else(|| invalid("tensor data is truncated"))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(element_count)
            .map_err(|_| NeuralError::AllocationFailed)?;
        for chunk in data.chunks_exact(4) {
            let value = f32::from_le_bytes(
                chunk
                    .try_into()
                    .map_err(|_| invalid("tensor value is truncated"))?,
            );
            if !value.is_finite() {
                return Err(invalid("tensor contains a non-finite value"));
            }
            values.push(value);
        }
        ranges.push((start, end));
        if tensors
            .insert(
                name,
                TensorData {
                    shape: descriptor.shape,
                    values,
                },
            )
            .is_some()
        {
            return Err(invalid(
                "SafeTensors header contains duplicate tensor names",
            ));
        }
    }
    ranges.sort_unstable();
    if ranges.first().is_some_and(|(start, _)| *start != 0) {
        return Err(invalid(
            "SafeTensors tensor data has an unexpected leading gap",
        ));
    }
    for pair in ranges.windows(2) {
        if pair[0].1 != pair[1].0 {
            return Err(invalid(
                "SafeTensors tensor data ranges overlap or contain gaps",
            ));
        }
    }
    let data_len = bytes.len() - data_start;
    if ranges.last().is_some_and(|(_, end)| *end != data_len) || ranges.is_empty() && data_len != 0
    {
        return Err(invalid(
            "SafeTensors file has unexpected trailing tensor data",
        ));
    }
    Ok((tensors, metadata))
}

fn json_string(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if character.is_control() => {
                output.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => output.push(character),
        }
    }
    output.push('"');
    output
}

struct Descriptor {
    dtype: String,
    shape: Vec<usize>,
    offsets: (usize, usize),
}

struct HeaderParser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> HeaderParser<'a> {
    fn new(header: &'a str) -> Self {
        Self {
            bytes: header.as_bytes(),
            position: 0,
        }
    }

    fn parse(mut self) -> Result<(DescriptorMap, Metadata), NeuralError> {
        let mut descriptors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut metadata_seen = false;
        self.expect(b'{')?;
        if self.consume(b'}') {
            self.finish()?;
            return Ok((descriptors, metadata));
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            if key == "__metadata__" {
                if metadata_seen {
                    return Err(invalid("SafeTensors header contains duplicate metadata"));
                }
                metadata_seen = true;
                self.parse_metadata(&mut metadata)?;
            } else {
                let descriptor = self.parse_descriptor()?;
                if descriptors.insert(key, descriptor).is_some() {
                    return Err(invalid("SafeTensors header contains duplicate keys"));
                }
            }
            if self.consume(b'}') {
                break;
            }
            self.expect(b',')?;
        }
        self.finish()?;
        Ok((descriptors, metadata))
    }

    fn parse_metadata(&mut self, metadata: &mut Metadata) -> Result<(), NeuralError> {
        self.expect(b'{')?;
        if self.consume(b'}') {
            return Ok(());
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            let value = self.string()?;
            if metadata.insert(key, value).is_some() {
                return Err(invalid("SafeTensors metadata contains duplicate keys"));
            }
            if self.consume(b'}') {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }

    fn parse_descriptor(&mut self) -> Result<Descriptor, NeuralError> {
        let mut dtype = None;
        let mut shape = None;
        let mut offsets = None;
        self.expect(b'{')?;
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            match key.as_str() {
                "dtype" => {
                    if dtype.replace(self.string()?).is_some() {
                        return Err(invalid("tensor descriptor has duplicate dtype"));
                    }
                }
                "shape" => {
                    if shape.replace(self.usize_array()?).is_some() {
                        return Err(invalid("tensor descriptor has duplicate shape"));
                    }
                }
                "data_offsets" => {
                    let values = self.usize_array()?;
                    if values.len() != 2 {
                        return Err(invalid("tensor data_offsets must contain two values"));
                    }
                    if offsets.replace((values[0], values[1])).is_some() {
                        return Err(invalid("tensor descriptor has duplicate data_offsets"));
                    }
                }
                _ => {
                    return Err(invalid(
                        "SafeTensors tensor descriptor has an unknown field",
                    ));
                }
            }
            if self.consume(b'}') {
                break;
            }
            self.expect(b',')?;
        }
        Ok(Descriptor {
            dtype: dtype.ok_or_else(|| invalid("tensor descriptor is missing dtype"))?,
            shape: shape.ok_or_else(|| invalid("tensor descriptor is missing shape"))?,
            offsets: offsets.ok_or_else(|| invalid("tensor descriptor is missing data_offsets"))?,
        })
    }

    fn usize_array(&mut self) -> Result<Vec<usize>, NeuralError> {
        let mut values = Vec::new();
        self.expect(b'[')?;
        if self.consume(b']') {
            return Ok(values);
        }
        loop {
            values.push(self.usize()?);
            if self.consume(b']') {
                return Ok(values);
            }
            self.expect(b',')?;
        }
    }

    fn usize(&mut self) -> Result<usize, NeuralError> {
        self.skip_whitespace();
        let start = self.position;
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1;
        }
        if start == self.position {
            return Err(invalid(
                "SafeTensors header expected a non-negative integer",
            ));
        }
        std::str::from_utf8(&self.bytes[start..self.position])
            .ok()
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| invalid("SafeTensors integer is out of range"))
    }

    fn string(&mut self) -> Result<String, NeuralError> {
        self.skip_whitespace();
        self.expect(b'"')?;
        let mut output = String::new();
        loop {
            let byte = *self
                .bytes
                .get(self.position)
                .ok_or_else(|| invalid("SafeTensors header contains an unterminated string"))?;
            self.position += 1;
            match byte {
                b'"' => return Ok(output),
                b'\\' => {
                    let escaped = *self.bytes.get(self.position).ok_or_else(|| {
                        invalid("SafeTensors header contains an incomplete escape")
                    })?;
                    self.position += 1;
                    match escaped {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{0008}'),
                        b'f' => output.push('\u{000c}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => {
                            let code = self.hex_quad()?;
                            let character = char::from_u32(code)
                                .ok_or_else(|| invalid("invalid unicode escape in header"))?;
                            output.push(character);
                        }
                        _ => return Err(invalid("SafeTensors header has an invalid escape")),
                    }
                }
                0..=0x1f => return Err(invalid("SafeTensors header contains a control byte")),
                byte if byte.is_ascii() => output.push(char::from(byte)),
                _ => {
                    let start = self.position - 1;
                    let remaining = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| invalid("SafeTensors header contains invalid UTF-8"))?;
                    let character = remaining
                        .chars()
                        .next()
                        .ok_or_else(|| invalid("SafeTensors header contains invalid UTF-8"))?;
                    self.position = start + character.len_utf8();
                    output.push(character);
                }
            }
        }
    }

    fn hex_quad(&mut self) -> Result<u32, NeuralError> {
        let end = self
            .position
            .checked_add(4)
            .ok_or_else(|| invalid("unicode escape offset overflow"))?;
        let digits = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| invalid("SafeTensors header has an incomplete unicode escape"))?;
        self.position = end;
        digits.iter().try_fold(0u32, |value, digit| {
            let nibble = match digit {
                b'0'..=b'9' => u32::from(digit - b'0'),
                b'a'..=b'f' => u32::from(digit - b'a' + 10),
                b'A'..=b'F' => u32::from(digit - b'A' + 10),
                _ => return Err(invalid("SafeTensors header has an invalid unicode escape")),
            };
            Ok((value << 4) | nibble)
        })
    }

    fn expect(&mut self, expected: u8) -> Result<(), NeuralError> {
        self.skip_whitespace();
        if self.consume(expected) {
            Ok(())
        } else {
            Err(invalid("SafeTensors header is malformed"))
        }
    }

    fn consume(&mut self, expected: u8) -> bool {
        self.skip_whitespace();
        if self.bytes.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn skip_whitespace(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position += 1;
        }
    }

    fn finish(&mut self) -> Result<(), NeuralError> {
        self.skip_whitespace();
        if self.position == self.bytes.len() {
            Ok(())
        } else {
            Err(invalid("SafeTensors header has trailing content"))
        }
    }
}

fn invalid(message: &str) -> NeuralError {
    NeuralError::InvalidModelFile(message.to_string())
}

fn io_error(error: std::io::Error) -> NeuralError {
    NeuralError::Io(error.to_string())
}
