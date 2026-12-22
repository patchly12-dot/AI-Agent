use std::collections::HashMap;

const MAX_CRITIC_ATTEMPTS: usize = 5;
const MAX_JSON_BYTES: usize = 1_048_576;
const MAX_JSON_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CampaignStatus {
    Profit,
    Loss,
    BreakEven,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CampaignMetrics {
    pub roas: f64,
    pub gross_profit: f64,
    /// Gross profit less ad spend; excludes all other operating costs, taxes, and fees.
    pub net_profit: f64,
    pub status: CampaignStatus,
}

/// Calculate campaign metrics from explicit monetary inputs and COGS percentage.
pub fn calculate_roas(
    ad_spend: f64,
    revenue: f64,
    cogs_percent: f64,
) -> Result<CampaignMetrics, VerificationError> {
    if !ad_spend.is_finite()
        || !revenue.is_finite()
        || !cogs_percent.is_finite()
        || ad_spend <= 0.0
        || revenue < 0.0
        || !(0.0..=100.0).contains(&cogs_percent)
    {
        return Err(VerificationError::InvalidInput(
            "ad spend must be positive; revenue and COGS percent must be finite and non-negative, with COGS at most 100%".to_string(),
        ));
    }

    let gross_profit = revenue * (1.0 - cogs_percent / 100.0);
    let net_profit = gross_profit - ad_spend;
    if !gross_profit.is_finite() || !net_profit.is_finite() {
        return Err(VerificationError::InvalidInput(
            "campaign totals exceed supported numeric range".to_string(),
        ));
    }
    let status = if net_profit > 0.0 {
        CampaignStatus::Profit
    } else if net_profit < 0.0 {
        CampaignStatus::Loss
    } else {
        CampaignStatus::BreakEven
    };
    let roas = revenue / ad_spend;
    if !roas.is_finite() {
        return Err(VerificationError::InvalidInput(
            "ROAS exceeds supported numeric range".to_string(),
        ));
    }
    Ok(CampaignMetrics {
        roas,
        gross_profit,
        net_profit,
        status,
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationIssue {
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ValidationReport {
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    pub fn passed(&self) -> bool {
        self.issues.is_empty()
    }

    fn add(&mut self, code: &str, message: String) {
        self.issues.push(ValidationIssue {
            code: code.to_string(),
            message,
        });
    }
}

#[derive(Clone, Debug)]
pub struct BusinessRules {
    pub max_discount_percent: f64,
    pub prohibited_phrases: Vec<String>,
}

impl Default for BusinessRules {
    fn default() -> Self {
        Self {
            max_discount_percent: 15.0,
            prohibited_phrases: vec![
                "รักษาหายขาด".to_string(),
                "ปลอดภัย 100%".to_string(),
                "เห็นผล 100%".to_string(),
                "รับประกันผลลัพธ์".to_string(),
            ],
        }
    }
}

impl BusinessRules {
    pub fn validate_discount(&self, discount_percent: f64) -> ValidationReport {
        let mut report = ValidationReport::default();
        if !self.max_discount_percent.is_finite()
            || !(0.0..=100.0).contains(&self.max_discount_percent)
        {
            report.add(
                "invalid_business_rule",
                "maximum discount rule must be between 0 and 100 percent".to_string(),
            );
        } else if !discount_percent.is_finite() || !(0.0..=100.0).contains(&discount_percent) {
            report.add(
                "invalid_discount",
                "discount must be finite and between 0 and 100 percent".to_string(),
            );
        } else if discount_percent > self.max_discount_percent {
            report.add(
                "discount_exceeds_limit",
                format!(
                    "discount {discount_percent:.2}% exceeds company limit {:.2}%",
                    self.max_discount_percent
                ),
            );
        }
        report
    }

    pub fn validate_marketing_copy(
        &self,
        content: &str,
        required_phrases: &[&str],
    ) -> ValidationReport {
        let mut report = ValidationReport::default();
        let normalized = content.to_lowercase();
        for phrase in &self.prohibited_phrases {
            if !phrase.is_empty() && normalized.contains(&phrase.to_lowercase()) {
                report.add(
                    "prohibited_claim",
                    format!("content contains prohibited phrase: {phrase}"),
                );
            }
        }
        for phrase in required_phrases {
            if !phrase.is_empty() && !normalized.contains(&phrase.to_lowercase()) {
                report.add(
                    "missing_required_phrase",
                    format!("content is missing required phrase: {phrase}"),
                );
            }
        }
        report
    }

    pub fn validate_json(&self, content: &str, schema: &JsonSchema) -> ValidationReport {
        let mut report = ValidationReport::default();
        if content.len() > MAX_JSON_BYTES {
            report.add(
                "json_too_large",
                format!("JSON output exceeds {MAX_JSON_BYTES} bytes"),
            );
            return report;
        }
        match JsonParser::new(content).parse_top_object() {
            Ok(fields) => {
                for required in &schema.required_fields {
                    match fields.get(&required.name) {
                        None => report.add(
                            "missing_json_field",
                            format!("JSON object is missing required field: {}", required.name),
                        ),
                        Some(actual) if *actual != required.kind => report.add(
                            "wrong_json_field_type",
                            format!(
                                "JSON field {} must be {:?}, got {:?}",
                                required.name, required.kind, actual
                            ),
                        ),
                        Some(_) => {}
                    }
                }
                if !schema.allow_additional_fields {
                    for field in fields.keys() {
                        if !schema
                            .required_fields
                            .iter()
                            .any(|required| required.name == *field)
                        {
                            report.add(
                                "unexpected_json_field",
                                format!("JSON object contains unexpected field: {field}"),
                            );
                        }
                    }
                }
            }
            Err(message) => report.add("invalid_json", message),
        }
        report
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsonKind {
    Object,
    Array,
    String,
    Number,
    Boolean,
    Null,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JsonField {
    pub name: String,
    pub kind: JsonKind,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct JsonSchema {
    pub required_fields: Vec<JsonField>,
    pub allow_additional_fields: bool,
}

impl JsonSchema {
    pub fn new(required_fields: Vec<JsonField>) -> Self {
        Self {
            required_fields,
            allow_additional_fields: false,
        }
    }

    pub fn allowing_additional_fields(mut self) -> Self {
        self.allow_additional_fields = true;
        self
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CriticSuccess {
    pub content: String,
    pub attempts: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CriticLoopError<E> {
    InvalidAttemptLimit,
    Generator(E),
    Rejected {
        attempts: usize,
        content: String,
        issues: Vec<ValidationIssue>,
    },
}

impl<E: std::fmt::Display> std::fmt::Display for CriticLoopError<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidAttemptLimit => {
                write!(
                    formatter,
                    "critic retry limit must be between 1 and {MAX_CRITIC_ATTEMPTS}"
                )
            }
            Self::Generator(error) => write!(formatter, "generator failed: {error}"),
            Self::Rejected {
                attempts, issues, ..
            } => write!(
                formatter,
                "critic rejected output after {attempts} attempts with {} validation issue(s)",
                issues.len()
            ),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for CriticLoopError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Generator(error) => Some(error),
            Self::InvalidAttemptLimit | Self::Rejected { .. } => None,
        }
    }
}

/// Retry generation only on verifier feedback, with a hard upper bound on attempts.
///
/// The returned content has passed the supplied checks; this does not authorize or
/// execute tools, generated code, purchases, messages, or other side effects.
pub fn generate_with_critic<E>(
    initial_prompt: &str,
    max_attempts: usize,
    mut generate: impl FnMut(&str) -> Result<String, E>,
    mut critique: impl FnMut(&str) -> ValidationReport,
) -> Result<CriticSuccess, CriticLoopError<E>> {
    if !(1..=MAX_CRITIC_ATTEMPTS).contains(&max_attempts) {
        return Err(CriticLoopError::InvalidAttemptLimit);
    }

    let mut prompt = initial_prompt.to_string();
    for attempt in 1..=max_attempts {
        let content = generate(&prompt).map_err(CriticLoopError::Generator)?;
        let report = critique(&content);
        if report.passed() {
            return Ok(CriticSuccess {
                content,
                attempts: attempt,
            });
        }
        if attempt == max_attempts {
            return Err(CriticLoopError::Rejected {
                attempts: attempt,
                content,
                issues: report.issues,
            });
        }
        prompt.push_str("\n\nVerifier feedback; revise the response to fix these issues:\n");
        for issue in report.issues {
            prompt.push_str("- ");
            prompt.push_str(&issue.code);
            prompt.push_str(": ");
            prompt.push_str(&issue.message);
            prompt.push('\n');
        }
    }
    Err(CriticLoopError::InvalidAttemptLimit)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VerificationError {
    InvalidInput(String),
}

impl std::fmt::Display for VerificationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "invalid verifier input: {message}"),
        }
    }
}

impl std::error::Error for VerificationError {}

struct JsonParser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            position: 0,
        }
    }

    fn parse_top_object(mut self) -> Result<HashMap<String, JsonKind>, String> {
        self.skip_whitespace();
        let fields = self.parse_object(0)?;
        self.skip_whitespace();
        if self.position != self.bytes.len() {
            return Err("JSON contains trailing content".to_string());
        }
        Ok(fields)
    }

    fn parse_object(&mut self, depth: usize) -> Result<HashMap<String, JsonKind>, String> {
        self.check_depth(depth)?;
        self.expect(b'{')?;
        let mut fields = HashMap::new();
        self.skip_whitespace();
        if self.consume(b'}') {
            return Ok(fields);
        }
        loop {
            let key = self.parse_string()?;
            self.expect(b':')?;
            let kind = self.parse_value(depth + 1)?;
            if fields.insert(key, kind).is_some() {
                return Err("JSON object contains a duplicate key".to_string());
            }
            self.skip_whitespace();
            if self.consume(b'}') {
                return Ok(fields);
            }
            self.expect(b',')?;
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<(), String> {
        self.check_depth(depth)?;
        self.expect(b'[')?;
        self.skip_whitespace();
        if self.consume(b']') {
            return Ok(());
        }
        loop {
            self.parse_value(depth + 1)?;
            self.skip_whitespace();
            if self.consume(b']') {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonKind, String> {
        self.check_depth(depth)?;
        self.skip_whitespace();
        match self.peek() {
            Some(b'{') => {
                self.parse_object(depth + 1)?;
                Ok(JsonKind::Object)
            }
            Some(b'[') => {
                self.parse_array(depth + 1)?;
                Ok(JsonKind::Array)
            }
            Some(b'"') => {
                self.parse_string()?;
                Ok(JsonKind::String)
            }
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonKind::Boolean)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonKind::Boolean)
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonKind::Null)
            }
            Some(b'-' | b'0'..=b'9') => {
                self.parse_number()?;
                Ok(JsonKind::Number)
            }
            _ => Err("JSON contains an invalid or missing value".to_string()),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut output = String::new();
        loop {
            let byte = *self
                .bytes
                .get(self.position)
                .ok_or_else(|| "JSON contains an unterminated string".to_string())?;
            self.position += 1;
            match byte {
                b'"' => return Ok(output),
                b'\\' => {
                    let escape = *self
                        .bytes
                        .get(self.position)
                        .ok_or_else(|| "JSON contains an incomplete escape".to_string())?;
                    self.position += 1;
                    match escape {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{0008}'),
                        b'f' => output.push('\u{000c}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => output.push(self.parse_unicode_escape()?),
                        _ => return Err("JSON contains an invalid escape".to_string()),
                    }
                }
                0..=0x1f => {
                    return Err("JSON strings cannot contain control characters".to_string());
                }
                byte if byte.is_ascii() => output.push(char::from(byte)),
                _ => {
                    let start = self.position - 1;
                    let remainder = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "JSON contains invalid UTF-8".to_string())?;
                    let character = remainder
                        .chars()
                        .next()
                        .ok_or_else(|| "JSON contains invalid UTF-8".to_string())?;
                    self.position = start + character.len_utf8();
                    output.push(character);
                }
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, String> {
        let first = self.parse_hex_quad()?;
        let scalar = if (0xd800..=0xdbff).contains(&first) {
            if self.bytes.get(self.position..self.position + 2) != Some(b"\\u") {
                return Err("JSON contains an unpaired high surrogate".to_string());
            }
            self.position += 2;
            let second = self.parse_hex_quad()?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return Err("JSON contains an invalid surrogate pair".to_string());
            }
            0x10000 + (u32::from(first - 0xd800) << 10) + u32::from(second - 0xdc00)
        } else if (0xdc00..=0xdfff).contains(&first) {
            return Err("JSON contains an unpaired low surrogate".to_string());
        } else {
            u32::from(first)
        };
        char::from_u32(scalar).ok_or_else(|| "JSON contains an invalid Unicode escape".to_string())
    }

    fn parse_hex_quad(&mut self) -> Result<u16, String> {
        let end = self
            .position
            .checked_add(4)
            .ok_or_else(|| "JSON escape offset overflow".to_string())?;
        let digits = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| "JSON contains an incomplete Unicode escape".to_string())?;
        let mut value = 0u16;
        for digit in digits {
            let nibble = match digit {
                b'0'..=b'9' => u16::from(digit - b'0'),
                b'a'..=b'f' => u16::from(digit - b'a' + 10),
                b'A'..=b'F' => u16::from(digit - b'A' + 10),
                _ => return Err("JSON contains an invalid Unicode escape".to_string()),
            };
            value = (value << 4) | nibble;
        }
        self.position = end;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<(), String> {
        self.consume(b'-');
        match self.peek() {
            Some(b'0') => {
                self.position += 1;
                if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    return Err("JSON number has a leading zero".to_string());
                }
            }
            Some(b'1'..=b'9') => {
                self.position += 1;
                while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    self.position += 1;
                }
            }
            _ => return Err("JSON contains an invalid number".to_string()),
        }
        if self.consume(b'.') {
            let start = self.position;
            while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                self.position += 1;
            }
            if start == self.position {
                return Err("JSON fraction is missing digits".to_string());
            }
        }
        if self.peek().is_some_and(|byte| matches!(byte, b'e' | b'E')) {
            self.position += 1;
            if self.peek().is_some_and(|byte| matches!(byte, b'+' | b'-')) {
                self.position += 1;
            }
            let start = self.position;
            while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                self.position += 1;
            }
            if start == self.position {
                return Err("JSON exponent is missing digits".to_string());
            }
        }
        Ok(())
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), String> {
        let end = self
            .position
            .checked_add(literal.len())
            .ok_or_else(|| "JSON literal offset overflow".to_string())?;
        if self.bytes.get(self.position..end) == Some(literal) {
            self.position = end;
            Ok(())
        } else {
            Err("JSON contains an invalid literal".to_string())
        }
    }

    fn check_depth(&self, depth: usize) -> Result<(), String> {
        if depth > MAX_JSON_DEPTH {
            Err(format!("JSON nesting exceeds {MAX_JSON_DEPTH} levels"))
        } else {
            Ok(())
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.skip_whitespace();
        if self.consume(byte) {
            Ok(())
        } else {
            Err("JSON structure is malformed".to_string())
        }
    }

    fn consume(&mut self, byte: u8) -> bool {
        self.skip_whitespace();
        if self.peek() == Some(byte) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn skip_whitespace(&mut self) {
        while self
            .peek()
            .is_some_and(|byte| matches!(byte, b' ' | b'\n' | b'\r' | b'\t'))
        {
            self.position += 1;
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn calculates_roas_and_profit_deterministically() {
        let result = calculate_roas(10_000.0, 18_000.0, 50.0).expect("campaign calculation");
        assert_eq!(result.roas, 1.8);
        assert_eq!(result.gross_profit, 9_000.0);
        assert_eq!(result.net_profit, -1_000.0);
        assert_eq!(result.status, CampaignStatus::Loss);

        assert_eq!(
            calculate_roas(10.0, 20.0, 50.0)
                .expect("break-even calculation")
                .status,
            CampaignStatus::BreakEven
        );
    }

    #[test]
    fn rejects_invalid_campaign_values() {
        assert!(calculate_roas(0.0, 1.0, 50.0).is_err());
        assert!(calculate_roas(10.0, f64::NAN, 50.0).is_err());
        assert!(calculate_roas(10.0, 1.0, 101.0).is_err());
    }

    #[test]
    fn enforces_company_discount_and_marketing_rules() {
        let rules = BusinessRules::default();
        assert!(rules.validate_discount(15.0).passed());
        let report = rules.validate_discount(20.0);
        assert!(!report.passed());
        assert_eq!(report.issues[0].code, "discount_exceeds_limit");

        let copy = rules.validate_marketing_copy("รับประกันผลลัพธ์และปลอดภัย 100%", &["เงื่อนไขการใช้งาน"]);
        assert_eq!(copy.issues.len(), 3);
    }

    #[test]
    fn validates_json_syntax_required_fields_types_and_duplicate_keys() {
        let schema = JsonSchema::new(vec![
            JsonField {
                name: "answer".to_string(),
                kind: JsonKind::String,
            },
            JsonField {
                name: "roas".to_string(),
                kind: JsonKind::Number,
            },
        ]);
        let rules = BusinessRules::default();
        assert!(
            rules
                .validate_json(r#"{"answer":"ok","roas":1.8}"#, &schema)
                .passed()
        );
        let permissive_schema = schema.clone().allowing_additional_fields();
        assert!(
            rules
                .validate_json(
                    r#"{"answer":"ok","roas":1.8,"extra":[true,null]}"#,
                    &permissive_schema
                )
                .passed()
        );
        assert!(
            rules
                .validate_json(r#"{"answer":"ok","roas":1.8,"extra":true}"#, &schema)
                .issues
                .iter()
                .any(|issue| issue.code == "unexpected_json_field")
        );

        let missing = rules.validate_json(r#"{"answer":5}"#, &schema);
        assert!(
            missing
                .issues
                .iter()
                .any(|issue| issue.code == "wrong_json_field_type")
        );
        assert!(
            missing
                .issues
                .iter()
                .any(|issue| issue.code == "missing_json_field")
        );
        assert!(
            !rules
                .validate_json(r#"{"answer":"a","answer":"b","roas":1}"#, &schema)
                .passed()
        );
        assert!(
            !rules
                .validate_json(r#"{"answer":"x","roas":01}"#, &schema)
                .passed()
        );
        assert!(
            !rules
                .validate_json(r#"{"answer":"\uD800","roas":1}"#, &schema)
                .passed()
        );
    }

    #[test]
    fn critic_loop_retries_with_feedback_and_stops_when_valid() {
        let calls = Cell::new(0);
        let outcome = generate_with_critic(
            "write a discount offer",
            3,
            |prompt| {
                let attempt = calls.get() + 1;
                calls.set(attempt);
                if attempt == 1 {
                    assert!(prompt.contains("write a discount offer"));
                    Ok::<_, ()>("20% discount".to_string())
                } else {
                    assert!(prompt.contains("discount_exceeds_limit"));
                    Ok("15% discount".to_string())
                }
            },
            |content| {
                let rules = BusinessRules::default();
                let discount = if content.contains("20%") { 20.0 } else { 15.0 };
                let mut report = rules.validate_discount(discount);
                report
                    .issues
                    .extend(rules.validate_marketing_copy(content, &[]).issues);
                report
            },
        )
        .expect("verified output");
        assert_eq!(outcome.attempts, 2);
        assert_eq!(outcome.content, "15% discount");
    }

    #[test]
    fn critic_loop_is_bounded_and_never_approves_invalid_output() {
        let result = generate_with_critic(
            "write content",
            2,
            |_| Ok::<_, ()>("blocked phrase: ปลอดภัย 100%".to_string()),
            |content| BusinessRules::default().validate_marketing_copy(content, &[]),
        );
        assert!(matches!(
            result,
            Err(CriticLoopError::Rejected { attempts: 2, .. })
        ));
        assert!(matches!(
            generate_with_critic::<()>(
                "prompt",
                6,
                |_| Ok(String::new()),
                |_| { ValidationReport::default() }
            ),
            Err(CriticLoopError::InvalidAttemptLimit)
        ));
    }

    #[test]
    fn json_parser_handles_nested_values_and_unicode_surrogate_pairs() {
        let fields = JsonParser::new(r#"{"emoji":"\uD83D\uDE80","nested":{"ok":true}}"#)
            .parse_top_object()
            .expect("parse JSON");
        assert_eq!(fields.get("emoji"), Some(&JsonKind::String));
        assert_eq!(fields.get("nested"), Some(&JsonKind::Object));
    }
}
