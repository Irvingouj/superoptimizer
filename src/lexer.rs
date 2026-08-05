//! Lexer for the scalar-opt DSL.

use crate::diagnostics::{DiagnosticBag, SourceLocation};

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub location: SourceLocation,
    pub lexeme: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Dim,
    Index,
    Tensor,
    In,
    Sum,
    Max,
    Select,
    // Identifiers and literals
    Ident(String),
    IntLit(i64),
    FloatLit(f64),
    // Punctuation
    Semi,
    Colon,
    Comma,
    DotDot,
    Eq,
    LParen,
    RParen,
    LBracket,
    RBracket,
    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    // Comparisons (for select conditions)
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // End
    Eof,
}

impl TokenKind {
    pub fn is_keyword_or_ident(&self) -> bool {
        matches!(
            self,
            TokenKind::Ident(_)
                | TokenKind::Dim
                | TokenKind::Index
                | TokenKind::Tensor
                | TokenKind::In
                | TokenKind::Sum
                | TokenKind::Max
                | TokenKind::Select
        )
    }

    pub fn as_ident(&self) -> Option<&str> {
        match self {
            TokenKind::Ident(s) => Some(s.as_str()),
            TokenKind::Dim => Some("dim"),
            TokenKind::Index => Some("index"),
            TokenKind::Tensor => Some("tensor"),
            TokenKind::In => Some("in"),
            TokenKind::Sum => Some("sum"),
            TokenKind::Max => Some("max"),
            TokenKind::Select => Some("select"),
            _ => None,
        }
    }
}

/// Tokenize `source` into a vector of tokens. Always ends with `Eof`.
pub fn lex(source: &str, diagnostics: &mut DiagnosticBag) -> Vec<Token> {
    let mut tokens = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut col = 1u32;

    while i < bytes.len() {
        let start_offset = i;
        let start_line = line;
        let start_col = col;
        let c = bytes[i] as char;

        // Whitespace
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            col += 1;
            continue;
        }
        if c == '\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }

        // Line comments //
        if c == '/' && i + 1 < bytes.len() && bytes[i + 1] as char == '/' {
            i += 2;
            while i < bytes.len() && bytes[i] as char != '\n' {
                i += 1;
            }
            continue;
        }

        let loc = SourceLocation::new(start_line, start_col, start_offset);

        // Multi-char operators
        if c == '.' && i + 1 < bytes.len() && bytes[i + 1] as char == '.' {
            tokens.push(Token {
                kind: TokenKind::DotDot,
                location: loc,
                lexeme: "..".into(),
            });
            i += 2;
            col += 2;
            continue;
        }
        if c == '=' && i + 1 < bytes.len() && bytes[i + 1] as char == '=' {
            tokens.push(Token {
                kind: TokenKind::EqEq,
                location: loc,
                lexeme: "==".into(),
            });
            i += 2;
            col += 2;
            continue;
        }
        if c == '!' && i + 1 < bytes.len() && bytes[i + 1] as char == '=' {
            tokens.push(Token {
                kind: TokenKind::Ne,
                location: loc,
                lexeme: "!=".into(),
            });
            i += 2;
            col += 2;
            continue;
        }
        if c == '<' && i + 1 < bytes.len() && bytes[i + 1] as char == '=' {
            tokens.push(Token {
                kind: TokenKind::Le,
                location: loc,
                lexeme: "<=".into(),
            });
            i += 2;
            col += 2;
            continue;
        }
        if c == '>' && i + 1 < bytes.len() && bytes[i + 1] as char == '=' {
            tokens.push(Token {
                kind: TokenKind::Ge,
                location: loc,
                lexeme: ">=".into(),
            });
            i += 2;
            col += 2;
            continue;
        }

        // Single-char tokens
        let single = match c {
            ';' => Some(TokenKind::Semi),
            ':' => Some(TokenKind::Colon),
            ',' => Some(TokenKind::Comma),
            '=' => Some(TokenKind::Eq),
            '(' => Some(TokenKind::LParen),
            ')' => Some(TokenKind::RParen),
            '[' => Some(TokenKind::LBracket),
            ']' => Some(TokenKind::RBracket),
            '+' => Some(TokenKind::Plus),
            '-' => Some(TokenKind::Minus),
            '*' => Some(TokenKind::Star),
            '/' => Some(TokenKind::Slash),
            '^' => Some(TokenKind::Caret),
            '<' => Some(TokenKind::Lt),
            '>' => Some(TokenKind::Gt),
            _ => None,
        };
        if let Some(kind) = single {
            tokens.push(Token {
                kind,
                location: loc,
                lexeme: c.to_string(),
            });
            i += 1;
            col += 1;
            continue;
        }

        // Numbers
        if c.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                i += 1;
                col += 1;
            }
            let mut is_float = false;
            if i < bytes.len()
                && bytes[i] as char == '.'
                && i + 1 < bytes.len()
                && (bytes[i + 1] as char).is_ascii_digit()
            {
                is_float = true;
                i += 1;
                col += 1;
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
            }
            // Exponent
            if i < bytes.len() && (bytes[i] as char == 'e' || bytes[i] as char == 'E') {
                is_float = true;
                i += 1;
                col += 1;
                if i < bytes.len() && (bytes[i] as char == '+' || bytes[i] as char == '-') {
                    i += 1;
                    col += 1;
                }
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
            }
            let lexeme = &source[start..i];
            if is_float {
                match lexeme.parse::<f64>() {
                    Ok(v) => tokens.push(Token {
                        kind: TokenKind::FloatLit(v),
                        location: loc,
                        lexeme: lexeme.to_string(),
                    }),
                    Err(_) => {
                        diagnostics.error(format!("invalid float literal: {lexeme}"), loc);
                    }
                }
            } else {
                match lexeme.parse::<i64>() {
                    Ok(v) => tokens.push(Token {
                        kind: TokenKind::IntLit(v),
                        location: loc,
                        lexeme: lexeme.to_string(),
                    }),
                    Err(_) => {
                        diagnostics.error(format!("invalid integer literal: {lexeme}"), loc);
                    }
                }
            }
            continue;
        }

        // Identifiers / keywords
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            col += 1;
            while i < bytes.len() {
                let ch = bytes[i] as char;
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    i += 1;
                    col += 1;
                } else {
                    break;
                }
            }
            let lexeme = &source[start..i];
            let kind = match lexeme {
                "dim" => TokenKind::Dim,
                "index" => TokenKind::Index,
                "tensor" => TokenKind::Tensor,
                "in" => TokenKind::In,
                "sum" => TokenKind::Sum,
                "max" => TokenKind::Max,
                "select" => TokenKind::Select,
                _ => TokenKind::Ident(lexeme.to_string()),
            };
            tokens.push(Token {
                kind,
                location: loc,
                lexeme: lexeme.to_string(),
            });
            continue;
        }

        diagnostics.error(format!("unexpected character: {c:?}"), loc);
        i += 1;
        col += 1;
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        location: SourceLocation::new(line, col, i),
        lexeme: String::new(),
    });
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_keywords_and_punct() {
        let mut bag = DiagnosticBag::new();
        let tokens = lex("dim N; index i in 0..N;", &mut bag);
        assert!(!bag.has_errors());
        let kinds: Vec<_> = tokens.iter().map(|t| &t.kind).collect();
        assert!(matches!(kinds[0], TokenKind::Dim));
        assert!(matches!(kinds[1], TokenKind::Ident(s) if s == "N"));
        assert!(matches!(kinds[2], TokenKind::Semi));
        assert!(matches!(kinds[3], TokenKind::Index));
        assert!(matches!(kinds[5], TokenKind::In));
        assert!(matches!(kinds[6], TokenKind::IntLit(0)));
        assert!(matches!(kinds[7], TokenKind::DotDot));
    }

    #[test]
    fn lex_numbers() {
        let mut bag = DiagnosticBag::new();
        let tokens = lex("42 3.14 1e-5", &mut bag);
        assert!(!bag.has_errors());
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(42)));
        assert!(
            matches!(tokens[1].kind, TokenKind::FloatLit(v) if (v - 314.0 / 100.0).abs() < 1e-9)
        );
        assert!(matches!(tokens[2].kind, TokenKind::FloatLit(_)));
    }

    #[test]
    fn lex_operators() {
        let mut bag = DiagnosticBag::new();
        let tokens = lex("+ - * / ^ == != <= >= < >", &mut bag);
        assert!(!bag.has_errors());
        // 11 operators + eof
        assert_eq!(tokens.len() - 1, 11);
    }

    #[test]
    fn lex_line_and_column() {
        let mut bag = DiagnosticBag::new();
        let tokens = lex("dim N;\nindex i in 0..N;", &mut bag);
        let index_tok = tokens.iter().find(|t| t.kind == TokenKind::Index).unwrap();
        assert_eq!(index_tok.location.line, 2);
        assert_eq!(index_tok.location.column, 1);
    }
}
