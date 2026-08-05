//! Recursive-descent parser with conventional operator precedence.

use crate::diagnostics::{DiagnosticBag, SourceLocation};
use crate::lexer::{Token, TokenKind};
use crate::syntax::{
    AssignIndex, Assignment, BinOp, DimDecl, Expr, ExprKind, IndexDecl, Item, ReduceKind, ShapeDim,
    SourceFile, TensorDecl,
};
use crate::types::ScalarType;

pub struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    diagnostics: &'a mut DiagnosticBag,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a [Token], diagnostics: &'a mut DiagnosticBag) -> Self {
        Self {
            tokens,
            pos: 0,
            diagnostics,
        }
    }

    fn current(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.current().kind
    }

    fn location(&self) -> SourceLocation {
        self.current().location
    }

    fn advance(&mut self) -> &Token {
        let t = &self.tokens[self.pos.min(self.tokens.len() - 1)];
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, kind: TokenKind) -> Option<Token> {
        if std::mem::discriminant(self.peek_kind()) == std::mem::discriminant(&kind)
            || *self.peek_kind() == kind
        {
            return Some(self.advance().clone());
        }
        // Special case for Ident matching any Ident
        if matches!(kind, TokenKind::Ident(_)) {
            if let TokenKind::Ident(_) = self.peek_kind() {
                return Some(self.advance().clone());
            }
            // Also accept keywords as identifiers in some contexts via expect_ident
        }
        self.diagnostics.error(
            format!("expected {:?}, found {:?}", kind, self.peek_kind()),
            self.location(),
        );
        None
    }

    fn expect_ident(&mut self) -> Option<(String, SourceLocation)> {
        let tok = self.current().clone();
        match &tok.kind {
            TokenKind::Ident(s) => {
                self.advance();
                Some((s.clone(), tok.location))
            }
            // Allow max/sum etc as identifiers only when not used as keywords
            other if other.as_ident().is_some() && !matches!(other, TokenKind::In) => {
                let name = other.as_ident().unwrap().to_string();
                self.advance();
                Some((name, tok.location))
            }
            _ => {
                self.diagnostics.error(
                    format!("expected identifier, found {:?}", tok.kind),
                    tok.location,
                );
                None
            }
        }
    }

    fn check(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(self.peek_kind()) == std::mem::discriminant(kind)
            || self.peek_kind() == kind
    }

    pub fn parse_file(&mut self) -> SourceFile {
        let mut items = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::Eof) {
            if let Some(item) = self.parse_item() {
                items.push(item);
            } else {
                // Recover: skip to next semicolon or eof
                while !matches!(self.peek_kind(), TokenKind::Semi | TokenKind::Eof) {
                    self.advance();
                }
                if self.check(&TokenKind::Semi) {
                    self.advance();
                }
            }
        }
        SourceFile { items }
    }

    fn parse_item(&mut self) -> Option<Item> {
        match self.peek_kind() {
            TokenKind::Dim => self.parse_dim().map(Item::Dim),
            TokenKind::Index => self.parse_index().map(Item::Index),
            TokenKind::Tensor => self.parse_tensor().map(Item::Tensor),
            TokenKind::Ident(_) => self.parse_assignment().map(Item::Assignment),
            other => {
                self.diagnostics.error(
                    format!("expected declaration or assignment, found {other:?}"),
                    self.location(),
                );
                self.advance();
                None
            }
        }
    }

    fn parse_dim(&mut self) -> Option<DimDecl> {
        let loc = self.location();
        self.expect(TokenKind::Dim)?;
        let (name, _) = self.expect_ident()?;
        self.expect(TokenKind::Semi)?;
        Some(DimDecl {
            name,
            location: loc,
        })
    }

    fn parse_index(&mut self) -> Option<IndexDecl> {
        let loc = self.location();
        self.expect(TokenKind::Index)?;
        let (name, _) = self.expect_ident()?;
        self.expect(TokenKind::In)?;
        let start = self.parse_expression()?;
        self.expect(TokenKind::DotDot)?;
        let end = self.parse_expression()?;
        self.expect(TokenKind::Semi)?;
        Some(IndexDecl {
            name,
            start,
            end,
            location: loc,
        })
    }

    fn parse_tensor(&mut self) -> Option<TensorDecl> {
        let loc = self.location();
        self.expect(TokenKind::Tensor)?;
        let (name, _) = self.expect_ident()?;
        self.expect(TokenKind::LBracket)?;
        let mut shape = Vec::new();
        if !self.check(&TokenKind::RBracket) {
            loop {
                match self.peek_kind() {
                    TokenKind::IntLit(v) => {
                        let v = *v;
                        self.advance();
                        if v < 0 {
                            self.diagnostics.error(
                                "tensor dimension constant must be non-negative",
                                self.location(),
                            );
                            return None;
                        }
                        shape.push(ShapeDim::Const(v as u64));
                    }
                    _ => {
                        let (dim, _) = self.expect_ident()?;
                        shape.push(ShapeDim::Named(dim));
                    }
                }
                if self.check(&TokenKind::Comma) {
                    self.advance();
                    continue;
                }
                break;
            }
        }
        self.expect(TokenKind::RBracket)?;
        self.expect(TokenKind::Colon)?;
        let (dtype_name, dtype_loc) = self.expect_ident()?;
        let dtype = match ScalarType::parse(&dtype_name) {
            Some(t) => t,
            None => {
                self.diagnostics
                    .error(format!("unknown scalar type: {dtype_name}"), dtype_loc);
                return None;
            }
        };
        self.expect(TokenKind::Semi)?;
        Some(TensorDecl {
            name,
            shape,
            dtype,
            location: loc,
        })
    }

    fn parse_assignment(&mut self) -> Option<Assignment> {
        let loc = self.location();
        let (target, _) = self.expect_ident()?;
        self.expect(TokenKind::LBracket)?;
        let mut indices = Vec::new();
        if !self.check(&TokenKind::RBracket) {
            loop {
                match self.peek_kind() {
                    TokenKind::IntLit(v) => {
                        let v = *v;
                        self.advance();
                        indices.push(AssignIndex::Const(v));
                    }
                    _ => {
                        let (idx, _) = self.expect_ident()?;
                        indices.push(AssignIndex::Name(idx));
                    }
                }
                if self.check(&TokenKind::Comma) {
                    self.advance();
                    continue;
                }
                break;
            }
        }
        self.expect(TokenKind::RBracket)?;
        self.expect(TokenKind::Eq)?;
        let value = self.parse_expression()?;
        self.expect(TokenKind::Semi)?;
        Some(Assignment {
            target,
            indices,
            value,
            location: loc,
        })
    }

    // Expression precedence (low to high):
    // comparison, add/sub, mul/div, unary, pow (right-assoc), primary

    fn parse_expression(&mut self) -> Option<Expr> {
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Option<Expr> {
        let mut left = self.parse_add()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::Ne => BinOp::Ne,
                TokenKind::Lt => BinOp::Lt,
                TokenKind::Le => BinOp::Le,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::Ge => BinOp::Ge,
                _ => break,
            };
            let loc = self.location();
            self.advance();
            let right = self.parse_add()?;
            left = Expr {
                kind: ExprKind::BinOp {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                location: loc,
            };
        }
        Some(left)
    }

    fn parse_add(&mut self) -> Option<Expr> {
        let mut left = self.parse_mul()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            let loc = self.location();
            self.advance();
            let right = self.parse_mul()?;
            left = Expr {
                kind: ExprKind::BinOp {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                location: loc,
            };
        }
        Some(left)
    }

    fn parse_mul(&mut self) -> Option<Expr> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => break,
            };
            let loc = self.location();
            self.advance();
            let right = self.parse_unary()?;
            left = Expr {
                kind: ExprKind::BinOp {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                location: loc,
            };
        }
        Some(left)
    }

    fn parse_unary(&mut self) -> Option<Expr> {
        if self.check(&TokenKind::Minus) {
            let loc = self.location();
            self.advance();
            let inner = self.parse_unary()?;
            return Some(Expr {
                kind: ExprKind::UnaryNeg(Box::new(inner)),
                location: loc,
            });
        }
        if self.check(&TokenKind::Plus) {
            self.advance();
            return self.parse_unary();
        }
        self.parse_pow()
    }

    /// Right-associative power: a^b^c = a^(b^c)
    fn parse_pow(&mut self) -> Option<Expr> {
        let left = self.parse_primary()?;
        if self.check(&TokenKind::Caret) {
            let loc = self.location();
            self.advance();
            let right = self.parse_unary()?; // right-assoc via unary (which goes to pow)
            return Some(Expr {
                kind: ExprKind::BinOp {
                    op: BinOp::Pow,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                location: loc,
            });
        }
        Some(left)
    }

    fn parse_primary(&mut self) -> Option<Expr> {
        let tok = self.current().clone();
        match &tok.kind {
            TokenKind::IntLit(v) => {
                self.advance();
                Some(Expr::int(*v, tok.location))
            }
            TokenKind::FloatLit(v) => {
                self.advance();
                Some(Expr::float(*v, tok.location))
            }
            TokenKind::LParen => {
                self.advance();
                let e = self.parse_expression()?;
                self.expect(TokenKind::RParen)?;
                Some(e)
            }
            TokenKind::Sum => self.parse_reduce(ReduceKind::Sum),
            TokenKind::Max => {
                // Could be max reduction or max() function
                // Look ahead: max(ident in ...) vs max(expr, expr)
                self.parse_max_or_call()
            }
            TokenKind::Select => self.parse_select(),
            TokenKind::Ident(name) => {
                let name = name.clone();
                let loc = tok.location;
                self.advance();
                self.parse_ident_tail(name, loc)
            }
            // Keywords that can be used as function names
            other if other.as_ident().is_some() => {
                let name = other.as_ident().unwrap().to_string();
                let loc = tok.location;
                self.advance();
                self.parse_ident_tail(name, loc)
            }
            _ => {
                self.diagnostics.error(
                    format!("expected expression, found {:?}", tok.kind),
                    tok.location,
                );
                None
            }
        }
    }

    fn parse_ident_tail(&mut self, name: String, loc: SourceLocation) -> Option<Expr> {
        if self.check(&TokenKind::LBracket) {
            // Tensor load
            self.advance();
            let mut indices = Vec::new();
            if !self.check(&TokenKind::RBracket) {
                loop {
                    indices.push(self.parse_expression()?);
                    if self.check(&TokenKind::Comma) {
                        self.advance();
                        continue;
                    }
                    break;
                }
            }
            self.expect(TokenKind::RBracket)?;
            Some(Expr {
                kind: ExprKind::TensorLoad { name, indices },
                location: loc,
            })
        } else if self.check(&TokenKind::LParen) {
            // Function call
            self.advance();
            let mut args = Vec::new();
            if !self.check(&TokenKind::RParen) {
                loop {
                    args.push(self.parse_expression()?);
                    if self.check(&TokenKind::Comma) {
                        self.advance();
                        continue;
                    }
                    break;
                }
            }
            self.expect(TokenKind::RParen)?;
            Some(Expr {
                kind: ExprKind::Call { name, args },
                location: loc,
            })
        } else {
            Some(Expr::ident(name, loc))
        }
    }

    fn parse_reduce(&mut self, kind: ReduceKind) -> Option<Expr> {
        let loc = self.location();
        self.advance(); // sum or max
        self.expect(TokenKind::LParen)?;
        let (binder, _) = self.expect_ident()?;
        self.expect(TokenKind::In)?;
        let start = self.parse_expression()?;
        self.expect(TokenKind::DotDot)?;
        let end = self.parse_expression()?;
        self.expect(TokenKind::Comma)?;
        let body = self.parse_expression()?;
        self.expect(TokenKind::RParen)?;
        Some(Expr {
            kind: ExprKind::Reduce {
                kind,
                binder,
                start: Box::new(start),
                end: Box::new(end),
                body: Box::new(body),
            },
            location: loc,
        })
    }

    fn parse_max_or_call(&mut self) -> Option<Expr> {
        let loc = self.location();
        // Peek: max( binder in start..end , body ) vs max(a, b)
        // We need limited lookahead
        let saved = self.pos;
        self.advance(); // max
        if !self.check(&TokenKind::LParen) {
            self.pos = saved;
            self.diagnostics
                .error("expected '(' after max", self.location());
            return None;
        }
        self.advance(); // (
        // Look for: ident in
        let is_reduce = match self.peek_kind() {
            TokenKind::Ident(_) => {
                let p2 = self.pos + 1;
                p2 < self.tokens.len() && matches!(self.tokens[p2].kind, TokenKind::In)
            }
            _ => false,
        };
        self.pos = saved;
        if is_reduce {
            self.parse_reduce(ReduceKind::Max)
        } else {
            // Function call max(a, b)
            self.advance(); // max
            self.expect(TokenKind::LParen)?;
            let mut args = Vec::new();
            if !self.check(&TokenKind::RParen) {
                loop {
                    args.push(self.parse_expression()?);
                    if self.check(&TokenKind::Comma) {
                        self.advance();
                        continue;
                    }
                    break;
                }
            }
            self.expect(TokenKind::RParen)?;
            Some(Expr {
                kind: ExprKind::Call {
                    name: "max".into(),
                    args,
                },
                location: loc,
            })
        }
    }

    fn parse_select(&mut self) -> Option<Expr> {
        let loc = self.location();
        self.expect(TokenKind::Select)?;
        self.expect(TokenKind::LParen)?;
        let condition = self.parse_expression()?;
        self.expect(TokenKind::Comma)?;
        let then_expr = self.parse_expression()?;
        self.expect(TokenKind::Comma)?;
        let else_expr = self.parse_expression()?;
        self.expect(TokenKind::RParen)?;
        Some(Expr {
            kind: ExprKind::Select {
                condition: Box::new(condition),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            },
            location: loc,
        })
    }
}

/// Parse source text into a concrete syntax tree.
pub fn parse(source: &str) -> (SourceFile, DiagnosticBag) {
    let mut diagnostics = DiagnosticBag::new();
    let tokens = crate::lexer::lex(source, &mut diagnostics);
    let mut parser = Parser::new(&tokens, &mut diagnostics);
    let file = parser.parse_file();
    (file, diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_dim_and_tensor() {
        let src = "dim D;\nindex i in 0..D;\ntensor X[D]: f32;\n";
        let (file, diags) = parse(src);
        assert!(!diags.has_errors(), "{:?}", diags.all());
        assert_eq!(file.items.len(), 3);
    }

    #[test]
    fn parse_precedence() {
        let src = "dim N;\ntensor O[N]: f32;\nindex i in 0..N;\nO[i] = 1 + 2 * 3;\n";
        let (file, diags) = parse(src);
        assert!(!diags.has_errors(), "{:?}", diags.all());
        let Item::Assignment(a) = &file.items[3] else {
            panic!("expected assignment");
        };
        // 1 + (2 * 3)
        match &a.value.kind {
            ExprKind::BinOp {
                op: BinOp::Add,
                right,
                ..
            } => {
                assert!(matches!(right.kind, ExprKind::BinOp { op: BinOp::Mul, .. }));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parse_parentheses() {
        let src = "dim N;\ntensor O[N]: f32;\nindex i in 0..N;\nO[i] = (1 + 2) * 3;\n";
        let (file, diags) = parse(src);
        assert!(!diags.has_errors());
        let Item::Assignment(a) = &file.items[3] else {
            panic!();
        };
        match &a.value.kind {
            ExprKind::BinOp {
                op: BinOp::Mul,
                left,
                ..
            } => {
                assert!(matches!(left.kind, ExprKind::BinOp { op: BinOp::Add, .. }));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn parse_reduction() {
        let src = r#"
            dim N;
            index i in 0..N;
            tensor A[N]: f32;
            tensor O[1]: f32;
            O[0] = sum(i in 0..N, A[i]);
        "#;
        let (file, diags) = parse(src);
        assert!(!diags.has_errors(), "{:?}", diags.all());
        let Item::Assignment(a) = file.items.last().unwrap() else {
            panic!();
        };
        assert!(matches!(a.value.kind, ExprKind::Reduce { .. }));
    }

    #[test]
    fn parse_tensor_load() {
        let src = "dim B; dim L; dim D;\nindex b in 0..B;\nindex l in 0..L;\nindex j in 0..D;\ntensor X[B, L, D]: f32;\ntensor O[B, L]: f32;\nO[b, l] = X[b, l, j];\n";
        let (_file, diags) = parse(src);
        assert!(!diags.has_errors(), "{:?}", diags.all());
    }

    #[test]
    fn malformed_input_has_location() {
        let src = "dim ;\n";
        let (_file, diags) = parse(src);
        assert!(diags.has_errors());
        let e = diags.errors().next().unwrap();
        assert!(e.location.line >= 1);
    }

    #[test]
    fn parse_pow_right_assoc() {
        let src = "dim N;\ntensor O[N]: f32;\nindex i in 0..N;\nO[i] = 2^3^2;\n";
        let (file, diags) = parse(src);
        assert!(!diags.has_errors());
        let Item::Assignment(a) = file.items.last().unwrap() else {
            panic!();
        };
        // 2^(3^2)
        match &a.value.kind {
            ExprKind::BinOp {
                op: BinOp::Pow,
                right,
                ..
            } => {
                assert!(matches!(right.kind, ExprKind::BinOp { op: BinOp::Pow, .. }));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn parse_select() {
        let src = "dim N;\nindex i in 0..N;\ntensor O[N]: f32;\nO[i] = select(i < N, 1, 0);\n";
        let (file, diags) = parse(src);
        assert!(!diags.has_errors(), "{:?}", diags.all());
        let Item::Assignment(a) = file.items.last().unwrap() else {
            panic!();
        };
        assert!(matches!(a.value.kind, ExprKind::Select { .. }));
    }
}
