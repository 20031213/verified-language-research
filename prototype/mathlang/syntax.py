"""Lexer, AST, and parser for the minimal math-inspired language.

【研究定位 / 中文注释】
第一层"原型编译器"的前端：源码 → Token 流 → AST。这一层跟 Intent IR 无关，
它是为了证明"数学化语法可以确定性编译执行"而做的最小实现。

关键设计（后面 typecheck/lower 都依赖）：
  - 每个 AST Node 都带 line/col（源码位置）+ ty（类型，初值 Unknown）+ node_id；
    node_id 由 typecheck.assign_ids 分配，lower 用它生成 source-map 追踪链。
  - 语法刻意做小：let/fn/if/print/sum + 算术/比较/布尔，sum 是"求和"专用结构，
    体现"数学语言而非通用语言"的定位。
  - 这只是研究原型，不支持代数数据类型、模式匹配、效应（验收清单 B 级未完成项），
    别拿它当生产语言看。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


class MathLangError(Exception):
    """Base class for user-facing language errors."""


class SyntaxErrorMathLang(MathLangError):
    pass


@dataclass
class Token:
    kind: str
    value: Any
    line: int
    col: int


@dataclass
class Node:
    """所有 AST 节点的基类。四个字段是整条编译链的骨架：

    line/col  源码位置——出错与来源追踪的落点
    ty        类型——parser 时是 Unknown，typecheck 后填 Int/Rat/Bool 等
    node_id   唯一编号——typecheck.assign_ids 分配，lower 据此写审计追踪
    """

    line: int
    col: int
    ty: str = "Unknown"
    node_id: int = -1


@dataclass
class Literal(Node):
    value: Any = None


@dataclass
class Var(Node):
    name: str = ""


@dataclass
class ListExpr(Node):
    items: list[Node] = field(default_factory=list)


@dataclass
class Unary(Node):
    op: str = ""
    operand: Optional[Node] = None


@dataclass
class Binary(Node):
    op: str = ""
    left: Optional[Node] = None
    right: Optional[Node] = None


@dataclass
class Call(Node):
    func: Optional[Node] = None
    args: list[Node] = field(default_factory=list)


@dataclass
class IfExpr(Node):
    cond: Optional[Node] = None
    then_expr: Optional[Node] = None
    else_expr: Optional[Node] = None


@dataclass
class SumExpr(Node):
    var_name: str = ""
    start: Optional[Node] = None
    end: Optional[Node] = None
    body: Optional[Node] = None


@dataclass
class LetStmt(Node):
    name: str = ""
    annotation: Optional[str] = None
    value: Optional[Node] = None


@dataclass
class FnStmt(Node):
    name: str = ""
    params: list[tuple[str, str]] = field(default_factory=list)
    return_annotation: Optional[str] = None
    body: Optional[Node] = None


@dataclass
class PrintStmt(Node):
    value: Optional[Node] = None


@dataclass
class Block(Node):
    statements: list[Node] = field(default_factory=list)
    final_expr: Optional[Node] = None


@dataclass
class Program(Node):
    statements: list[Node] = field(default_factory=list)


KEYWORDS = {"let", "fn", "if", "else", "print", "sum", "true", "false"}


def tokenize(text: str) -> list[Token]:
    """词法分析：把源码切成带行列号的 Token 流；每个 Token 都记位置，供后续报错定位。"""
    tokens: list[Token] = []
    i = 0
    line = 1
    col = 1
    n = len(text)

    def advance(ch: str) -> None:
        nonlocal line, col
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1

    while i < n:
        ch = text[i]
        if ch.isspace():
            advance(ch)
            i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                advance(text[i])
                i += 1
            continue
        start_line, start_col = line, col
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            value = text[i:j]
            kind = value if value in KEYWORDS else "IDENT"
            tokens.append(Token(kind, value, start_line, start_col))
            for k in range(i, j):
                advance(text[k])
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and text[j].isdigit():
                j += 1
            if j < n and text[j] == "." and j + 1 < n and text[j + 1].isdigit():
                j += 1
                while j < n and text[j].isdigit():
                    j += 1
                value = float(text[i:j])
            else:
                value = int(text[i:j])
            tokens.append(Token("NUMBER", value, start_line, start_col))
            for k in range(i, j):
                advance(text[k])
            i = j
            continue
        if ch == '"':
            j = i + 1
            value_chars: list[str] = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    nxt = text[j + 1]
                    value_chars.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                    j += 2
                else:
                    value_chars.append(text[j])
                    j += 1
            if j >= n:
                raise SyntaxErrorMathLang(f"Unterminated string at {start_line}:{start_col}")
            j += 1
            tokens.append(Token("STRING", "".join(value_chars), start_line, start_col))
            for k in range(i, j):
                advance(text[k])
            i = j
            continue

        two = text[i : i + 2]
        if two in {"->", "==", "!=", "<=", ">=", "&&", "||"}:
            tokens.append(Token(two, two, start_line, start_col))
            advance(ch)
            advance(text[i + 1])
            i += 2
            continue
        if ch in "(){}[],:;=+-*/<>!":
            tokens.append(Token(ch, ch, start_line, start_col))
            advance(ch)
            i += 1
            continue
        raise SyntaxErrorMathLang(f"Unexpected character {ch!r} at {start_line}:{start_col}")

    tokens.append(Token("EOF", None, line, col))
    return tokens


class Parser:
    """递归下降解析器：按表达式优先级从低到高组织（or→and→equality→comparison→term→factor…）。
    parse() 是入口，返回 Program；遇到不合语法的 token 抛 SyntaxErrorMathLang。"""

    def __init__(self, text: str):
        self.tokens = tokenize(text)
        self.pos = 0

    @property
    def current(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def match(self, kind: str) -> Optional[Token]:
        if self.current.kind == kind:
            tok = self.current
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str) -> Token:
        tok = self.current
        if tok.kind != kind:
            raise SyntaxErrorMathLang(
                f"Expected {kind!r}, found {tok.kind!r} at {tok.line}:{tok.col}"
            )
        self.pos += 1
        return tok

    def parse(self) -> Program:
        start = self.current
        statements: list[Node] = []
        while self.current.kind != "EOF":
            statements.append(self.parse_statement())
        return Program(start.line, start.col, statements=statements)

    def parse_statement(self) -> Node:
        if self.current.kind == "let":
            return self.parse_let()
        if self.current.kind == "fn":
            return self.parse_fn()
        if self.current.kind == "print":
            return self.parse_print()
        tok = self.current
        raise SyntaxErrorMathLang(
            f"Expected a statement (let/fn/print) at {tok.line}:{tok.col}, found {tok.kind!r}"
        )

    def parse_let(self) -> LetStmt:
        start = self.expect("let")
        name = self.expect("IDENT").value
        annotation = None
        if self.match(":"):
            annotation = self.parse_type()
        self.expect("=")
        value = self.parse_expression()
        self.match(";")
        return LetStmt(start.line, start.col, name=name, annotation=annotation, value=value)

    def parse_fn(self) -> FnStmt:
        start = self.expect("fn")
        name = self.expect("IDENT").value
        self.expect("(")
        params: list[tuple[str, str]] = []
        if self.current.kind != ")":
            while True:
                param_name = self.expect("IDENT").value
                self.expect(":")
                param_type = self.parse_type()
                params.append((param_name, param_type))
                if not self.match(","):
                    break
        self.expect(")")
        self.expect("->")
        return_annotation = self.parse_type()
        body = self.parse_block()
        return FnStmt(
            start.line,
            start.col,
            name=name,
            params=params,
            return_annotation=return_annotation,
            body=body,
        )

    def parse_print(self) -> PrintStmt:
        start = self.expect("print")
        self.expect("(")
        value = self.parse_expression()
        self.expect(")")
        self.match(";")
        return PrintStmt(start.line, start.col, value=value)

    def parse_block(self) -> Block:
        start = self.expect("{")
        statements: list[Node] = []
        while self.current.kind in {"let", "fn", "print"}:
            statements.append(self.parse_statement())
        final_expr = None
        if self.current.kind != "}":
            final_expr = self.parse_expression()
        self.expect("}")
        return Block(start.line, start.col, statements=statements, final_expr=final_expr)

    def parse_type(self) -> str:
        name = self.expect("IDENT").value
        if self.match("<"):
            args = [self.parse_type()]
            while self.match(","):
                args.append(self.parse_type())
            self.expect(">")
            return f"{name}[{', '.join(args)}]"
        return name

    def parse_expression(self) -> Node:
        return self.parse_or()

    def parse_or(self) -> Node:
        node = self.parse_and()
        while self.current.kind == "||":
            op = self.current
            self.pos += 1
            node = Binary(op.line, op.col, op=op.value, left=node, right=self.parse_and())
        return node

    def parse_and(self) -> Node:
        node = self.parse_equality()
        while self.current.kind == "&&":
            op = self.current
            self.pos += 1
            node = Binary(op.line, op.col, op=op.value, left=node, right=self.parse_equality())
        return node

    def parse_equality(self) -> Node:
        node = self.parse_comparison()
        while self.current.kind in {"==", "!="}:
            op = self.current
            self.pos += 1
            node = Binary(op.line, op.col, op=op.value, left=node, right=self.parse_comparison())
        return node

    def parse_comparison(self) -> Node:
        node = self.parse_term()
        while self.current.kind in {"<", "<=", ">", ">="}:
            op = self.current
            self.pos += 1
            node = Binary(op.line, op.col, op=op.value, left=node, right=self.parse_term())
        return node

    def parse_term(self) -> Node:
        node = self.parse_factor()
        while self.current.kind in {"+", "-"}:
            op = self.current
            self.pos += 1
            node = Binary(op.line, op.col, op=op.value, left=node, right=self.parse_factor())
        return node

    def parse_factor(self) -> Node:
        node = self.parse_unary()
        while self.current.kind in {"*", "/"}:
            op = self.current
            self.pos += 1
            node = Binary(op.line, op.col, op=op.value, left=node, right=self.parse_unary())
        return node

    def parse_unary(self) -> Node:
        if self.current.kind in {"-", "!"}:
            op = self.current
            self.pos += 1
            return Unary(op.line, op.col, op=op.value, operand=self.parse_unary())
        return self.parse_call()

    def parse_call(self) -> Node:
        node = self.parse_primary()
        while self.match("("):
            args: list[Node] = []
            if self.current.kind != ")":
                while True:
                    args.append(self.parse_expression())
                    if not self.match(","):
                        break
            self.expect(")")
            node = Call(node.line, node.col, func=node, args=args)
        return node

    def parse_primary(self) -> Node:
        tok = self.current
        if tok.kind == "NUMBER":
            self.pos += 1
            ty = "Float" if isinstance(tok.value, float) else "Int"
            return Literal(tok.line, tok.col, ty=ty, value=tok.value)
        if tok.kind == "STRING":
            self.pos += 1
            return Literal(tok.line, tok.col, ty="String", value=tok.value)
        if tok.kind in {"true", "false"}:
            self.pos += 1
            return Literal(tok.line, tok.col, ty="Bool", value=tok.kind == "true")
        if tok.kind == "IDENT":
            self.pos += 1
            return Var(tok.line, tok.col, name=tok.value)
        if tok.kind == "(":
            self.pos += 1
            node = self.parse_expression()
            self.expect(")")
            return node
        if tok.kind == "[":
            self.pos += 1
            items: list[Node] = []
            if self.current.kind != "]":
                while True:
                    items.append(self.parse_expression())
                    if not self.match(","):
                        break
            self.expect("]")
            return ListExpr(tok.line, tok.col, items=items)
        if tok.kind == "if":
            return self.parse_if()
        if tok.kind == "sum":
            return self.parse_sum()
        raise SyntaxErrorMathLang(
            f"Expected an expression at {tok.line}:{tok.col}, found {tok.kind!r}"
        )

    def parse_if(self) -> IfExpr:
        start = self.expect("if")
        cond = self.parse_expression()
        self.expect("{")
        then_expr = self.parse_expression()
        self.expect("}")
        self.expect("else")
        self.expect("{")
        else_expr = self.parse_expression()
        self.expect("}")
        return IfExpr(start.line, start.col, cond=cond, then_expr=then_expr, else_expr=else_expr)

    def parse_sum(self) -> SumExpr:
        start = self.expect("sum")
        self.expect("(")
        var_name = self.expect("IDENT").value
        self.expect(",")
        start_expr = self.parse_expression()
        self.expect(",")
        end_expr = self.parse_expression()
        self.expect(",")
        body = self.parse_expression()
        self.expect(")")
        return SumExpr(
            start.line,
            start.col,
            var_name=var_name,
            start=start_expr,
            end=end_expr,
            body=body,
        )


def parse(text: str) -> Program:
    return Parser(text).parse()
