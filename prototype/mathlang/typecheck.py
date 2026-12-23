"""Type checking and typed-IR annotation for the minimal language.

【研究定位 / 中文注释】
第一层编译器的中端：给每个 AST Node 做三件事——
  1. assign_ids：深度优先分配 node_id（来源追踪的锚点）；
  2. 类型标注：把 node.ty 从 "Unknown" 填成 Int/Rat/Bool/函数签名等；
  3. 合法性检查：重复函数/重复参数/类型不匹配 → 抛 TypeCheckError。
输出的"typed IR"就是带类型和 id 的同一棵 AST，lower 据此确定性生成 Python。
"""

from __future__ import annotations

from typing import Iterable

from .syntax import (
    Binary,
    Block,
    Call,
    FnStmt,
    IfExpr,
    LetStmt,
    ListExpr,
    Literal,
    MathLangError,
    Node,
    PrintStmt,
    Program,
    SumExpr,
    Unary,
    Var,
)


class TypeCheckError(MathLangError):
    pass


def assign_ids(node: Node, counter: list[int] | None = None) -> None:
    """深度优先给整棵 AST 分配稳定的 node_id。counter 用单元素 list 是为了递归中共享计数。
    node_id 是 lower 阶段生成 source-map 追踪的依据——别改成 ROW() 那种会漂移的编号。"""
    if counter is None:
        counter = [0]
    node.node_id = counter[0]
    counter[0] += 1
    for child in iter_children(node):
        assign_ids(child, counter)


def iter_children(node: Node) -> Iterable[Node]:
    if isinstance(node, Program):
        yield from node.statements
    elif isinstance(node, Block):
        yield from node.statements
        if node.final_expr is not None:
            yield node.final_expr
    elif isinstance(node, LetStmt):
        if node.value is not None:
            yield node.value
    elif isinstance(node, FnStmt):
        if node.body is not None:
            yield node.body
    elif isinstance(node, PrintStmt):
        if node.value is not None:
            yield node.value
    elif isinstance(node, ListExpr):
        yield from node.items
    elif isinstance(node, Unary):
        if node.operand is not None:
            yield node.operand
    elif isinstance(node, Binary):
        if node.left is not None:
            yield node.left
        if node.right is not None:
            yield node.right
    elif isinstance(node, Call):
        if node.func is not None:
            yield node.func
        yield from node.args
    elif isinstance(node, IfExpr):
        if node.cond is not None:
            yield node.cond
        if node.then_expr is not None:
            yield node.then_expr
        if node.else_expr is not None:
            yield node.else_expr
    elif isinstance(node, SumExpr):
        if node.start is not None:
            yield node.start
        if node.end is not None:
            yield node.end
        if node.body is not None:
            yield node.body


class TypeChecker:
    """类型检查器：两趟扫描——先登记所有函数签名，再检查函数体与全局语句。
    functions/global 是符号表；表达式类型由 check_expr 自底向上推导。"""

    def __init__(self) -> None:
        self.functions: dict[str, tuple[list[str], str]] = {}
        self.globals: dict[str, str] = {}

    def check(self, program: Program) -> Program:
        assign_ids(program)
        for stmt in program.statements:
            if isinstance(stmt, FnStmt):
                if stmt.name in self.functions:
                    raise TypeCheckError(
                        f"Duplicate function {stmt.name!r} at {stmt.line}:{stmt.col}"
                    )
                param_types = [ty for _, ty in stmt.params]
                self.functions[stmt.name] = (param_types, stmt.return_annotation or "Unit")

        for stmt in program.statements:
            if isinstance(stmt, FnStmt):
                self.check_function(stmt)
            else:
                self.check_statement(stmt, self.globals)
        return program

    def check_function(self, stmt: FnStmt) -> None:
        env: dict[str, str] = {}
        for name, ty in stmt.params:
            if name in env:
                raise TypeCheckError(
                    f"Duplicate parameter {name!r} at {stmt.line}:{stmt.col}"
                )
            env[name] = ty
        if stmt.body is None:
            raise TypeCheckError(f"Function {stmt.name!r} has no body")
        body_ty = self.check_expr(stmt.body, env)
        expected = stmt.return_annotation or "Unit"
        if body_ty != expected:
            raise TypeCheckError(
                f"Function {stmt.name!r} returns {body_ty}, expected {expected} "
                f"at {stmt.line}:{stmt.col}"
            )

    def check_statement(self, stmt: Node, env: dict[str, str]) -> None:
        if isinstance(stmt, LetStmt):
            if stmt.value is None:
                raise TypeCheckError(f"let has no value at {stmt.line}:{stmt.col}")
            value_ty = self.check_expr(stmt.value, env)
            if stmt.annotation and stmt.annotation != value_ty:
                raise TypeCheckError(
                    f"Variable {stmt.name!r} is annotated {stmt.annotation}, "
                    f"but its value is {value_ty} at {stmt.line}:{stmt.col}"
                )
            stmt.ty = stmt.annotation or value_ty
            env[stmt.name] = stmt.ty
            return
        if isinstance(stmt, PrintStmt):
            if stmt.value is None:
                raise TypeCheckError(f"print has no value at {stmt.line}:{stmt.col}")
            self.check_expr(stmt.value, env)
            stmt.ty = "Unit"
            return
        if isinstance(stmt, FnStmt):
            raise TypeCheckError(
                f"Nested functions are not supported yet ({stmt.name!r}) "
                f"at {stmt.line}:{stmt.col}"
            )
        raise TypeCheckError(f"Unsupported statement {type(stmt).__name__}")

    def check_expr(self, node: Node, env: dict[str, str]) -> str:
        if isinstance(node, Literal):
            node.ty = "Bool" if isinstance(node.value, bool) else (
                "Int" if isinstance(node.value, int) else (
                    "Float" if isinstance(node.value, float) else "String"
                )
            )
            return node.ty
        if isinstance(node, Var):
            if node.name not in env:
                raise TypeCheckError(
                    f"Unknown variable {node.name!r} at {node.line}:{node.col}"
                )
            node.ty = env[node.name]
            return node.ty
        if isinstance(node, ListExpr):
            if not node.items:
                node.ty = "List[Unknown]"
                return node.ty
            item_types = [self.check_expr(item, env) for item in node.items]
            first = item_types[0]
            for other in item_types[1:]:
                if other != first:
                    raise TypeCheckError(
                        f"List elements have incompatible types {first} and {other} "
                        f"at {node.line}:{node.col}"
                    )
            node.ty = f"List[{first}]"
            return node.ty
        if isinstance(node, Unary):
            operand_ty = self.check_expr(node.operand, env) if node.operand else "Unknown"
            if node.op == "-":
                if operand_ty not in {"Int", "Float"}:
                    raise TypeCheckError(
                        f"Unary '-' requires a number, got {operand_ty} at {node.line}:{node.col}"
                    )
                node.ty = operand_ty
            elif node.op == "!":
                if operand_ty != "Bool":
                    raise TypeCheckError(
                        f"Unary '!' requires Bool, got {operand_ty} at {node.line}:{node.col}"
                    )
                node.ty = "Bool"
            return node.ty
        if isinstance(node, Binary):
            left_ty = self.check_expr(node.left, env) if node.left else "Unknown"
            right_ty = self.check_expr(node.right, env) if node.right else "Unknown"
            node.ty = self.check_binary(node.op, left_ty, right_ty, node)
            return node.ty
        if isinstance(node, Call):
            return self.check_call(node, env)
        if isinstance(node, IfExpr):
            cond_ty = self.check_expr(node.cond, env) if node.cond else "Unknown"
            if cond_ty != "Bool":
                raise TypeCheckError(
                    f"if condition must be Bool, got {cond_ty} at {node.line}:{node.col}"
                )
            then_ty = self.check_expr(node.then_expr, env) if node.then_expr else "Unknown"
            else_ty = self.check_expr(node.else_expr, env) if node.else_expr else "Unknown"
            if then_ty != else_ty:
                raise TypeCheckError(
                    f"if branches have different types {then_ty} and {else_ty} "
                    f"at {node.line}:{node.col}"
                )
            node.ty = then_ty
            return node.ty
        if isinstance(node, SumExpr):
            start_ty = self.check_expr(node.start, env) if node.start else "Unknown"
            end_ty = self.check_expr(node.end, env) if node.end else "Unknown"
            if start_ty != "Int" or end_ty != "Int":
                raise TypeCheckError(
                    f"sum bounds must be Int, got {start_ty} and {end_ty} "
                    f"at {node.line}:{node.col}"
                )
            local_env = dict(env)
            local_env[node.var_name] = "Int"
            body_ty = self.check_expr(node.body, local_env) if node.body else "Unknown"
            if body_ty not in {"Int", "Float"}:
                raise TypeCheckError(
                    f"sum body must be numeric, got {body_ty} at {node.line}:{node.col}"
                )
            node.ty = body_ty
            return node.ty
        if isinstance(node, Block):
            local_env = dict(env)
            for stmt in node.statements:
                self.check_statement(stmt, local_env)
            if node.final_expr is None:
                node.ty = "Unit"
            else:
                node.ty = self.check_expr(node.final_expr, local_env)
            return node.ty
        raise TypeCheckError(f"Unsupported expression {type(node).__name__}")

    def check_binary(self, op: str, left: str, right: str, node: Node) -> str:
        if op in {"+", "-", "*"}:
            if left in {"Int", "Float"} and right in {"Int", "Float"}:
                return "Float" if "Float" in {left, right} else "Int"
        elif op == "/":
            if left in {"Int", "Float"} and right in {"Int", "Float"}:
                return "Float"
        elif op in {"<", "<=", ">", ">="}:
            if left == right and left in {"Int", "Float", "String"}:
                return "Bool"
        elif op in {"==", "!="}:
            if left == right:
                return "Bool"
        elif op in {"&&", "||"}:
            if left == right == "Bool":
                return "Bool"
        raise TypeCheckError(
            f"Operator {op!r} is not defined for {left} and {right} at {node.line}:{node.col}"
        )

    def check_call(self, node: Call, env: dict[str, str]) -> str:
        if not isinstance(node.func, Var):
            raise TypeCheckError(
                f"Only named function calls are supported at {node.line}:{node.col}"
            )
        name = node.func.name
        if name not in self.functions:
            raise TypeCheckError(
                f"Unknown function {name!r} at {node.line}:{node.col}"
            )
        param_types, return_ty = self.functions[name]
        if len(node.args) != len(param_types):
            raise TypeCheckError(
                f"Function {name!r} expects {len(param_types)} arguments, "
                f"got {len(node.args)} at {node.line}:{node.col}"
            )
        for idx, (arg, expected) in enumerate(zip(node.args, param_types), start=1):
            actual = self.check_expr(arg, env)
            if actual != expected:
                raise TypeCheckError(
                    f"Argument {idx} of {name!r} expects {expected}, got {actual} "
                    f"at {arg.line}:{arg.col}"
                )
        node.func.ty = f"Func[{', '.join(param_types)}, {return_ty}]"
        node.ty = return_ty
        return node.ty


def typecheck(program: Program) -> Program:
    return TypeChecker().check(program)
