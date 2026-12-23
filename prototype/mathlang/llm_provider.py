"""OpenAI-compatible LLM provider with local .env defaults and no dependencies.

【研究定位 / 中文注释】
autoformalize 闭环里负责"生成候选定理"的 LLM 后端，走 OpenAI Chat Completions
兼容协议（可指向 OpenAI / DeepSeek / 本地 vLLM 等）。纯标准库实现，无第三方依赖。

四个值得注意的设计：
  1. 配置来源：先读本地 .env（MATHLANG_LLM_BASE_URL / MATHLANG_LLM_MODEL /
     MAX_TOKENS / OPENAI_API_KEY），再用环境变量，最后才用默认值；process 里已有的
     环境变量优先，.env 用 setdefault 不覆盖——测试里设的模型会盖过 .env。
  2. prompt 明确要求完整 import Mathlib、准确类型、完整证明，且禁止
     sorry/admit/sorryAx；上一轮诊断会拼进 context 让 LLM 定点修复。
  3. 输出清洗：从 Markdown 代码块里抽出 Lean 源码，校验必须含 import Mathlib；
     超时/超大响应/结构非法都转成 LLMProviderError；finish_reason=length
     单独抛 LLMTruncationError，绝不把截断源码当作成功候选。
  4. 普通候选不自报置信度（confidence=None）；Critic 只依据真实结构检查，
     Lean 与后续语义审计才是正确性证据。
边界：unit test 主要是 mock transport，只一项本地 HTTP roundtrip；
未对真实 LLM 服务跑过端到端。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .autoformalize import Candidate


# 传输函数类型：默认 urllib.request.urlopen；测试注入 mock 走同一接口。
Transport = Callable[[Request, float], Any]

# 响应上限 2MB：防止异常服务返回巨量内容撑爆内存。
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_DEFAULT_MAX_TOKENS = 16384
_NETWORK_RETRY_LIMIT = 1
_SELF_CONSISTENCY_TEMPERATURE = 0.7
_SELF_CONSISTENCY_SEED_STRATEGY = "base_seed_plus_sample_index"
_LEAN_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_IMPORT_MATHLIB_RE = re.compile(r"(?m)^\s*import\s+Mathlib\s*$")
_BEARER_RE = re.compile(r"Bearer\s+[^\s,;\"']+", re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DOTENV_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"'}


class LLMProviderError(RuntimeError):
    """Raised when the LLM service cannot produce a usable Lean candidate."""


class LLMTruncationError(Exception):
    pass


def _parse_dotenv_value(raw_value: str, line_number: int) -> str:
    value = raw_value.strip()
    if not value.startswith(("'", '"')):
        return re.split(r"\s+#", value, maxsplit=1)[0].rstrip()

    quote = value[0]
    characters: list[str] = []
    escaped = False
    closing_index: int | None = None
    for index in range(1, len(value)):
        character = value[index]
        if character == quote and not escaped:
            closing_index = index
            break
        if quote == '"' and character == "\\" and not escaped:
            escaped = True
            continue
        if escaped:
            characters.append(_DOTENV_ESCAPES.get(character, "\\" + character))
            escaped = False
        else:
            characters.append(character)
    if closing_index is None or escaped:
        raise LLMProviderError(f"invalid quoted value in environment file at line {line_number}")
    remainder = value[closing_index + 1 :].strip()
    if remainder and not remainder.startswith("#"):
        raise LLMProviderError(f"invalid environment file entry at line {line_number}")
    return "".join(characters)


def _load_dotenv(env_file: str | os.PathLike[str] | None = None) -> None:
    """读本地 .env 作为默认配置，但用 setdefault——已存在的进程环境变量优先。
    这保证测试/CI 里显式设置的模型、密钥不会被用户的 .env 悄悄覆盖。"""

    configured_path = env_file if env_file is not None else os.environ.get("MATHLANG_ENV_FILE")
    path = (
        Path(configured_path).expanduser()
        if configured_path
        else Path(__file__).resolve().parents[1] / ".env"
    )
    if not path.exists():
        if configured_path:
            raise LLMProviderError(f"environment file not found: {path}")
        return
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        raise LLMProviderError(f"cannot read environment file: {path}") from None

    for line_number, raw_line in enumerate(contents.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^export\s+", "", line, count=1)
        name, separator, raw_value = line.partition("=")
        name = name.strip()
        if not separator or _ENV_KEY_RE.fullmatch(name) is None:
            raise LLMProviderError(f"invalid environment file entry at line {line_number}")
        value = _parse_dotenv_value(raw_value, line_number)
        os.environ.setdefault(name, value)


def _extract_lean_code(content: str) -> str:
    """Extract fenced Lean code, or accept an unfenced code-only response."""

    blocks = [match.group(1).strip() for match in _LEAN_BLOCK_RE.finditer(content)]
    if blocks:
        source = "\n\n".join(blocks).strip()
    else:
        opening = re.match(r"\s*```[^\n]*\n", content)
        source = content[opening.end() :].strip() if opening is not None else content.strip()
    if not source:
        raise LLMProviderError("LLM returned empty content")
    if _IMPORT_MATHLIB_RE.search(source) is None:
        raise LLMProviderError("LLM response must contain 'import Mathlib'")
    return source + "\n"


def _redact(message: str, api_key: str) -> str:
    redacted = message.replace(api_key, "<redacted>") if api_key else message
    redacted = _BEARER_RE.sub("Bearer <redacted>", redacted)
    return _SECRET_TOKEN_RE.sub("<redacted>", redacted)


def _is_network_timeout_error(error: LLMProviderError) -> bool:
    message = str(error).casefold()
    return "read operation timed out" in message or "timeout" in message


class LLMProvider:
    """OpenAI 兼容协议的候选生成后端：把 miniF2F 题交给 LLM，拿回 Lean 源码。

    构造时解析 api_key/base_url/model/max_tokens（.env → 环境变量 → 默认值），
    temperature=0 追求可复现；transport 可注入以便 mock 测试。
    """

    name = "openai_compatible_llm"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        env_file: str | os.PathLike[str] | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        transport: Transport | None = None,
        network_retry_limit: int = _NETWORK_RETRY_LIMIT,
    ) -> None:
        _load_dotenv(env_file)
        resolved_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        if not resolved_key.strip():
            raise LLMProviderError(
                f"API key is missing; set {api_key_env} in the environment or .env"
            )
        resolved_base_url = (
            base_url
            or os.environ.get("MATHLANG_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        parsed_url = urlsplit(resolved_base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise LLMProviderError("LLM base URL must be an absolute HTTP(S) URL")
        if parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
            raise LLMProviderError("LLM base URL must not contain credentials, query, or fragment")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_tokens is None:
            raw_max_tokens = os.environ.get("MAX_TOKENS", str(_DEFAULT_MAX_TOKENS))
            try:
                max_tokens = int(raw_max_tokens)
            except (TypeError, ValueError):
                raise LLMProviderError("MAX_TOKENS must be an integer") from None
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not -(2**63) <= seed < 2**63
        ):
            raise ValueError("seed must be a signed 64-bit integer or None")

        self._api_key = resolved_key.strip()
        self._base_url = resolved_base_url
        self._model = model or os.environ.get("MATHLANG_LLM_MODEL") or "gpt-4o"
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._seed = seed
        if (
            isinstance(network_retry_limit, bool)
            or not isinstance(network_retry_limit, int)
            or network_retry_limit < 0
        ):
            raise ValueError("network_retry_limit must be an integer >= 0")
        self._transport = transport or urlopen
        self._network_retry_limit = network_retry_limit
        self._total_tokens = 0
        self._network_retries = 0
        self._last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        # Cumulative usage across every request this provider has issued.
        # Consumers such as ``r5_runner._Settlement`` and
        # ``autoformalize._usage_snapshot`` read this to compute per-attempt or
        # per-unit deltas correctly even when a provider is shared across
        # several attempts, several units, or retried internally by
        # ``_send_with_network_retry``.  ``last_usage`` remains the
        # most-recent-request view; a failed send clears it, so ``usage_totals``
        # is what preserves the tokens actually billed before an error.
        self._usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self._last_usage_reported = False
        self._last_finish_reason: str | None = None
        self._last_prompt_sha256: str | None = None

    @property
    def model(self) -> str:
        """Resolved model identifier recorded by evaluation audits."""

        return self._model

    @property
    def seed(self) -> int | None:
        """Deterministic-sampling seed sent with each compatible API request."""

        return self._seed

    @property
    def self_consistency_temperature(self) -> float:
        """Non-greedy temperature used only for multi-sample calibration."""

        return _SELF_CONSISTENCY_TEMPERATURE

    @property
    def self_consistency_seed_strategy(self) -> str:
        """Describe how per-sample request seeds are derived for audit records."""

        return _SELF_CONSISTENCY_SEED_STRATEGY

    @property
    def max_tokens(self) -> int:
        """Resolved completion-token limit recorded by evaluation audits."""

        return self._max_tokens

    @property
    def network_retries(self) -> int:
        """Cumulative transport retries caused only by recognized network timeouts."""

        return self._network_retries

    @property
    def total_tokens(self) -> int:
        """Cumulative token usage reported by the API for this provider instance."""

        return self._total_tokens

    @property
    def last_usage(self) -> dict[str, int]:
        """Return a copy of the most recent response token usage."""

        return dict(self._last_usage)

    @property
    def usage_totals(self) -> dict[str, int]:
        """Cumulative usage across every request issued through this provider.

        Unlike :attr:`last_usage`, this survives failed requests (which reset
        ``_last_usage`` to zeros before the send) and internal network retries
        in :meth:`_send_with_network_retry`.  ``r5_runner._Settlement`` and
        ``autoformalize._usage_snapshot`` read this so their ``after − before``
        diffs reflect only the tokens billed inside the current unit.
        """

        return dict(self._usage_totals)

    @property
    def last_usage_reported(self) -> bool:
        """Whether the most recent response contained usable token usage fields."""

        return self._last_usage_reported

    @property
    def last_finish_reason(self) -> str | None:
        """Provider ``finish_reason`` verbatim from the most recent response."""

        return self._last_finish_reason

    @property
    def last_prompt_sha256(self) -> str | None:
        """SHA256 of the serialized ``messages`` payload from the latest send."""

        return self._last_prompt_sha256

    @property
    def endpoint(self) -> str:
        if self._base_url.endswith("/chat/completions"):
            return self._base_url
        return f"{self._base_url}/chat/completions"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return raw assistant text for non-Lean tasks such as semantic review."""

        return self._request_completion(system_prompt, user_prompt)

    def generate_lean(self, informal_statement: str) -> str:
        """Generate Lean 4 code from a mathematical statement using the requested prompt."""

        if not informal_statement.strip():
            raise ValueError("informal_statement must not be empty")
        system_prompt = (
            "你是一个顶尖的数学形式化专家。你的任务是将数学自然语言翻译为严谨的 "
            "Lean 4 代码。你只输出代码，不输出任何解释。"
        )
        user_prompt = (
            "请将以下数学陈述形式化为 Lean 4 代码。要求："
            "1. 必须包含 `import Mathlib`。"
            "2. 变量类型必须准确（如实数用 ℝ，自然数用 ℕ）。"
            "3. 不要使用 `sorry`，请尽量写出完整的证明。\n"
            f"数学陈述：{informal_statement}"
        )
        return self._request_lean(system_prompt, user_prompt)

    def repair_lean(
        self,
        informal_statement: str,
        failed_lean_code: str,
        lean_error_message: str,
    ) -> str:
        """Repair rejected Lean code with a strategy-C compiler-feedback prompt."""

        if not informal_statement.strip():
            raise ValueError("informal_statement must not be empty")
        system_prompt = (
            "你是一个顶尖的数学形式化专家。你生成的 Lean 4 代码刚刚被编译器拒绝了。"
            "你需要根据报错信息，精准修复代码。"
        )
        user_prompt = (
            "上一次你生成的 Lean 代码编译失败了。请根据下方的编译报错信息，修复并重新生成代码。\n"
            f"【原始数学陈述】：{informal_statement}\n"
            f"【你上一次生成的代码】：{failed_lean_code}\n"
            f"【Lean 4 编译器报错信息】：{lean_error_message}\n"
            "【修复要求】：1. 仔细阅读报错，检查是否有语法错误、类型不匹配、或者变量未绑定。"
            "2. 保持原有的数学语义不变，只修复形式化缺陷。"
            "3. 必须包含 `import Mathlib`。"
            "4. 只输出修复后的完整 Lean 代码，不要输出任何解释。"
        )
        return self._request_lean(system_prompt, user_prompt)

    def generate_lean_statement(
        self,
        informal_statement: str,
        source_span: str,
    ) -> str:
        """Return a complete Lean theorem with imports and a proof, without Markdown."""

        return self._generate_lean_statement(informal_statement, source_span, (), None)

    def _generate_lean_statement(
        self,
        informal_statement: str,
        source_span: str,
        diagnostics: Sequence[str],
        theorem_name: str | None,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        if not informal_statement.strip():
            raise ValueError("informal_statement must not be empty")
        prompt = (
            "你是一个数学形式化专家。请将以下数学陈述翻译为 Lean 4 定理。要求：\n"
            "1. 包含完整的 import Mathlib。\n"
            "2. 变量类型要准确（比如实数用 ℝ，自然数用 ℕ）。\n"
            "3. 给出完整定理签名和可验证的证明，禁止使用 sorry、admit 或 sorryAx。\n"
            "4. 只输出 Lean 4 代码，不要任何解释。\n"
            f"自然语言陈述：{informal_statement}"
        )
        context = f"原话位置：{source_span.strip() or '未提供'}"
        if theorem_name:
            context += f"\nLean theorem 标识符必须使用：{theorem_name}"
        if diagnostics:
            context += "\n上一轮验证诊断，请修复后再输出完整 Lean 4 代码：\n" + "\n".join(
                f"- {item}" for item in diagnostics
            )
        return self._request_lean(
            prompt,
            context,
            temperature=temperature,
            seed=seed,
        )

    def _request_lean(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Send one Chat Completions request and return clean Lean source."""

        return _extract_lean_code(
            self._request_completion(
                system_prompt,
                user_prompt,
                temperature=temperature,
                seed=seed,
            )
        )

    def _request_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Send a completion, retrying once only for recognized network timeouts."""

        for retry_index in range(_NETWORK_RETRY_LIMIT + 1):
            try:
                return self._request_completion_once(
                    system_prompt,
                    user_prompt,
                    temperature=temperature,
                    seed=seed,
                )
            except LLMProviderError as exc:
                if retry_index >= self._network_retry_limit or not _is_network_timeout_error(exc):
                    raise
                self._network_retries += 1
        raise AssertionError("unreachable network retry state")

    def _request_completion_once(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Send one Chat Completions request and return raw assistant text."""

        self._last_usage_reported = False
        self._last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self._last_finish_reason = None
        request_temperature = self._temperature if temperature is None else temperature
        request_seed = self._seed if seed is None else seed
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": request_temperature,
            "max_tokens": self._max_tokens,
        }
        if request_seed is not None:
            payload["seed"] = request_seed
        self._last_prompt_sha256 = hashlib.sha256(
            json.dumps(
                payload["messages"],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with self._transport(request, timeout=self._timeout) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            raise LLMProviderError(f"LLM API returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError) as exc:
            detail = _redact(str(exc), self._api_key)
            raise LLMProviderError(f"LLM API request failed: {detail}") from None

        if len(raw) > _MAX_RESPONSE_BYTES:
            raise LLMProviderError("LLM API response exceeded the size limit")
        try:
            data = json.loads(raw.decode("utf-8"))
            self._record_usage(data)
            choice = data["choices"][0]
            if not isinstance(choice, dict):
                raise TypeError("choice must be an object")
            finish_reason = choice.get("finish_reason")
            self._last_finish_reason = (
                finish_reason if isinstance(finish_reason, str) and finish_reason else None
            )
            if finish_reason == "length":
                raise LLMTruncationError(
                    "LLM output truncated due to max_tokens limit."
                )
            content = choice["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("LLM API returned an invalid response structure") from exc
        if not isinstance(content, str):
            raise LLMProviderError("LLM API returned non-text message content")
        return content

    def _record_usage(self, data: Any) -> None:
        self._last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self._last_usage_reported = False
        if not isinstance(data, dict) or not isinstance(data.get("usage"), dict):
            return
        usage = data["usage"]

        def token_count(name: str) -> int | None:
            value = usage.get(name)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
            return None

        prompt_tokens = token_count("prompt_tokens")
        completion_tokens = token_count("completion_tokens")
        total_tokens = token_count("total_tokens")
        if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
            total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        self._last_usage_reported = any(
            value is not None for value in (prompt_tokens, completion_tokens, total_tokens)
        )
        self._last_usage = {
            "prompt_tokens": prompt_tokens or 0,
            "completion_tokens": completion_tokens or 0,
            "total_tokens": total_tokens or 0,
        }
        self._total_tokens += total_tokens or 0
        # Mirror into the cumulative view used by consumers that need
        # per-unit or per-attempt deltas even across failed sends.
        self._usage_totals["prompt_tokens"] += prompt_tokens or 0
        self._usage_totals["completion_tokens"] += completion_tokens or 0
        self._usage_totals["total_tokens"] += total_tokens or 0

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        """Adapt one informal problem to the existing CandidateProvider seam."""

        return self._generate_candidate(problem, diagnostics)

    def generate_sample(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
        *,
        sample_index: int = 0,
    ) -> Candidate:
        """Generate one non-greedy, deterministically seeded calibration sample."""

        if (
            isinstance(sample_index, bool)
            or not isinstance(sample_index, int)
            or sample_index < 0
        ):
            raise ValueError("sample_index must be a non-negative integer")
        sample_seed = None
        if self._seed is not None:
            sample_seed = (self._seed + sample_index + 2**63) % 2**64 - 2**63
        return self._generate_candidate(
            problem,
            diagnostics,
            temperature=self.self_consistency_temperature,
            seed=sample_seed,
            sample_index=sample_index,
        )

    def _generate_candidate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str],
        *,
        temperature: float | None = None,
        seed: int | None = None,
        sample_index: int | None = None,
    ) -> Candidate:
        statement = str(problem.get("informal_statement", ""))
        source_span = str(problem.get("source_span", "miniF2F informal_statement"))
        source = self._generate_lean_statement(
            statement,
            source_span,
            diagnostics,
            str(problem.get("name", "")) or None,
            temperature=temperature,
            seed=seed,
        )
        notes = [
            "OpenAI-compatible LLM candidate; provider confidence not reported",
            "Generated without reference_lean, formal_statement, or formal_proof",
        ]
        if sample_index is not None:
            notes.append(
                "Self-consistency sample "
                f"{sample_index + 1}: temperature={self.self_consistency_temperature}, "
                f"seed_strategy={self.self_consistency_seed_strategy}"
            )
        if diagnostics:
            notes.append("Re-generation diagnostics: " + "; ".join(diagnostics))
        return Candidate(
            source=source,
            confidence=None,
            provider=self.name,
            notes=notes,
            confidence_source="not_reported",
        )
