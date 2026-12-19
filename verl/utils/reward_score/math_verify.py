# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from functools import partial
from itertools import product
from typing import Literal, NamedTuple, Optional, Tuple

import multiprocessing as mp
import numpy as np
import signal
from contextlib import contextmanager

from math_verify.errors import TimeoutException
from math_verify.grader import verify
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse


class GradingResult(NamedTuple):
    score: float
    status: Literal["ok", "no_box", "parse_error", "timeout", "exception"]

# -------------------- 进程内硬超时（仅 POSIX） --------------------
@contextmanager
def _time_limit(seconds: int):
    if not seconds or seconds <= 0:
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError("compute_score timed out")
    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

# -------------------- 解析 boxed --------------------
def extract_boxed_answer(s: str) -> Optional[str]:
    """提取最后一个 \\boxed{...} 的内容；未找到返回 None。支持花括号嵌套。"""
    needle = r"\boxed{"
    start = s.rfind(needle)
    if start == -1:
        return None
    i = start + len(needle)
    depth = 1
    n = len(s)
    while i < n:
        c = s[i]
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return s[start + len(needle):i].strip()
        i += 1
    return None

# -------------------- Scoring with explicit grading status --------------------
def compute_score_with_status(
    model_output: str, ground_truth: str, timeout_score: float = 0.0
) -> GradingResult:
    """Keep Math-Verify's reward semantics, but expose ungradable answers.

    The extraction configuration, string comparisons, and comparison order match
    math_metric. Only successfully parsed and error-free grading is SFT-eligible.
    A string-only parser fallback still receives its historical GRPO reward.
    """
    answer = extract_boxed_answer(model_output)
    if not answer:
        return GradingResult(float(timeout_score), "no_box")
    try:
        predictions = parse(
            "\\boxed{" + answer + "}",
            (ExprExtractionConfig(), LatexExtractionConfig()),
            raise_on_error=True,
        )
        golds = parse("\\boxed{" + ground_truth + "}", (LatexExtractionConfig(),), raise_on_error=True)
    except (TimeoutError, TimeoutException):
        return GradingResult(float(timeout_score), "timeout")
    except Exception:
        return GradingResult(float(timeout_score), "parse_error")

    if not golds:
        return GradingResult(float(timeout_score), "parse_error")
    parsed = all(any(not isinstance(value, str) for value in values) for values in (golds, predictions))
    status = "ok" if parsed else "parse_error"
    # Compare pairs separately so an exception on one pair does not suppress a
    # later match that the original verifier would have rewarded.
    for gold, prediction in product(golds, predictions):
        try:
            if verify(gold, prediction, 6, raise_on_error=True):
                return GradingResult(1.0, status)
        except (TimeoutError, TimeoutException):
            status = "timeout"
        except Exception:
            if status != "timeout":
                status = "exception"
    return GradingResult(0.0, status)


def compute_score(model_output: str, ground_truth: str, timeout_score: float = 0.0) -> float:
    """Retain the public scalar-score API for existing callers."""
    return compute_score_with_status(model_output, ground_truth, timeout_score).score

# -------------------- worker：在进程内做硬超时保护 --------------------
def _evaluation_worker(
    model_output: str,
    ground_truth: str,
    evaluation_func,
    timeout_score: float,
    inner_timeout_s: int,
) -> GradingResult:
    try:
        with _time_limit(inner_timeout_s):
            return evaluation_func(model_output, ground_truth, timeout_score=timeout_score)
    except (TimeoutError, TimeoutException):
        warnings.warn("Grading worker timed out")
        return GradingResult(float(timeout_score), "timeout")
    except Exception as e:
        warnings.warn(f"worker error: {e}")
        return GradingResult(float(timeout_score), "exception")

# -------------------- 并行入口（接口保持不变） --------------------
def parallel_compute_score(
    model_outputs: list,
    ground_truths: list,
    timeout: int = 20,
    num_processes: int = 32,
    *,
    timeout_score: float = 0.0,          # 新增可选参数：超时/异常的默认分（默认与 compute_score 一致）
    maxtasksperchild: int = 200,         # 每个子进程最多处理多少任务后自动重启（防止状态污染）
    start_method_priority: tuple = ("forkserver", "spawn"),  # 优先使用更稳的启动方式
    return_details: bool = False,
) -> list:
    """
    和你原来的接口/用法兼容；内部改为：
      - worker 内部 signal.alarm 做硬超时（inner_timeout_s = timeout-1）
      - 用 get_context(...) 创建 Pool（forkserver/spawn），不使用 with Pool
      - 超时样本直接记为 timeout_score，并重启池处理剩余任务
    """
    assert len(model_outputs) == len(ground_truths), "model_outputs 与 ground_truths 长度需一致"
    n = len(model_outputs)
    if n == 0:
        return []

    # 选择 mp 上下文（不改全局 start method）
    ctx = None
    for m in start_method_priority:
        try:
            ctx = mp.get_context(m)
            break
        except ValueError:
            continue
    if ctx is None:
        ctx = mp.get_context()  # fallback

    inner_timeout_s = max(1, int(timeout) - 1)

    tasks_to_process = list(enumerate(zip(model_outputs, ground_truths)))
    results = [None] * n
    worker_func = partial(
        _evaluation_worker,
        evaluation_func=compute_score_with_status,
        timeout_score=timeout_score,
        inner_timeout_s=inner_timeout_s,
    )

    # 主循环：直到所有结果填满
    while any(result is None for result in results):
        remaining_tasks: list[Tuple[int, Tuple[str, str]]] = [
            (i, args) for i, args in tasks_to_process if results[i] is None
        ]
        if not remaining_tasks:
            break

        # 创建池（不使用 with，便于我们在超时/异常时立即 terminate）
        pool = ctx.Pool(processes=num_processes, maxtasksperchild=maxtasksperchild)
        need_restart = False
        try:
            # 提交任务
            async_results = {
                idx: pool.apply_async(worker_func, args=task_args)
                for idx, task_args in remaining_tasks
            }

            # 逐个取回；一旦某个任务外层 get 超时，标记重启（同时给该样本 timeout_score）
            for idx, res in async_results.items():
                try:
                    results[idx] = res.get(timeout=timeout)
                except ctx.TimeoutError:
                    warnings.warn(f"Timeout on index {idx}; will restart pool. Marking timeout_score.")
                    results[idx] = GradingResult(float(timeout_score), "timeout")
                    need_restart = True
                    break
                except Exception as e:
                    warnings.warn(f"Error retrieving result at index {idx}: {e}; set timeout_score.")
                    results[idx] = GradingResult(float(timeout_score), "exception")

            # 如果中途出现超时，终止池子，下一轮只处理剩余样本
            if need_restart:
                try:
                    pool.terminate()
                finally:
                    pool.join()
                continue

            # 正常收尾
            pool.close()
            pool.join()

        finally:
            # 双保险：任何异常路径都尽量释放进程
            try:
                pool.terminate()
                pool.join()
            except Exception:
                pass

    scores = [result.score for result in results]
    # （可选）输出简单统计
    try:
        print("Length of results:", len(results))
        print("Mean score original:", float(np.mean(scores)))
        print("Max/Min score original:", float(np.max(scores)), float(np.min(scores)))
    except Exception:
        pass

    return results if return_details else scores
