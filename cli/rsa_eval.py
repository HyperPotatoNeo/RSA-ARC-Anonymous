import argparse
import logging
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional
import json

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Add project root to sys.path to allow importing arc_agi_benchmarking
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from arc_agi_benchmarking.adapters.gemini import GeminiAdapter
# Modified system prompt for RSA
from src.arc_agi_benchmarking.prompts.prompt_manager import convert_task_pairs_to_prompt
from arc_agi_benchmarking.utils import (
    get_test_input_from_task,
    get_test_pairs_from_task,
    get_train_pairs_from_task,
    parse_and_validate_json,
    save_submission,
    submission_exists,
    validate_data,
)

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = "data/arc-agi/data/evaluation"
DEFAULT_SAVE_SUBMISSION_DIR = "submissions/arc_rsa"
DEFAULT_NUM_ATTEMPTS = 2
DEFAULT_RETRY_ATTEMPTS = 50
DEFAULT_CONFIG = "gemini-3-flash-preview-thinking-high"
DEFAULT_MAX_WORKERS = 50


def _resolve_task_ids(task_list_file: Optional[str], data_dir: str) -> List[str]:
    if task_list_file:
        with open(task_list_file, "r") as f:
            return [line.strip() for line in f if line.strip()]

    return [
        os.path.splitext(fname)[0]
        for fname in os.listdir(data_dir)
        if os.path.isfile(os.path.join(data_dir, fname)) and fname.endswith(".json")
    ]


def _strip_response_suffix(prompt: str) -> str:
    marker = "Your response:"
    idx = prompt.rfind(marker)
    if idx == -1:
        return prompt.strip()
    return prompt[:idx].rstrip()


def aggregate_prompt(base_prompt: str, candidate_answers: List[str]) -> str:
    prompt_body = _strip_response_suffix(base_prompt)
    parts = [
        "You are given an ARC puzzle with training examples and a test input.",
        "You are also provided several candidate solutions. Some candidates may be incorrect or incomplete. Analyze these carefully.",
        "Aggregate/consider all the candidates and use their help to produce the improved correct solution. If none are correct attempt a new strategy.",
        prompt_body,
        "",
        "CANDIDATE ANSWERS (may contain mistakes):",
    ]
    for i, cand in enumerate(candidate_answers, 1):
        if cand is None:
            cand_str = ""
        elif isinstance(cand, str):
            cand_str = cand.strip()
        else:
            cand_str = json.dumps(cand)
        parts.append(f"---- Candidate {i} ----\n{cand_str}")
    parts.append("Your response:")
    return "\n".join(parts)


def build_prompt(prompt: str, candidate_answers: Optional[List[str]]) -> str:
    if candidate_answers is None:
        return prompt
    return aggregate_prompt(prompt, candidate_answers)


def generate_candidates(A: Optional[List[str]], M: int, R: int) -> List[Optional[List[str]]]:
    if A is None:
        return [None for _ in range(M)]
    return [random.sample(A, R) for _ in range(M)]


def _get_raw_candidates(attempt_state: dict) -> Optional[List[Optional[str]]]:
    candidates = attempt_state.get("candidates") or []
    attempts = attempt_state.get("candidate_attempts") or []
    max_len = max(len(candidates), len(attempts))
    if max_len == 0:
        return None
    raw_candidates: List[Optional[str]] = []
    for idx in range(max_len):
        raw = None
        if idx < len(attempts):
            attempt = attempts[idx]
            if attempt is not None and attempt.metadata and attempt.metadata.choices:
                raw = attempt.metadata.choices[-1].message.content
        if raw is None and idx < len(candidates):
            raw = candidates[idx]
        raw_candidates.append(raw)
    return raw_candidates


def _parse_arc_answer(candidate: str) -> Optional[List[List[int]]]:
    try:
        return parse_and_validate_json(candidate)
    except Exception:
        return None


def _predict_worker(
    adapter: GeminiAdapter,
    prompt: str,
    task_id: str,
    pair_index: int,
    retry_attempts: int,
) -> Dict[str, Any]:
    for retry_num in range(retry_attempts):
        try:
            attempt = adapter.make_prediction(
                prompt=prompt,
                task_id=task_id,
                test_id=adapter.config,
                pair_index=pair_index,
            )
            raw_answer = attempt.answer
            if isinstance(raw_answer, str):
                parsed = parse_and_validate_json(raw_answer)
            else:
                parsed = raw_answer
            attempt.answer = parsed
            return {
                "attempt": attempt,
                "raw_answer": raw_answer,
                "parsed_answer": parsed,
                "status": "success",
            }
        except Exception:
            if retry_num == retry_attempts - 1:
                return {
                    "attempt": None,
                    "raw_answer": None,
                    "parsed_answer": None,
                    "status": "failed",
                }
    return {"status": "error"}


def _sample_and_save_submissions(
    data: List[dict],
    save_submission_dir: str,
    loop_idx: int,
    num_attempts: int,
) -> None:
    loop_dir = os.path.join(save_submission_dir, f"loop_{loop_idx}")
    task_attempts_by_task: Dict[str, List[dict]] = {}

    for problem in data:
        task_id = problem["task_id"]
        pair_index = problem["pair_index"]
        if task_id not in task_attempts_by_task:
            task_attempts_by_task[task_id] = []
        while len(task_attempts_by_task[task_id]) <= pair_index:
            task_attempts_by_task[task_id].append({})

        pair_attempts: Dict[str, Optional[dict]] = {}
        for attempt_idx in range(num_attempts):
            attempt_state = problem["attempt_states"][attempt_idx]
            candidates = attempt_state["candidates"] or []
            attempts = attempt_state["candidate_attempts"] or []
            parsed_candidates = attempt_state.get("candidate_parsed") or []

            if not candidates:
                pair_attempts[f"attempt_{attempt_idx + 1}"] = None
                continue

            choice_idx = random.randrange(len(candidates))
            completion_text = candidates[choice_idx]
            parsed_choice = (
                parsed_candidates[choice_idx]
                if choice_idx < len(parsed_candidates)
                else None
            )
            attempt = attempts[choice_idx] if choice_idx < len(attempts) else None

            if attempt is None or completion_text is None:
                pair_attempts[f"attempt_{attempt_idx + 1}"] = None
                continue

            answer = parsed_choice if parsed_choice is not None else _parse_arc_answer(completion_text)
            if answer is None:
                pair_attempts[f"attempt_{attempt_idx + 1}"] = None
                continue

            attempt.answer = answer
            attempt.correct = (answer == problem["gt"]) if problem["gt"] is not None else None
            pair_attempts[f"attempt_{attempt_idx + 1}"] = attempt.model_dump(mode="json")

        task_attempts_by_task[task_id][pair_index] = pair_attempts

    for task_id, task_attempts in task_attempts_by_task.items():
        save_submission(loop_dir, task_id, task_attempts)
        logger.info("Saved submission for %s to %s", task_id, loop_dir)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ARC evaluation with recursive aggregation using Gemini."
    )
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--task_list_file", type=str, default=None)
    parser.add_argument("--save_submission_dir", type=str, default=DEFAULT_SAVE_SUBMISSION_DIR)
    parser.add_argument("--overwrite_submission", action="store_true")
    parser.add_argument("--retry_attempts", type=int, default=DEFAULT_RETRY_ATTEMPTS)
    parser.add_argument("--max_workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--loops", type=int, default=10, help="Number of aggregation loops.")
    parser.add_argument("--k", type=int, default=4, help="Number of candidates sampled per aggregation.")
    parser.add_argument("--population", type=int, default=16, help="Number of candidates per problem each loop.")
    parser.add_argument("--num_attempts", type=int, default=DEFAULT_NUM_ATTEMPTS, help="Number of independent attempts per problem per loop.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for candidate sampling.")
    parser.add_argument("--log_level", type=str, default="INFO", help="Logging level.")

    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    random.seed(args.seed)

    task_ids = _resolve_task_ids(args.task_list_file, args.data_dir)
    if not task_ids:
        logger.error("No task IDs found.")
        return 1

    adapter = GeminiAdapter(args.config)

    data = []
    for task_id in task_ids:
        validate_data(args.data_dir, task_id)
        if args.save_submission_dir and submission_exists(args.save_submission_dir, task_id) and not args.overwrite_submission:
            logger.info("Submission exists for %s; skipping.", task_id)
            continue

        train_pairs = get_train_pairs_from_task(args.data_dir, task_id)
        test_input_pairs = get_test_input_from_task(args.data_dir, task_id)
        test_pairs = get_test_pairs_from_task(args.data_dir, task_id)

        for pair_index, pair in enumerate(test_input_pairs):
            orig_prompt = convert_task_pairs_to_prompt(train_pairs, pair)
            data.append(
                {
                    "task_id": task_id,
                    "pair_index": pair_index,
                    "orig_prompt": orig_prompt,
                    "gt": test_pairs[pair_index].output,
                    "attempt_states": [
                        {
                            "candidates": None,
                            "candidate_attempts": None,
                            "candidate_parsed": None,
                            "candidate_prompts": None,
                        }
                        for _ in range(args.num_attempts)
                    ],
                }
            )

    if not data:
        logger.warning("No prompts to evaluate after filtering. Exiting.")
        return 1

    start = time.perf_counter()

    for loop_idx in range(args.loops):
        logger.info("Running aggregation loop %s/%s", loop_idx + 1, args.loops)
        work_items = []

        for problem in data:
            for attempt_idx, attempt_state in enumerate(problem["attempt_states"]):
                candidate_sets = generate_candidates(
                    _get_raw_candidates(attempt_state),
                    args.population,
                    args.k,
                )
                attempt_state["candidates"] = [None for _ in range(args.population)]
                attempt_state["candidate_attempts"] = [None for _ in range(args.population)]
                attempt_state["candidate_prompts"] = [None for _ in range(args.population)]
                attempt_state["candidate_parsed"] = [None for _ in range(args.population)]

                for candidate_index, candidates in enumerate(candidate_sets):
                    prompt = build_prompt(problem["orig_prompt"], candidates)
                    attempt_state["candidate_prompts"][candidate_index] = prompt
                    work_items.append(
                        {
                            "problem": problem,
                            "attempt_idx": attempt_idx,
                            "candidate_index": candidate_index,
                            "prompt": prompt,
                        }
                    )

        total_queries = len(work_items)
        logger.info("Submitting %s Gemini requests.", total_queries)

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_item = {}
            for item in work_items:
                future = executor.submit(
                    _predict_worker,
                    adapter,
                    item["prompt"],
                    item["problem"]["task_id"],
                    item["problem"]["pair_index"],
                    args.retry_attempts,
                )
                future_to_item[future] = item

            for future in tqdm(
                as_completed(future_to_item),
                total=total_queries,
                desc=f"Loop {loop_idx + 1}/{args.loops}",
            ):
                item = future_to_item[future]
                res = future.result()
                attempt_idx = item["attempt_idx"]
                candidate_index = item["candidate_index"]
                problem = item["problem"]
                attempt_state = problem["attempt_states"][attempt_idx]
                attempt_state["candidates"][candidate_index] = res.get("raw_answer")
                attempt_state["candidate_attempts"][candidate_index] = res.get("attempt")
                attempt_state["candidate_parsed"][candidate_index] = res.get("parsed_answer")

        total_attempts = 0
        total_correct_attempts = 0
        total_pairs = 0
        total_pairs_correct = 0

        for problem in data:
            any_correct = False
            for attempt_state in problem["attempt_states"]:
                parsed_candidates = attempt_state.get("candidate_parsed") or []
                if not parsed_candidates:
                    continue
                correct_bools = [
                    bool(p == problem["gt"]) if problem["gt"] is not None and p is not None else False
                    for p in parsed_candidates
                ]
                total_attempts += len(parsed_candidates)
                total_correct_attempts += sum(correct_bools)
                any_correct = any_correct or any(correct_bools)
            total_pairs += 1
            total_pairs_correct += 1 if any_correct else 0

        attempt_acc = (total_correct_attempts / total_attempts) if total_attempts else 0
        pair_acc = (total_pairs_correct / total_pairs) if total_pairs else 0

        logger.info("Loop %s metrics:", loop_idx + 1)
        logger.info("Total API Queries:     %s", total_attempts)
        logger.info("Attempt Accuracy:      %.4f", attempt_acc)
        logger.info("Pair Accuracy (Any):   %.4f", pair_acc)

        if args.save_submission_dir:
            _sample_and_save_submissions(
                data=data,
                save_submission_dir=args.save_submission_dir,
                loop_idx=loop_idx,
                num_attempts=args.num_attempts,
            )

    if args.save_submission_dir:
        task_attempts_by_task: Dict[str, List[dict]] = {}
        for problem in data:
            task_id = problem["task_id"]
            pair_index = problem["pair_index"]

            if task_id not in task_attempts_by_task:
                task_attempts_by_task[task_id] = []
            while len(task_attempts_by_task[task_id]) <= pair_index:
                task_attempts_by_task[task_id].append({})

            pair_attempts: Dict[str, Optional[dict]] = {}
            for attempt_idx in range(args.num_attempts):
                attempt_state = problem["attempt_states"][attempt_idx]
                candidates = attempt_state["candidates"] or []
                attempts = attempt_state["candidate_attempts"] or []
                parsed_candidates = attempt_state.get("candidate_parsed") or []

                if not candidates:
                    pair_attempts[f"attempt_{attempt_idx + 1}"] = None
                    continue

                choice_idx = random.randrange(len(candidates))
                completion_text = candidates[choice_idx]
                parsed_choice = (
                    parsed_candidates[choice_idx]
                    if choice_idx < len(parsed_candidates)
                    else None
                )
                attempt = attempts[choice_idx] if choice_idx < len(attempts) else None

                if attempt is None or completion_text is None:
                    pair_attempts[f"attempt_{attempt_idx + 1}"] = None
                    continue

                answer = parsed_choice if parsed_choice is not None else _parse_arc_answer(completion_text)
                if answer is None:
                    pair_attempts[f"attempt_{attempt_idx + 1}"] = None
                    continue

                attempt.answer = answer
                attempt.correct = (answer == problem["gt"]) if problem["gt"] is not None else None
                pair_attempts[f"attempt_{attempt_idx + 1}"] = attempt.model_dump(mode="json")

            task_attempts_by_task[task_id][pair_index] = pair_attempts

        for task_id, task_attempts in task_attempts_by_task.items():
            save_submission(args.save_submission_dir, task_id, task_attempts)
            logger.info("Saved submission for %s to %s", task_id, args.save_submission_dir)

    elapsed = time.perf_counter() - start
    logger.info("Total time: %.2fs", elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
