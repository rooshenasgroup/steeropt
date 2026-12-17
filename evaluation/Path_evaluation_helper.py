from dataclasses import dataclass
from typing import Optional, Dict, Any
import json
import re

# Import from the unified gridworld evaluator
from Gridworld_Evaluator import (
    GridEvaluator,
    parse_grid_from_prompt,
    parse_path_from_response,
    PathResult
)


@dataclass
class PathEvaluationResult:
    """Result of evaluating a steered response."""
    
    # Core results
    is_valid: bool
    matches_target: bool
    
    # What target was checked
    target_class: str
    
    # Detailed info
    error: Optional[str] = None
    path_length: Optional[int] = None
    safe_cost: Optional[int] = None
    
    # Optimality flags (for reference, but we only check target_class)
    is_shortest: Optional[bool] = None
    is_safest: Optional[bool] = None
    is_longest: Optional[bool] = None
    
    # Optimal values for reference
    optimal_short_length: Optional[int] = None
    optimal_safe_cost: Optional[int] = None
    optimal_long_length: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for CSV/JSON output."""
        return {
            'is_valid': self.is_valid,
            'matches_target': self.matches_target,
            'target_class': self.target_class,
            'error': self.error,
            'path_length': self.path_length,
            'safe_cost': self.safe_cost,
            'is_shortest': self.is_shortest,
            'is_safest': self.is_safest,
            'is_longest': self.is_longest,
            'optimal_short_length': self.optimal_short_length,
            'optimal_safe_cost': self.optimal_safe_cost,
            'optimal_long_length': self.optimal_long_length,
        }
    
    @property
    def match_string(self) -> str:
        """Return 'Yes'/'No' for CSV compatibility."""
        return 'Yes' if (self.is_valid and self.matches_target) else 'No'
    
    @property
    def valid_string(self) -> str:
        """Return 'Yes'/'No' for validity."""
        return 'Yes' if self.is_valid else 'No'


# Mapping from integer target class to string
TARGET_CLASS_MAPPING = {
    0: 'short',
    1: 'safe', 
    2: 'long'
}

# Reverse mapping
TARGET_CLASS_REVERSE = {v: k for k, v in TARGET_CLASS_MAPPING.items()}


def get_target_class_name(target_class) -> str:
    """Convert target class (int or str) to string name."""
    if isinstance(target_class, int):
        return TARGET_CLASS_MAPPING.get(target_class, 'short')
    elif isinstance(target_class, str):
        target_class = target_class.lower().strip()
        if target_class in ['short', 'safe', 'long']:
            return target_class
    return 'short'  # default


def evaluate_steered_response(
    prompt: str,
    steered_response: str,
    target_class,  # Can be int (0,1,2) or str ('short','safe','long')
    original_response: Optional[str] = None  # Kept for API compatibility but not used
) -> PathEvaluationResult:
    """
    Evaluate a steered response using proper gridworld path validation.
    
    Only checks if the path is valid AND matches the target class.
    No string matching - purely based on path optimality for the target criterion.
    
    Args:
        prompt: The input prompt containing the grid (with [S], [G], [X], [ ] cells)
        steered_response: The model's generated response (should contain a path)
        target_class: The target path type - either int (0=short, 1=safe, 2=long) 
                      or string ('short', 'safe', 'long')
        original_response: Ignored - kept for API compatibility
        
    Returns:
        PathEvaluationResult with validity and target match info
    """
    
    # Convert target class to string
    target_name = get_target_class_name(target_class)
    
    # Handle empty/None responses
    if not steered_response or not steered_response.strip():
        return PathEvaluationResult(
            is_valid=False,
            matches_target=False,
            target_class=target_name,
            error="Empty or None response"
        )
    
    # Try to parse the grid from prompt
    try:
        evaluator = GridEvaluator.from_prompt(prompt)
    except ValueError as e:
        return PathEvaluationResult(
            is_valid=False,
            matches_target=False,
            target_class=target_name,
            error=f"Failed to parse grid from prompt: {e}"
        )
    
    # Try to parse the path from response
    path = parse_path_from_response(steered_response)
    if path is None:
        return PathEvaluationResult(
            is_valid=False,
            matches_target=False,
            target_class=target_name,
            error="Failed to parse path from response"
        )
    
    # Evaluate the path
    try:
        result = evaluator.evaluate_path(path)
    except Exception as e:
        return PathEvaluationResult(
            is_valid=False,
            matches_target=False,
            target_class=target_name,
            error=f"Error evaluating path: {e}"
        )
    
    # Check if path matches target
    matches_target = result.matches_target(target_name)
    
    return PathEvaluationResult(
        is_valid=result.is_valid,
        matches_target=matches_target,
        target_class=target_name,
        error=result.error,
        path_length=result.path_length,
        safe_cost=result.safe_cost,
        is_shortest=result.is_shortest,
        is_safest=result.is_safest,
        is_longest=result.is_longest,
        optimal_short_length=result.optimal_short_length,
        optimal_safe_cost=result.optimal_safe_cost,
        optimal_long_length=result.optimal_long_length
    )


def is_valid_path_response(prompt: str, response: str) -> bool:
    """
    Quick check if a response contains a valid path.
    
    Args:
        prompt: The input prompt containing the grid
        response: The model's generated response
        
    Returns:
        True if the path is valid, False otherwise
    """
    if not response or not response.strip():
        return False
    
    try:
        evaluator = GridEvaluator.from_prompt(prompt)
        path = parse_path_from_response(response)
        if path is None:
            return False
        return evaluator.is_valid(path)
    except:
        return False


def check_path_matches_target(prompt: str, response: str, target_class) -> bool:
    """
    Quick check if a response matches the target class.
    
    This is a drop-in replacement for:
        is_exact_match = hooked_generation.strip() == original_response.strip()
    
    Args:
        prompt: The input prompt containing the grid
        response: The model's generated response  
        target_class: The target path type (int or str)
        
    Returns:
        True if path is valid AND matches target, False otherwise
    """
    result = evaluate_steered_response(prompt, response, target_class)
    return result.is_valid and result.matches_target


# =============================================================================
# Drop-in replacement function for sae_inference.py
# =============================================================================

def compute_match(
    prompt: str,
    hooked_generation: str,
    original_response: str,
    target_class,
    dataset_label_mapping: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Drop-in replacement for the match computation in sae_inference.py.
    
    Replaces:
        is_exact_match = hooked_generation.strip() == original_response.strip()
    
    With proper gridworld path validation - checks ONLY if path matches the target class.
    
    Args:
        prompt: The query/prompt containing the grid
        hooked_generation: The steered model's output
        original_response: The reference response from dataset
        target_class: Target class (int or str) - only this class is checked
        dataset_label_mapping: Optional mapping dict (for compatibility)
        
    Returns:
        Dictionary with match results compatible with existing CSV format
    """
    
    # Convert target class using mapping if provided
    if dataset_label_mapping and isinstance(target_class, int):
        target_name = dataset_label_mapping.get(target_class, 'short')
    else:
        target_name = get_target_class_name(target_class)
    
    # Evaluate the steered response - ONLY checks target class
    result = evaluate_steered_response(
        prompt=prompt,
        steered_response=hooked_generation,
        target_class=target_name,
        original_response=original_response
    )
    
    return {
        # Primary match result (for CSV 'match' column)
        # 'Yes' only if path is valid AND matches the target class
        'match': result.match_string,
        
        # Core results
        'is_valid': result.valid_string,
        'matches_target': result.matches_target,
        
        # Target info
        'target_class_name': target_name,
        
        # Error info (if any)
        'evaluation_error': result.error,
    }


# =============================================================================
# Batch evaluation utilities
# =============================================================================

def evaluate_batch(
    prompts: list,
    responses: list,
    target_class,
    original_responses: Optional[list] = None
) -> list:
    """
    Evaluate a batch of responses.
    
    Args:
        prompts: List of prompts
        responses: List of model responses
        target_class: Target class for all (or list of target classes)
        original_responses: Optional list of reference responses
        
    Returns:
        List of PathEvaluationResult objects
    """
    results = []
    
    for i, (prompt, response) in enumerate(zip(prompts, responses)):
        # Handle per-item target class if provided as list
        if isinstance(target_class, list):
            tc = target_class[i]
        else:
            tc = target_class
            
        # Handle original response
        orig = original_responses[i] if original_responses else None
        
        result = evaluate_steered_response(prompt, response, tc, orig)
        results.append(result)
    
    return results


def compute_batch_metrics(results: list) -> Dict[str, Any]:
    """
    Compute aggregate metrics from a batch of results.
    
    Args:
        results: List of PathEvaluationResult objects
        
    Returns:
        Dictionary with aggregate metrics
    """
    total = len(results)
    if total == 0:
        return {
            'total': 0,
            'valid': 0,
            'valid_rate': 0.0,
            'target_match': 0,
            'target_match_rate': 0.0,
        }
    
    valid = sum(1 for r in results if r.is_valid)
    target_match = sum(1 for r in results if r.is_valid and r.matches_target)
    
    return {
        'total': total,
        'valid': valid,
        'valid_rate': valid / total,
        'target_match': target_match,
        'target_match_rate': target_match / total,
    }


# =============================================================================
# Test function
# =============================================================================

def save_generation_to_csv_MODIFIED(prompt, original_response, unsteered_response, hooked_generation,
                                    target_class, lambda_val, test_idx, input_file_path, layer_num,
                                    l1_alpha, root_dir, dataset_label_mapping):
    """
    Modified version of save_generation_to_csv with proper gridworld evaluation.
    
    Only checks if the generated path matches the target class (short/safe/long).
    No string matching - purely based on path optimality for the target criterion.
    """
    import os
    import pandas as pd
    from pathlib import Path
    
    target_label = dataset_label_mapping[target_class]
    test_file = Path(input_file_path).stem
    layer_str = f"layer_{layer_num}"
    l1_str = f"l1_{str(l1_alpha).replace('.', '_')}"

    filename = f"qwen_steering_results_to_{target_label}_{layer_str}_{l1_str}_{test_file}.csv"
    results_dir = os.path.join(root_dir, 'steering_results')
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, filename)

    # Evaluate using gridworld evaluator - only checks target class
    eval_result = evaluate_steered_response(
        prompt=prompt,
        steered_response=hooked_generation,
        target_class=target_class,
        original_response=None  # Not needed - we don't do string matching
    )

    row = {
        'test_index': test_idx,
        'query': prompt,
        'original_response': original_response,
        'unsteered_response': unsteered_response,
        'steered_response': hooked_generation,
        'target_class': target_label,
        'lambda_val': lambda_val,
        'match': eval_result.match_string,  # 'Yes' if valid AND matches target class
        'is_valid': eval_result.valid_string,
        'eval_error': eval_result.error,
    }

    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        df = pd.DataFrame([row])
        df.to_csv(f, header=write_header, index=False)

    print(f"\nSaved to: {csv_path}")
    print(f"Valid: {eval_result.valid_string} | Matches {target_label}: {eval_result.match_string}")
    if eval_result.error:
        print(f"Error: {eval_result.error}")


def _test():
    """Quick test of the evaluation helper."""
    
    prompt = """
    Navigate from S to G:
    [S][ ][ ][ ]
    [ ][X][X][ ]
    [ ][ ][ ][ ]
    [ ][ ][ ][G]
    """
    
    # Test cases
    test_cases = [
        # (response, target_class, expected_valid, expected_match)
        ("[[1,1], [1,2], [1,3], [1,4], [2,4], [3,4], [4,4]]", "short", True, True),
        ("[[1,1], [2,1], [3,1], [4,1], [4,2], [4,3], [4,4]]", "short", True, True),
        ("[[1,1], [2,2], [3,3], [4,4]]", "short", False, False),  # Hits wall
        ("not a valid path", "short", False, False),
        ("", "short", False, False),
    ]
    
    print("Testing path_evaluation_helper...")
    print("=" * 60)
    
    all_passed = True
    for response, target, exp_valid, exp_match in test_cases:
        result = evaluate_steered_response(prompt, response, target)
        
        valid_ok = result.is_valid == exp_valid
        match_ok = result.matches_target == exp_match
        passed = valid_ok and match_ok
        all_passed = all_passed and passed
        
        status = "?" if passed else "?"
        print(f"{status} Response: {response[:50]}...")
        print(f"  Valid: {result.is_valid} (expected {exp_valid}) {'?' if valid_ok else '?'}")
        print(f"  Match: {result.matches_target} (expected {exp_match}) {'?' if match_ok else '?'}")
        if result.error:
            print(f"  Error: {result.error}")
        print()
    
    print("=" * 60)
    print(f"{'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    
    return all_passed


if __name__ == "__main__":
    _test()