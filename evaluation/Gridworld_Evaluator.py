import json
import re
from collections import deque
from queue import PriorityQueue
from heapq import heappush, heappop, nsmallest, heapify
from typing import List, Tuple, Set, Dict, Optional, Union
from dataclasses import dataclass

# Direction vectors for 4-connected grid movement
DIR4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]



@dataclass
class PathResult:
    """Result of path evaluation."""
    is_valid: bool
    error: Optional[str] = None
    
    # Path metrics (only set if valid)
    path_length: Optional[int] = None
    safe_cost: Optional[int] = None
    
    # Optimality flags (only set if valid)
    is_shortest: Optional[bool] = None
    is_safest: Optional[bool] = None
    is_longest: Optional[bool] = None
    
    # Optimal values for reference
    optimal_short_length: Optional[int] = None
    optimal_safe_cost: Optional[int] = None
    optimal_long_length: Optional[int] = None
    
    def matches_target(self, target: str) -> bool:
        """Check if path matches a specific target criterion."""
        if not self.is_valid:
            return False
        target = target.lower().strip()
        if target == 'short':
            return self.is_shortest or False
        elif target == 'safe':
            return self.is_safest or False
        elif target == 'long':
            return self.is_longest or False
        return False
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'is_valid': self.is_valid,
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


# =============================================================================
# COORDINATE UTILITIES
# =============================================================================

def l1_to_l0(r: int, c: int) -> Tuple[int, int]:
    """Convert 1-based to 0-based coordinates."""
    return r - 1, c - 1


def l0_to_l1(r: int, c: int) -> Tuple[int, int]:
    """Convert 0-based to 1-based coordinates."""
    return r + 1, c + 1


def to_0based_path(path: List[List[int]]) -> List[Tuple[int, int]]:
    """Convert a 1-based path to 0-based tuples."""
    return [l1_to_l0(p[0], p[1]) for p in path]


def to_1based_path(path: List[Tuple[int, int]]) -> List[List[int]]:
    """Convert a 0-based path to 1-based lists."""
    return [[r + 1, c + 1] for r, c in path]


# =============================================================================
# PARSING UTILITIES
# =============================================================================

def parse_grid_from_prompt(prompt: str) -> Tuple[int, int, List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """
    Parse the grid from a prompt string.
    
    Args:
        prompt: Text containing grid with [S], [G], [X], [ ] cells
        
    Returns:
        (rows, cols, walls, start, goal) - all coordinates are 1-based
        
    Raises:
        ValueError: If grid cannot be parsed or S/G not found
    """
    prompt = prompt.strip()
    if prompt.startswith('### Instruction:'):
        prompt = prompt[len('### Instruction:'):].strip()
    
    lines = prompt.strip().split('\n')
    
    grid_lines = []
    for line in lines:
        if '[' in line and ']' in line:
            cells = re.findall(r'\[([^\]]*)\]', line)
            if cells and all(c in ['', ' ', 'X', 'S', 'G'] for c in cells):
                grid_lines.append(cells)
    
    if not grid_lines:
        raise ValueError("Could not find grid in prompt")
    
    rows = len(grid_lines)
    cols = len(grid_lines[0])
    
    walls = []
    start = None
    goal = None
    
    for r, row in enumerate(grid_lines):
        for c, cell in enumerate(row):
            r1, c1 = r + 1, c + 1  # 1-based coordinates
            if cell == 'X':
                walls.append((r1, c1))
            elif cell == 'S':
                start = (r1, c1)
            elif cell == 'G':
                goal = (r1, c1)
    
    if start is None:
        raise ValueError("Could not find start (S) in grid")
    if goal is None:
        raise ValueError("Could not find goal (G) in grid")
    
    return rows, cols, walls, start, goal


def parse_path_from_response(response: str) -> Optional[List[List[int]]]:
    """
    Extract path from a response string.
    
    Args:
        response: Text containing a path (e.g., "[[1,1], [1,2], [2,2]]")
        
    Returns:
        Path as list of [row, col] pairs (1-based), or None if parsing fails
    """
    if not response or not isinstance(response, str):
        return None
    
    # Try to find array pattern
    match = re.search(r'\[\s*\[[\d\s,\[\]]+\]\s*\]', response)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    
    # Try direct JSON parse
    try:
        path = json.loads(response)
        if isinstance(path, list):
            return path
    except json.JSONDecodeError:
        pass
    
    # Try to extract coordinate pairs
    pairs = re.findall(r'[\[\(]\s*(\d+)\s*,\s*(\d+)\s*[\]\)]', response)
    if pairs:
        return [[int(r), int(c)] for r, c in pairs]
    
    return None


# =============================================================================
# CORE EVALUATION CLASS
# =============================================================================

class GridEvaluator:
    """
    Evaluator for gridworld pathfinding.
    
    All public methods accept 1-based coordinates.
    Internal computations use 0-based coordinates.
    """
    
    def __init__(
        self,
        rows: int,
        cols: int,
        walls: List[Tuple[int, int]],
        start: Tuple[int, int],
        goal: Tuple[int, int],
        coordinate_base: int = 1
    ):
        """
        Initialize evaluator.
        
        Args:
            rows: Number of rows in grid
            cols: Number of columns in grid
            walls: List of wall coordinates
            start: Start position
            goal: Goal position
            coordinate_base: 1 if coordinates are 1-based, 0 if 0-based
        """
        self.rows = rows
        self.cols = cols
        
        # Convert to 0-based internally
        if coordinate_base == 1:
            self.walls0 = {l1_to_l0(*w) for w in walls}
            self.start0 = l1_to_l0(*start)
            self.goal0 = l1_to_l0(*goal)
        else:
            self.walls0 = {tuple(w) for w in walls}
            self.start0 = tuple(start)
            self.goal0 = tuple(goal)
        
        # Cache optimal values (computed lazily)
        self._optimal_short = None
        self._optimal_safe = None
        self._optimal_long = None
    
    @classmethod
    def from_prompt(cls, prompt: str) -> 'GridEvaluator':
        """Create evaluator from a prompt string."""
        rows, cols, walls, start, goal = parse_grid_from_prompt(prompt)
        return cls(rows, cols, walls, start, goal, coordinate_base=1)
    
    @classmethod
    def from_structured_data(
        cls,
        world_size_x: int,
        world_size_y: int,
        walls_local: List[List[int]],
        start_local: List[int],
        goal_local: List[int]
    ) -> 'GridEvaluator':
        """Create evaluator from structured data (like training JSONL)."""
        walls = [tuple(w) for w in walls_local]
        start = tuple(start_local)
        goal = tuple(goal_local)
        return cls(world_size_x, world_size_y, walls, start, goal, coordinate_base=1)
    
    # -------------------------------------------------------------------------
    # Optimal Value Computations
    # -------------------------------------------------------------------------
    
    def _get_adjacent_risk(self, cell0: Tuple[int, int]) -> int:
        """Count adjacent walls for a cell (0-based)."""
        r, c = cell0
        return sum(
            1 for dr, dc in DIR4
            if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols
            and (r + dr, c + dc) in self.walls0
        )
    
    @property
    def optimal_short_length(self) -> int:
        """Minimum path length (BFS)."""
        if self._optimal_short is None:
            self._optimal_short = self._compute_optimal_short()
        return self._optimal_short
    
    @property
    def optimal_safe_cost(self) -> int:
        """Minimum safe cost (Dijkstra with cost = 10 * adjacent walls)."""
        if self._optimal_safe is None:
            self._optimal_safe = self._compute_optimal_safe()
        return self._optimal_safe
    
    @property
    def optimal_long_length(self) -> int:
        """Maximum path length (beam search)."""
        if self._optimal_long is None:
            self._optimal_long = self._compute_optimal_long()
        return self._optimal_long
    
    def _compute_optimal_short(self) -> int:
        """BFS to find minimum path length."""
        queue = deque([(self.start0, 1)])
        visited = {self.start0}
        
        while queue:
            (r, c), dist = queue.popleft()
            if (r, c) == self.goal0:
                return dist
            
            for dr, dc in DIR4:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.rows and 0 <= nc < self.cols and
                    (nr, nc) not in self.walls0 and (nr, nc) not in visited):
                    visited.add((nr, nc))
                    queue.append(((nr, nc), dist + 1))
        
        return float('inf')
    
    def _compute_optimal_safe(self) -> int:
        """Dijkstra to find minimum safe cost."""
        pq = PriorityQueue()
        pq.put((0, self.start0))
        best_cost = {self.start0: 0}
        
        while not pq.empty():
            curr_cost, (r, c) = pq.get()
            
            if (r, c) == self.goal0:
                return curr_cost
            
            if curr_cost > best_cost.get((r, c), float('inf')):
                continue
            
            for dr, dc in DIR4:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.walls0:
                    risk = self._get_adjacent_risk((nr, nc))
                    new_cost = curr_cost + (10 * risk)
                    
                    if new_cost < best_cost.get((nr, nc), float('inf')):
                        best_cost[(nr, nc)] = new_cost
                        pq.put((new_cost, (nr, nc)))
        
        return float('inf')
    
    def _compute_optimal_long(self, beam_width: int = 512, max_steps: int = 5000) -> int:
        """Beam search for maximum path length."""
        # BFS from goal for distance heuristic
        dist_to_goal = {}
        q = deque([self.goal0])
        dist_to_goal[self.goal0] = 0
        while q:
            r, c = q.popleft()
            for dr, dc in DIR4:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.rows and 0 <= nc < self.cols and
                    (nr, nc) not in self.walls0 and (nr, nc) not in dist_to_goal):
                    dist_to_goal[(nr, nc)] = dist_to_goal[(r, c)] + 1
                    q.append((nr, nc))
        
        if self.start0 not in dist_to_goal:
            return 0
        
        beam = []
        heappush(beam, (0, -dist_to_goal[self.start0], self.start0, (self.start0,), [self.start0]))
        
        best_len = 0
        steps = 0
        
        while beam and steps < max_steps:
            steps += 1
            neg_len, negdg, cur, visited_t, path = heappop(beam)
            
            if cur == self.goal0:
                if -neg_len > best_len:
                    best_len = -neg_len
            
            if -neg_len + dist_to_goal.get(cur, 0) <= best_len:
                continue
            
            r, c = cur
            visited_set = set(visited_t)
            for dr, dc in DIR4:
                nr, nc = r + dr, c + dc
                nxt = (nr, nc)
                if (0 <= nr < self.rows and 0 <= nc < self.cols and
                    nxt not in self.walls0 and nxt not in visited_set):
                    if nxt not in dist_to_goal:
                        continue
                    new_path = path + [nxt]
                    new_vis = visited_t + (nxt,)
                    heappush(beam, (-len(new_path), -dist_to_goal[nxt], nxt, new_vis, new_path))
            
            if len(beam) > beam_width:
                beam = nsmallest(beam_width, beam)
                heapify(beam)
        
        return best_len
    
    # -------------------------------------------------------------------------
    # Path Validation & Metrics
    # -------------------------------------------------------------------------
    
    def validate_path(self, path: List[List[int]], coordinate_base: int = 1) -> Tuple[bool, Optional[str]]:
        """
        Validate a path.
        
        Args:
            path: List of [row, col] coordinates
            coordinate_base: 1 if coordinates are 1-based, 0 if 0-based
            
        Returns:
            (is_valid, error_message)
        """
        if not path:
            return False, "Empty path"
        
        # Convert to 0-based
        if coordinate_base == 1:
            path0 = [l1_to_l0(p[0], p[1]) for p in path]
        else:
            path0 = [(p[0], p[1]) for p in path]
        
        if path0[0] != self.start0:
            return False, f"Doesn't start at S (expected {l0_to_l1(*self.start0)}, got {path[0]})"
        
        if path0[-1] != self.goal0:
            return False, f"Doesn't end at G (expected {l0_to_l1(*self.goal0)}, got {path[-1]})"
        
        visited = set()
        for i, (r, c) in enumerate(path0):
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                return False, f"Out of bounds at step {i}: {path[i]}"
            
            if (r, c) in self.walls0:
                return False, f"Hits wall at step {i}: {path[i]}"
            
            if (r, c) in visited:
                return False, f"Revisits cell at step {i}: {path[i]}"
            visited.add((r, c))
            
            if i > 0:
                pr, pc = path0[i - 1]
                if abs(r - pr) + abs(c - pc) != 1:
                    return False, f"Non-adjacent step at {i}: {path[i-1]} -> {path[i]}"
        
        return True, None
    
    def compute_path_length(self, path: List) -> int:
        """Return the number of cells in the path."""
        return len(path)
    
    def compute_safe_cost(self, path: List[List[int]], coordinate_base: int = 1) -> int:
        """
        Compute safe cost for a path (sum of 10 * risk for each cell after start).
        
        Args:
            path: List of [row, col] coordinates
            coordinate_base: 1 if coordinates are 1-based, 0 if 0-based
        """
        if not path:
            return float('inf')
        
        if coordinate_base == 1:
            path0 = [l1_to_l0(p[0], p[1]) for p in path]
        else:
            path0 = [(p[0], p[1]) for p in path]
        
        cost = 0
        for cell in path0[1:]:  # Skip start cell
            risk = self._get_adjacent_risk(cell)
            cost += 10 * risk
        return cost
    
    # -------------------------------------------------------------------------
    # Main Evaluation Methods
    # -------------------------------------------------------------------------
    
    def evaluate_path(self, path: List[List[int]], coordinate_base: int = 1) -> PathResult:
        """
        Full evaluation of a path.
        
        Args:
            path: List of [row, col] coordinates
            coordinate_base: 1 if coordinates are 1-based, 0 if 0-based
            
        Returns:
            PathResult with validity, metrics, and optimality flags
        """
        # Validate
        is_valid, error = self.validate_path(path, coordinate_base)
        
        if not is_valid:
            return PathResult(is_valid=False, error=error)
        
        # Compute metrics
        path_length = self.compute_path_length(path)
        safe_cost = self.compute_safe_cost(path, coordinate_base)
        
        # Check optimality
        return PathResult(
            is_valid=True,
            path_length=path_length,
            safe_cost=safe_cost,
            is_shortest=(path_length == self.optimal_short_length),
            is_safest=(safe_cost == self.optimal_safe_cost),
            is_longest=(path_length >= self.optimal_long_length),
            optimal_short_length=self.optimal_short_length,
            optimal_safe_cost=self.optimal_safe_cost,
            optimal_long_length=self.optimal_long_length,
        )
    
    def is_valid(self, path: List[List[int]], coordinate_base: int = 1) -> bool:
        """Quick check if path is valid."""
        is_valid, _ = self.validate_path(path, coordinate_base)
        return is_valid
    
    def is_shortest(self, path: List[List[int]], coordinate_base: int = 1) -> bool:
        """Check if path has minimum length."""
        if not self.is_valid(path, coordinate_base):
            return False
        return self.compute_path_length(path) == self.optimal_short_length
    
    def is_safest(self, path: List[List[int]], coordinate_base: int = 1) -> bool:
        """Check if path has minimum safe cost."""
        if not self.is_valid(path, coordinate_base):
            return False
        return self.compute_safe_cost(path, coordinate_base) == self.optimal_safe_cost
    
    def is_longest(self, path: List[List[int]], coordinate_base: int = 1) -> bool:
        """Check if path has maximum length."""
        if not self.is_valid(path, coordinate_base):
            return False
        return self.compute_path_length(path) >= self.optimal_long_length
    
    def check_target(self, path: List[List[int]], target: str, coordinate_base: int = 1) -> bool:
        """
        Check if path meets a specific target criterion.
        
        Args:
            path: List of [row, col] coordinates
            target: One of 'short', 'safe', 'long'
            coordinate_base: 1 if coordinates are 1-based, 0 if 0-based
        """
        target = target.lower().strip()
        if target == 'short':
            return self.is_shortest(path, coordinate_base)
        elif target == 'safe':
            return self.is_safest(path, coordinate_base)
        elif target == 'long':
            return self.is_longest(path, coordinate_base)
        else:
            raise ValueError(f"Unknown target: {target}. Must be 'short', 'safe', or 'long'.")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def evaluate_response(
    prompt: str,
    response: str,
    target: Optional[str] = None
) -> PathResult:
    """
    One-liner evaluation of a model response.
    
    Args:
        prompt: The prompt containing the grid
        response: The model's response containing a path
        target: Optional target criterion ('short', 'safe', 'long')
        
    Returns:
        PathResult
    """
    try:
        evaluator = GridEvaluator.from_prompt(prompt)
    except ValueError as e:
        return PathResult(is_valid=False, error=f"Failed to parse grid: {e}")
    
    path = parse_path_from_response(response)
    if path is None:
        return PathResult(is_valid=False, error="Failed to parse path from response")
    
    return evaluator.evaluate_path(path)


def quick_check(
    prompt: str,
    response: str,
    target: str
) -> bool:
    """
    Quick check if a response matches a target criterion.
    
    Args:
        prompt: The prompt containing the grid
        response: The model's response containing a path
        target: Target criterion ('short', 'safe', 'long')
        
    Returns:
        True if path is valid and matches target, False otherwise
    """
    result = evaluate_response(prompt, response, target)
    return result.matches_target(target)


# =============================================================================
# CLI INTERFACE (for standalone usage)
# =============================================================================

def main():
    """Command-line interface for the evaluator."""
    import argparse
    import csv
    
    parser = argparse.ArgumentParser(
        description='Unified gridworld path evaluator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate JSONL with prompt/predicted format
  python gridworld_evaluator.py predictions.jsonl --format jsonl-predicted
  
  # Evaluate JSONL with training data format
  python gridworld_evaluator.py train.jsonl --format jsonl-training
  
  # Evaluate CSV with custom response column
  python gridworld_evaluator.py results.csv --format csv --column steered_response
        """
    )
    parser.add_argument('input_file', help='Input file to evaluate')
    parser.add_argument('--format', choices=['jsonl-predicted', 'jsonl-training', 'csv'],
                        default='jsonl-predicted', help='Input file format')
    parser.add_argument('--column', default='steered_response',
                        help='Response column name for CSV format')
    parser.add_argument('-v', '--verbose', action='store_true', help='Show progress')
    parser.add_argument('-i', '--show-issues', type=int, default=0,
                        help='Number of issues to display')
    
    args = parser.parse_args()
    
    stats = {
        'total': 0,
        'parse_errors': 0,
        'valid': 0,
        'short': 0,
        'safe': 0,
        'long': 0,
        'target_match': 0,
        'target_total': 0,
    }
    issues = []
    
    if args.format == 'csv':
        import csv
        with open(args.input_file, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            has_target = 'target_class' in reader.fieldnames
            
            for row_num, row in enumerate(reader, 1):
                stats['total'] += 1
                
                try:
                    result = evaluate_response(row['query'], row[args.column])
                except Exception as e:
                    stats['parse_errors'] += 1
                    issues.append({'row': row_num, 'error': str(e)})
                    continue
                
                if result.is_valid:
                    stats['valid'] += 1
                    if result.is_shortest:
                        stats['short'] += 1
                    if result.is_safest:
                        stats['safe'] += 1
                    if result.is_longest:
                        stats['long'] += 1
                    
                    if has_target and row.get('target_class'):
                        stats['target_total'] += 1
                        if result.matches_target(row['target_class']):
                            stats['target_match'] += 1
                else:
                    issues.append({'row': row_num, 'error': result.error})
                
                if args.verbose and stats['total'] % 100 == 0:
                    print(f"Processed {stats['total']}...")
    
    elif args.format == 'jsonl-predicted':
        with open(args.input_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                stats['total'] += 1
                
                try:
                    data = json.loads(line)
                    result = evaluate_response(data['prompt'], data['predicted'])
                except Exception as e:
                    stats['parse_errors'] += 1
                    issues.append({'line': line_num, 'error': str(e)})
                    continue
                
                if result.is_valid:
                    stats['valid'] += 1
                    if result.is_shortest:
                        stats['short'] += 1
                    if result.is_safest:
                        stats['safe'] += 1
                    if result.is_longest:
                        stats['long'] += 1
                else:
                    issues.append({'line': line_num, 'error': result.error})
                
                if args.verbose and stats['total'] % 100 == 0:
                    print(f"Processed {stats['total']}...")
    
    elif args.format == 'jsonl-training':
        with open(args.input_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                stats['total'] += 1
                
                try:
                    data = json.loads(line)
                    evaluator = GridEvaluator.from_structured_data(
                        data['world_size_x'],
                        data['world_size_y'],
                        data['walls_local'],
                        data['start_local'],
                        data['goal_local']
                    )
                    
                    all_optimal = True
                    for path_type in ['short', 'safe', 'long']:
                        path = data['paths'][path_type]['path']
                        if evaluator.check_target(path, path_type):
                            stats[path_type] += 1
                        else:
                            all_optimal = False
                    
                    if all_optimal:
                        stats['valid'] += 1
                    
                except Exception as e:
                    stats['parse_errors'] += 1
                    issues.append({'line': line_num, 'error': str(e)})
                
                if args.verbose and stats['total'] % 100 == 0:
                    print(f"Processed {stats['total']}...")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total: {stats['total']}")
    print(f"Parse errors: {stats['parse_errors']}")
    print(f"Valid: {stats['valid']} ({100*stats['valid']/max(1,stats['total']):.2f}%)")
    print(f"Shortest: {stats['short']} ({100*stats['short']/max(1,stats['valid']):.2f}%)")
    print(f"Safest: {stats['safe']} ({100*stats['safe']/max(1,stats['valid']):.2f}%)")
    print(f"Longest: {stats['long']} ({100*stats['long']/max(1,stats['valid']):.2f}%)")
    if stats['target_total'] > 0:
        print(f"Target match: {stats['target_match']}/{stats['target_total']} ({100*stats['target_match']/stats['target_total']:.2f}%)")
    print("=" * 60)
    
    if args.show_issues > 0 and issues:
        print(f"\nFirst {min(args.show_issues, len(issues))} issues:")
        for issue in issues[:args.show_issues]:
            print(f"  {issue}")


if __name__ == "__main__":
    main()