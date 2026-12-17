import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np
import os
import textwrap
import torch
import torch.nn.functional as F

def create_step_outputs_manual(generated_texts, log_probs, distances, step_numbers, 
                                steered_z_list=None, sample_every_n=1):
    """
    Create step_outputs from already computed values.
    Removes last element from generated_texts and steered_z_list to match other lists.
    """
    step_outputs = []
    
    # ? Remove last element from generated_texts and steered_z_list
    generated_texts = generated_texts[:-1]  # Remove last
    if steered_z_list:
        steered_z_list = steered_z_list[:-1]  # Remove last
    
    # Now all lists have the same length
    num_steps = len(generated_texts)
    
    for idx in range(num_steps):
        is_first = (idx == 0)
        is_last = (idx == num_steps - 1)
        is_sampled = ((idx + 1) % sample_every_n == 0)
        print()
        if is_first or is_last or is_sampled:
            print('step_numbers[idx]',step_numbers[idx])
            step_info = {
                'step': step_numbers[idx],
                'generated_text': generated_texts[idx],
                'log_prob': log_probs[idx],
                'distance': distances[idx]
            }
            
            if steered_z_list and idx < len(steered_z_list):
                step_info['steered_z'] = steered_z_list[idx]
            
            step_outputs.append(step_info)
    
    return step_outputs


def parse_gridworld(prompt):
    """
    Parse the gridworld from the prompt text.
    Returns: grid as 2D list, start_pos, goal_pos
    """
    lines = prompt.strip().split('\n')
    grid = []
    start_pos = None
    goal_pos = None
    
    # Find grid lines (they start with '[')
    for i, line in enumerate(lines):
        if line.strip().startswith('['):
            row = []
            # Parse each cell
            cells = line.split('][')
            for j, cell in enumerate(cells):
                cell = cell.replace('[', '').replace(']', '')
                row.append(cell)
                
                # Track start and goal positions (1-indexed)
                if 'S' in cell:
                    start_pos = (i + 1, j + 1)
                elif 'G' in cell:
                    goal_pos = (i + 1, j + 1)
            
            grid.append(row)
    
    return grid, start_pos, goal_pos


def parse_path(path_string):
    """
    Parse path from string like "[[1,1],[1,2],[2,2]]" to list of tuples.
    """
    try:
        if isinstance(path_string, str):
            # Remove spaces and parse
            path_string = path_string.replace(' ', '')
            path = eval(path_string)
        else:
            path = path_string
        
        # Convert to list of tuples
        return [(int(r), int(c)) for r, c in path]
    except Exception as e:
        print(f"Warning: Could not parse path: {path_string}, Error: {e}")
        return []


def visualize_gridworld_path(grid, start_pos, goal_pos, generated_path, reference_path, 
                                   step_num, log_prob, distance, ax):
    """
    
    """
    import numpy as np
    from matplotlib.colors import ListedColormap
    
    n_rows = len(grid)
    n_cols = len(grid[0]) if grid else 0
    
    # Create numeric grid
    numeric_grid = np.zeros((n_rows, n_cols))
    
    for i in range(n_rows):
        for j in range(n_cols):
            cell = grid[i][j].strip()
            if 'X' in cell:
                numeric_grid[i][j] = 1
            elif 'S' in cell:
                numeric_grid[i][j] = 2
            elif 'G' in cell:
                numeric_grid[i][j] = 3
    
    # Custom colormap
    colors = ['white', 'black', 'lightgreen', 'lightcoral']
    cmap = ListedColormap(colors)
    
    # Plot base grid
    ax.imshow(numeric_grid, cmap=cmap, alpha=0.3, vmin=0, vmax=3)
    
    # Plot grid lines
    for i in range(n_rows + 1):
        ax.axhline(i - 0.5, color='gray', linewidth=1)
    for j in range(n_cols + 1):
        ax.axvline(j - 0.5, color='gray', linewidth=1)
    
    # Plot reference path (blue dashed)
    if reference_path and len(reference_path) > 0:
        ref_rows = [pos[0] - 1 for pos in reference_path]
        ref_cols = [pos[1] - 1 for pos in reference_path]
        ax.plot(ref_cols, ref_rows, 'b--', linewidth=3, alpha=0.7, 
                marker='o', markersize=8, label='Reference', zorder=3)
    
    # Plot generated path (orange solid)
    if generated_path and len(generated_path) > 0:
        gen_rows = [pos[0] - 1 for pos in generated_path]
        gen_cols = [pos[1] - 1 for pos in generated_path]
        ax.plot(gen_cols, gen_rows, 'orange', linewidth=3, alpha=0.8,
                marker='s', markersize=8, label='Generated', zorder=4)
    
    # Add S and G markers
    if start_pos:
        ax.text(start_pos[1] - 1, start_pos[0] - 1, 'S', 
                ha='center', va='center', fontsize=20, fontweight='bold', 
                color='darkgreen', zorder=5)
    if goal_pos:
        ax.text(goal_pos[1] - 1, goal_pos[0] - 1, 'G',
                ha='center', va='center', fontsize=20, fontweight='bold', 
                color='darkred', zorder=5)
    
    # Set limits
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect('equal')
    
    # Remove ticks
    ax.set_xticks([])
    ax.set_yticks([])
    
    # ============================================
    # ADD: Compact metrics display below
    # ============================================
    match_symbol = 'correct' if generated_path == reference_path else 'incorrect'
    info_text = f"{match_symbol} S{step_num} | LP:{log_prob:.3f} | D:{distance:.3f}"
    ax.text(0.5, -0.05, info_text, 
            transform=ax.transAxes,
            ha='center', va='top',
            fontsize=9,
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.5))
    # ============================================

def visualize_gradient_steps_gridworld(step_outputs, prompt, reference_answer, output_dir, 
                                             sample_idx, lambda_val, target_class, dataset_label_mapping):
    
    import matplotlib.pyplot as plt
    import os
    
    # Parse the gridworld
    grid, start_pos, goal_pos = parse_gridworld(prompt)
    reference_path = parse_path(reference_answer)
    
    n_steps = len(step_outputs)
    
    if n_steps == 0:
        print("Warning: No step outputs to visualize")
        return None
    
    # Grid dimensions
    cols = min(4, n_steps)
    rows = (n_steps + cols - 1) // cols
    
    fig = plt.figure(figsize=(6*cols, 6*rows))
    
    for idx, step_data in enumerate(step_outputs):
        ax = plt.subplot(rows, cols, idx + 1)
        
        # Parse generated path
        generated_text = step_data['generated_text']
        print(step_data['step'])

        print('\n\n')
        print(step_data['log_prob'])

        print('\n\n')

        print(step_data['distance'])
        print('\n\n')
        


        generated_path = parse_path(generated_text)
        
        # Visualize - clean version
        visualize_gridworld_path(
            grid, start_pos, goal_pos,
            generated_path, reference_path,step_data['step'],step_data['log_prob'],step_data['distance'],
            ax
        )
    
    plt.tight_layout()
    
    # Save
    viz_dir = os.path.join(output_dir, 'gradient_step_visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    filename = f'gridworld_clean_sample_{sample_idx}_lambda_{lambda_val}_to_{dataset_label_mapping[target_class]}.png'
    filepath = os.path.join(viz_dir, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\nSaved clean gridworld visualization to: {filepath}")
    return filepath


def visualize_gradient_steps_combined(step_outputs, prompt, reference_answer, output_dir,
                                      sample_idx, lambda_val, target_class, dataset_label_mapping):
    """
    Create combined visualization with both gridworld paths and text outputs.
    
    Args:
        step_outputs: List of dicts containing {step, generated_text, log_prob, distance}
        prompt: Original prompt containing the gridworld
        reference_answer: Gold/reference path string
        output_dir: Directory to save visualizations
        sample_idx: Sample index for filename
        lambda_val: Lambda value used
        target_class: Target class index
        dataset_label_mapping: Mapping of class indices to names
    
    Returns:
        filepath: Path to saved visualization
    """
    # Parse the gridworld
    grid, start_pos, goal_pos = parse_gridworld(prompt)
    reference_path = parse_path(reference_answer)
    
    n_steps = len(step_outputs)
    
    if n_steps == 0:
        print("Warning: No step outputs to visualize")
        return None
    
    # Create figure with 2 columns per step (gridworld + text)
    fig = plt.figure(figsize=(20, 6*n_steps))
    title = f'Complete Gradient Step Analysis - Sample {sample_idx} | Lambda: {lambda_val} | Target: {dataset_label_mapping[target_class]}'
    fig.suptitle(title, fontsize=20, fontweight='bold', y=0.998)
    
    for idx, step_data in enumerate(step_outputs):
        # Left subplot: Gridworld visualization
        ax1 = plt.subplot(n_steps, 2, idx*2 + 1)
        
        generated_text = step_data['generated_text']
        generated_path = parse_path(generated_text)
        
        visualize_gridworld_path(
            grid, start_pos, goal_pos,
            generated_path, reference_path,
            step_data['step'],
            step_data['log_prob'],
            step_data['distance'],
            ax1
        )
        
        # Right subplot: Text comparison
        ax2 = plt.subplot(n_steps, 2, idx*2 + 2)
        ax2.axis('off')
        
        # Prepare text
        step_num = step_data['step']
        log_prob = step_data['log_prob']
        distance = step_data['distance']
        
        # Check match
        is_match = generated_path == reference_path
        match_text = "? EXACT MATCH" if is_match else "? NO MATCH"
        
        # Calculate path statistics
        gen_len = len(generated_path)
        ref_len = len(reference_path)
        
        # Create detailed text
        text_content = f"STEP: {step_num}\n"
        text_content += f"{'='*60}\n\n"
        text_content += f"METRICS:\n"
        text_content += f"  Log Probability: {log_prob:.6f}\n"
        text_content += f"  Distance to Target: {distance:.6f}\n\n"
        text_content += f"PATH LENGTHS:\n"
        text_content += f"  Generated: {gen_len} steps\n"
        text_content += f"  Reference: {ref_len} steps\n\n"
        text_content += f"MATCH STATUS: {match_text}\n\n"
        text_content += f"{'='*60}\n\n"
        text_content += f"GENERATED PATH:\n{generated_text}\n\n"
        text_content += f"Parsed coordinates:\n{generated_path}\n\n"
        text_content += f"{'='*60}\n\n"
        text_content += f"REFERENCE PATH:\n{reference_answer}\n\n"
        text_content += f"Parsed coordinates:\n{reference_path}"
        
        # Add text box
        box_color = 'lightgreen' if is_match else 'lightyellow'
        ax2.text(0.05, 0.95, text_content,
                ha='left', va='top',
                fontsize=9, family='monospace',
                bbox=dict(boxstyle='round,pad=1', 
                         facecolor=box_color,
                         alpha=0.4, edgecolor='black', linewidth=2),
                transform=ax2.transAxes)
    
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    
    # Save figure
    viz_dir = os.path.join(output_dir, 'gradient_step_visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    filename = f'combined_sample_{sample_idx}_lambda_{lambda_val}_to_{dataset_label_mapping[target_class]}.png'
    filepath = os.path.join(viz_dir, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\nSaved combined visualization to: {filepath}")
    return filepath


def visualize_single_comparison(prompt, generated_path_str, reference_path_str, 
                                output_dir, filename_prefix="comparison"):
    """
    Quick function to visualize a single path comparison.
    Useful for debugging or standalone visualization.
    
    Args:
        prompt: Gridworld prompt string
        generated_path_str: Generated path as string
        reference_path_str: Reference path as string
        output_dir: Directory to save visualization
        filename_prefix: Prefix for output filename
    
    Returns:
        filepath: Path to saved visualization
    """
    grid, start_pos, goal_pos = parse_gridworld(prompt)
    generated_path = parse_path(generated_path_str)
    reference_path = parse_path(reference_path_str)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    visualize_gridworld_path(
        grid, start_pos, goal_pos,
        generated_path, reference_path,
        step_num=0,
        log_prob=0.0,
        distance=0.0,
        ax=ax
    )
    
    ax.set_title("Path Comparison", fontsize=14, fontweight='bold')
    
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f'{filename_prefix}.png')
    plt.savefig(filepath, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved comparison to: {filepath}")
    return filepath



def extract_gridworld_prompt(full_prompt):
    """
    Extract just the gridworld portion from a full prompt.
    
    Args:
        full_prompt: Full prompt text that may contain "### Instruction:" etc.
    
    Returns:
        gridworld_prompt: Just the grid portion
    """
    # Try to find the instruction section
    if "### Instruction:" in full_prompt:
        parts = full_prompt.split("### Instruction:")
        if len(parts) > 1:
            instruction_part = parts[1].split("### Response:")[0].strip()
            return instruction_part
    
    # If no instruction marker, return as-is
    return full_prompt.strip()