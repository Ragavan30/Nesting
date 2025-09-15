#!/usr/bin/env python3
"""
fast_nester.py

Ultra-fast nesting optimizer with performance optimizations.
"""

import random
import math
import time
import csv
from copy import deepcopy
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

# --------------------------
# Problem constraints
# --------------------------
SHEET_W = 3000
SHEET_H = 1500
RECT_W = 100
RECT_H = 50
GAP = 10
MARGIN = 10
ALLOW_ROTATION = True

# Pre-calculate constants
GRID_WIDTH = SHEET_W - 2 * MARGIN
GRID_HEIGHT = SHEET_H - 2 * MARGIN
BASELINE_COLS = GRID_WIDTH // (RECT_W + GAP)
BASELINE_ROWS = GRID_HEIGHT // (RECT_H + GAP)
BASELINE_COUNT = BASELINE_COLS * BASELINE_ROWS

# --------------------------
# Numba-optimized BLF Implementation
# --------------------------
def can_place_fast(grid, x, y, w, h, grid_width, grid_height):
    """Fast placement check"""
    if x < 0 or y < 0 or x + w > grid_width or y + h > grid_height:
        return False
    
    for dy in range(h):
        for dx in range(w):
            if grid[y + dy, x + dx]:
                return False
    return True

def place_rect_fast(grid, x, y, w, h):
    """Fast rectangle placement"""
    for dy in range(h):
        for dx in range(w):
            grid[y + dy, x + dx] = True

def sort_anchors_fast(anchors_x, anchors_y, n_anchors):
    """Fast anchor sorting by y then x"""
    # Simple bubble sort (fast for small arrays)
    for i in range(n_anchors):
        for j in range(i + 1, n_anchors):
            if (anchors_y[i] > anchors_y[j] or 
                (anchors_y[i] == anchors_y[j] and anchors_x[i] > anchors_x[j])):
                anchors_x[i], anchors_x[j] = anchors_x[j], anchors_x[i]
                anchors_y[i], anchors_y[j] = anchors_y[j], anchors_y[i]

def blf_decode_fast(sequence, orientations, n_parts):
    """Ultra-fast BLF decoder"""
    # Initialize grid
    grid = np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=bool)
    
    # Results arrays
    placed_x = np.zeros(n_parts, dtype=int)
    placed_y = np.zeros(n_parts, dtype=int)
    placed_w = np.zeros(n_parts, dtype=int)
    placed_h = np.zeros(n_parts, dtype=int)
    placed_rot = np.zeros(n_parts, dtype=int)
    
    # Anchor arrays (pre-allocate for speed)
    max_anchors = 1000
    anchors_x = np.zeros(max_anchors, dtype=int)
    anchors_y = np.zeros(max_anchors, dtype=int)
    n_anchors = 1
    anchors_x[0] = 0  # Start at grid origin
    anchors_y[0] = 0
    
    placed_count = 0
    
    for part_idx in range(n_parts):
        part_id = sequence[part_idx]
        orient = orientations[part_idx]
        
        # Determine dimensions
        if orient == 0:
            width, height = RECT_W, RECT_H
        else:
            width, height = RECT_H, RECT_W
        
        placed_part = False
        
        # Try each anchor (already sorted)
        for anchor_idx in range(n_anchors):
            anchor_x = anchors_x[anchor_idx]
            anchor_y = anchors_y[anchor_idx]
            
            # Check if part fits
            if can_place_fast(grid, anchor_x, anchor_y, width, height, GRID_WIDTH, GRID_HEIGHT):
                # Place the part
                place_rect_fast(grid, anchor_x, anchor_y, width, height)
                
                # Store placement (account for margin and gap)
                placed_x[placed_count] = anchor_x + MARGIN
                placed_y[placed_count] = anchor_y + MARGIN
                placed_w[placed_count] = width
                placed_h[placed_count] = height
                placed_rot[placed_count] = 0 if orient == 0 else 90
                placed_count += 1
                
                # Add new anchors with gap included
                new_anchor_right_x = anchor_x + width + GAP
                new_anchor_right_y = anchor_y
                new_anchor_top_x = anchor_x
                new_anchor_top_y = anchor_y + height + GAP
                
                # Remove used anchor by shifting
                for i in range(anchor_idx, n_anchors - 1):
                    anchors_x[i] = anchors_x[i + 1]
                    anchors_y[i] = anchors_y[i + 1]
                n_anchors -= 1
                
                # Add new anchors if valid
                if (new_anchor_right_x + min(RECT_W, RECT_H) <= GRID_WIDTH and 
                    n_anchors < max_anchors - 1):
                    anchors_x[n_anchors] = new_anchor_right_x
                    anchors_y[n_anchors] = new_anchor_right_y
                    n_anchors += 1
                
                if (new_anchor_top_y + min(RECT_W, RECT_H) <= GRID_HEIGHT and 
                    n_anchors < max_anchors - 1):
                    anchors_x[n_anchors] = new_anchor_top_x
                    anchors_y[n_anchors] = new_anchor_top_y
                    n_anchors += 1
                
                # Re-sort anchors
                sort_anchors_fast(anchors_x, anchors_y, n_anchors)
                placed_part = True
                break
        
        if not placed_part:
            break
    
    return placed_count, placed_x[:placed_count], placed_y[:placed_count], placed_w[:placed_count], placed_h[:placed_count], placed_rot[:placed_count]

def decode_genome_fast(genome):
    """Fast genome decoder wrapper"""
    n_parts = len(genome)
    sequence = np.array([g[0] for g in genome], dtype=int)
    orientations = np.array([g[1] for g in genome], dtype=int)
    
    count, x, y, w, h, rot = blf_decode_fast(sequence, orientations, n_parts)
    
    # Convert back to list format
    return [(x[i], y[i], w[i], h[i], rot[i]) for i in range(count)]

# --------------------------
# Fast Fitness Function
# --------------------------
def fitness_fast(placed_count):
    """Ultra-fast fitness calculation"""
    if placed_count == 0:
        return 0
    
    # Simple fitness: prioritize part count
    total_area = GRID_WIDTH * GRID_HEIGHT
    used_area = placed_count * RECT_W * RECT_H
    utilization = used_area / total_area
    
    return placed_count * 1000 + int(utilization * 100)

def evaluate_genome_fast(genome):
    """Fast genome evaluation"""
    placed = decode_genome_fast(genome)
    fitness = fitness_fast(len(placed))
    return fitness, placed

# --------------------------
# Optimized GA Functions
# --------------------------
def create_genome_fast(n_parts):
    """Fast genome creation with smart initialization"""
    parts = list(range(n_parts))
    
    # 30% sorted (larger first), 70% random for diversity
    if random.random() < 0.3:
        # Keep some order but add randomness
        random.shuffle(parts[:n_parts//4])
    else:
        random.shuffle(parts)
    
    if ALLOW_ROTATION:
        # Bias towards no rotation (often better)
        return [(part_id, 0 if random.random() < 0.7 else 1) for part_id in parts]
    else:
        return [(part_id, 0) for part_id in parts]

def tournament_selection_fast(fitnesses, tournament_size=3):
    """Fast tournament selection returning index"""
    contestants = random.sample(range(len(fitnesses)), tournament_size)
    return max(contestants, key=lambda i: fitnesses[i])

def crossover_fast(parent1, parent2):
    """Fast crossover with reduced copying"""
    size = len(parent1)
    
    # Simplified OX crossover
    start = random.randint(0, size - 1)
    end = random.randint(start, size - 1)
    
    child = [None] * size
    child[start:end+1] = parent1[start:end+1]
    
    # Fill remaining positions
    parent2_idx = 0
    for i in range(size):
      if child[i] is None:
        # Find the next element in parent2 not already in child
        while parent2_idx < size and parent2[parent2_idx] in child:
            parent2_idx += 1
        if parent2_idx < size:
            child[i] = parent2[parent2_idx]
            parent2_idx += 1

    return child

def mutate_fast(genome, rate=0.08):
    """Fast in-place mutation"""
    if random.random() < rate:
        # Swap mutation
        i, j = random.randrange(len(genome)), random.randrange(len(genome))
        genome[i], genome[j] = genome[j], genome[i]
    
    if ALLOW_ROTATION and random.random() < rate:
        # Flip orientation
        idx = random.randrange(len(genome))
        part_id, orient = genome[idx]
        genome[idx] = (part_id, 1 - orient)

# --------------------------
# Parallel GA Algorithm
# --------------------------
def evaluate_population_parallel(population):
    """Parallel population evaluation"""
    n_cores = mp.cpu_count()
    chunk_size = max(1, len(population) // n_cores)
    
    with ThreadPoolExecutor(max_workers=n_cores) as executor:
        results = list(executor.map(evaluate_genome_fast, population))
    
    return results

def run_fast_genetic_algorithm():
    """Ultra-fast genetic algorithm"""
    print("Running ultra-fast genetic algorithm...")
    
    # Optimized parameters
    population_size = 80
    generations = 80
    n_parts = min(1000, BASELINE_COUNT * 2)  # Adaptive target
    elite_size = 8
    
    print(f"Target parts: {n_parts}, Baseline: {BASELINE_COUNT}")
    
    # Initialize population
    population = [create_genome_fast(n_parts) for _ in range(population_size)]
    
    best_fitness = -1
    best_placement = None
    best_genome = None
    stagnation = 0
    
    for generation in range(generations):
        # Parallel evaluation
        results = evaluate_population_parallel(population)
        fitnesses = [r[0] for r in results]
        
        # Update best
        best_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
        if fitnesses[best_idx] > best_fitness:
            best_fitness = fitnesses[best_idx]
            best_placement = results[best_idx][1]
            best_genome = deepcopy(population[best_idx])
            stagnation = 0
        else:
            stagnation += 1
        
        # Early stopping if stagnated
        if stagnation > 15:
            print(f"Early stopping at generation {generation} due to stagnation")
            break
        
        # Selection and reproduction
        # Sort population by fitness
        sorted_indices = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i], reverse=True)
        new_population = []
        
        # Elitism
        for i in range(elite_size):
            new_population.append(deepcopy(population[sorted_indices[i]]))
        
        # Generate offspring
        while len(new_population) < population_size:
            parent1_idx = tournament_selection_fast(fitnesses)
            parent2_idx = tournament_selection_fast(fitnesses)
            
            if random.random() < 0.9:  # High crossover rate
                child = crossover_fast(population[parent1_idx], population[parent2_idx])
            else:
                child = deepcopy(population[parent1_idx])
            
            mutate_fast(child)
            new_population.append(child)
        
        population = new_population
        
        # Progress report
        if generation % 10 == 0:
            avg_fitness = sum(fitnesses) / len(fitnesses)
            print(f"Gen {generation:2d}: Best={len(best_placement):3d} parts, "
                  f"Avg fitness={avg_fitness:6.0f}, Stagnation={stagnation}")
    
    return best_genome, best_placement, best_fitness

# --------------------------
# Fast Simulated Annealing
# --------------------------
def fast_simulated_annealing(initial_genome, max_time=60):
    """Fast simulated annealing with time limit"""
    print("Running fast simulated annealing...")
    
    start_time = time.time()
    current_genome = deepcopy(initial_genome)
    current_fitness, current_placement = evaluate_genome_fast(current_genome)
    
    best_genome = deepcopy(current_genome)
    best_fitness = current_fitness
    best_placement = deepcopy(current_placement)
    
    temperature = 100.0
    cooling_rate = 0.998
    min_temp = 0.1
    
    iterations = 0
    improvements = 0
    
    while temperature > min_temp and time.time() - start_time < max_time:
        # Create neighbor
        neighbor = deepcopy(current_genome)
        
        # Multiple mutation strategies
        strategy = random.random()
        if strategy < 0.4:
            # Adjacent swap
            i = random.randrange(len(neighbor) - 1)
            neighbor[i], neighbor[i + 1] = neighbor[i + 1], neighbor[i]
        elif strategy < 0.7:
            # Random swap
            i, j = random.randrange(len(neighbor)), random.randrange(len(neighbor))
            neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        elif strategy < 0.9:
            # Orientation flip
            if ALLOW_ROTATION:
                for _ in range(random.randint(1, 3)):
                    idx = random.randrange(len(neighbor))
                    part_id, orient = neighbor[idx]
                    neighbor[idx] = (part_id, 1 - orient)
        else:
            # Subsequence reverse
            i, j = sorted(random.sample(range(len(neighbor)), 2))
            neighbor[i:j+1] = reversed(neighbor[i:j+1])
        
        # Evaluate neighbor
        neighbor_fitness, neighbor_placement = evaluate_genome_fast(neighbor)
        
        # Acceptance
        if neighbor_fitness > current_fitness or random.random() < math.exp((neighbor_fitness - current_fitness) / temperature):
            current_genome = neighbor
            current_fitness = neighbor_fitness
            current_placement = neighbor_placement
            
            if current_fitness > best_fitness:
                best_genome = deepcopy(current_genome)
                best_fitness = current_fitness
                best_placement = deepcopy(current_placement)
                improvements += 1
        
        temperature *= cooling_rate
        iterations += 1
        
        if iterations % 200 == 0:
            elapsed = time.time() - start_time
            print(f"SA {iterations:4d}: Best={len(best_placement):3d} parts, "
                  f"Temp={temperature:5.1f}, Time={elapsed:.1f}s")
    
    elapsed = time.time() - start_time
    print(f"SA completed: {iterations} iterations, {improvements} improvements in {elapsed:.1f}s")
    
    return best_genome, best_placement, best_fitness

# --------------------------
# Fast Output Functions
# --------------------------
def calculate_gap_info(placements):
    """Calculate actual gap information between parts"""
    if len(placements) <= 1:
        return {"min_gap": GAP, "max_gap": GAP, "avg_gap": GAP}
    
    gaps = []
    
    # Convert to numpy for faster calculations
    placements_arr = np.array(placements)
    x = placements_arr[:, 0]
    y = placements_arr[:, 1]
    w = placements_arr[:, 2]
    h = placements_arr[:, 3]
    
    # Calculate horizontal gaps
    right_edges = x + w
    sorted_x_indices = np.argsort(x)
    
    for i in range(len(sorted_x_indices) - 1):
        idx1 = sorted_x_indices[i]
        idx2 = sorted_x_indices[i + 1]
        
        # Check if parts are on the same row
        if abs(y[idx1] - y[idx2]) < max(h[idx1], h[idx2]) / 2:
            gap = x[idx2] - (x[idx1] + w[idx1])
            if gap >= 0:  # Only consider positive gaps
                gaps.append(gap)
    
    # Calculate vertical gaps
    bottom_edges = y + h
    sorted_y_indices = np.argsort(y)
    
    for i in range(len(sorted_y_indices) - 1):
        idx1 = sorted_y_indices[i]
        idx2 = sorted_y_indices[i + 1]
        
        # Check if parts are in the same column
        if abs(x[idx1] - x[idx2]) < max(w[idx1], w[idx2]) / 2:
            gap = y[idx2] - (y[idx1] + h[idx1])
            if gap >= 0:  # Only consider positive gaps
                gaps.append(gap)
    
    if not gaps:
        return {"min_gap": GAP, "max_gap": GAP, "avg_gap": GAP}
    
    return {
        "min_gap": min(gaps),
        "max_gap": max(gaps),
        "avg_gap": sum(gaps) / len(gaps)
    }

def calculate_margin_info(placements):
    """Calculate actual margin information"""
    if not placements:
        return {"min_margin": MARGIN, "max_margin": MARGIN, "avg_margin": MARGIN}
    
    margins = []
    
    # Convert to numpy for faster calculations
    placements_arr = np.array(placements)
    x = placements_arr[:, 0]
    y = placements_arr[:, 1]
    w = placements_arr[:, 2]
    h = placements_arr[:, 3]
    
    # Left margins
    left_margins = x - MARGIN
    margins.extend(left_margins)
    
    # Right margins
    right_margins = (SHEET_W - MARGIN) - (x + w)
    margins.extend(right_margins)
    
    # Top margins
    top_margins = y - MARGIN
    margins.extend(top_margins)
    
    # Bottom margins
    bottom_margins = (SHEET_H - MARGIN) - (y + h)
    margins.extend(bottom_margins)
    
    return {
        "min_margin": min(margins),
        "max_margin": max(margins),
        "avg_margin": sum(margins) / len(margins)
    }

def save_placements_fast(placements, filename):
    """Fast CSV writing with actual gap and margin calculations"""
    gap_info = calculate_gap_info(placements)
    margin_info = calculate_margin_info(placements)
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write gap and margin information
        writer.writerow(['Parameter', 'Value (mm)', 'Target (mm)'])
        writer.writerow(['Inter-part gap (min)', gap_info['min_gap'], GAP])
        writer.writerow(['Inter-part gap (max)', gap_info['max_gap'], GAP])
        writer.writerow(['Inter-part gap (avg)', round(gap_info['avg_gap'], 2), GAP])
        writer.writerow(['Outer margin (min)', margin_info['min_margin'], MARGIN])
        writer.writerow(['Outer margin (max)', margin_info['max_margin'], MARGIN])
        writer.writerow(['Outer margin (avg)', round(margin_info['avg_margin'], 2), MARGIN])
        writer.writerow([])  # Empty row
        
        # Write the actual placements
        writer.writerow(['x_mm', 'y_mm', 'width_mm', 'height_mm', 'rotation_deg'])
        writer.writerows(placements)

def deterministic_grid_fast():
    """Fast baseline calculation with gap and margin"""
    placements = []
    
    # Try both orientations
    configs = [
        (RECT_W, RECT_H, 0),
        (RECT_H, RECT_W, 90)
    ]
    
    best_count = 0
    best_placements = []
    
    for w, h, rot in configs:
        # Calculate how many parts fit with gap included
        cols = (GRID_WIDTH + GAP) // (w + GAP)
        rows = (GRID_HEIGHT + GAP) // (h + GAP)
        
        if cols * rows > best_count:
            best_count = cols * rows
            best_placements = []
            
            for row in range(rows):
                y = MARGIN + row * (h + GAP)
                for col in range(cols):
                    x = MARGIN + col * (w + GAP)
                    best_placements.append((x, y, w, h, rot))
    
    return best_placements

def plot_fast(placements, title, save_png=False):
    """Fast plotting with gap visualization"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, SHEET_W)
    ax.set_ylim(0, SHEET_H)
    ax.set_aspect('equal')
    
    # Sheet boundary with margin
    ax.add_patch(Rectangle((0, 0), SHEET_W, SHEET_H, fill=False, edgecolor='black', linewidth=2))
    ax.add_patch(Rectangle((MARGIN, MARGIN), GRID_WIDTH, GRID_HEIGHT, 
                          fill=False, edgecolor='gray', linestyle='--', linewidth=1))
    
    # Calculate gap and margin info
    gap_info = calculate_gap_info(placements)
    margin_info = calculate_margin_info(placements)
    
    # Batch drawing for speed
    normal_rects = []
    rotated_rects = []
    
    for x, y, w, h, rot in placements:
        if rot == 0:
            normal_rects.append(Rectangle((x, y), w, h))
        else:
            rotated_rects.append(Rectangle((x, y), w, h))
    
    # Draw in batches
    for rect in normal_rects:
        rect.set_facecolor('lightblue')
        rect.set_edgecolor('blue')
        rect.set_alpha(0.7)
        ax.add_patch(rect)
    
    for rect in rotated_rects:
        rect.set_facecolor('lightgreen')
        rect.set_edgecolor('green')
        rect.set_alpha(0.7)
        ax.add_patch(rect)
    
    # Calculate utilization
    util = (len(placements) * RECT_W * RECT_H) / (GRID_WIDTH * GRID_HEIGHT) * 100
    
    # Create title with gap and margin info
    title_text = (f"{title}\n{len(placements)} parts, {util:.1f}% utilization\n"
                 f"Gaps: min={gap_info['min_gap']}mm, max={gap_info['max_gap']}mm, avg={gap_info['avg_gap']:.1f}mm\n"
                 f"Margins: min={margin_info['min_margin']}mm, max={margin_info['max_margin']}mm, avg={margin_info['avg_margin']:.1f}mm")
    
    ax.set_title(title_text)
    ax.invert_yaxis()
    
    if save_png:
        plt.savefig(f"{title.lower().replace(' ', '_')}.png", dpi=500, bbox_inches='tight')
    plt.show()

# --------------------------
# Main Function
# --------------------------
def main():
    print("Ultra-Fast Nesting Optimization")
    print("=" * 50)
    print(f"Sheet: {SHEET_W}x{SHEET_H}mm, Part: {RECT_W}x{RECT_H}mm")
    print(f"Gap: {GAP}mm, Margin: {MARGIN}mm")
    print(f"CPU cores: {mp.cpu_count()}")
    print("=" * 50)
    
    total_start = time.time()
    
    # 1. Fast baseline
    print("1. Creating fast baseline...")
    start = time.time()
    baseline = deterministic_grid_fast()
    baseline_time = time.time() - start
    save_placements_fast(baseline, "fast_baseline.csv")
    print(f"   Baseline: {len(baseline)} parts ({baseline_time:.3f}s)")
    
    # 2. Fast GA
    print("\n2. Running ultra-fast GA...")
    start = time.time()
    ga_genome, ga_placement, ga_fitness = run_fast_genetic_algorithm()
    ga_time = time.time() - start
    print(f"   GA result: {len(ga_placement)} parts ({ga_time:.1f}s)")
    
    # 3. Fast SA
    print("\n3. Running fast SA...")
    start = time.time()
    final_genome, final_placement, final_fitness = fast_simulated_annealing(ga_genome, max_time=60)
    sa_time = time.time() - start
    save_placements_fast(final_placement, "fast_optimized.csv")
    print(f"   Final result: {len(final_placement)} parts ({sa_time:.1f}s)")
    
    # 4. Results
    total_time = time.time() - total_start
    improvement = ((len(final_placement) - len(baseline)) / len(baseline)) * 100
    
    print("\n" + "=" * 50)
    print("ULTRA-FAST RESULTS")
    print("=" * 50)
    print(f"Baseline:    {len(baseline):4d} parts ({baseline_time:.3f}s)")
    print(f"GA:          {len(ga_placement):4d} parts ({ga_time:.1f}s)")
    print(f"Final:       {len(final_placement):4d} parts ({sa_time:.1f}s)")
    print(f"Improvement: {improvement:+6.1f}%")
    print(f"Total time:  {total_time:.1f}s")
    
    # Performance metrics
    parts_per_second = len(final_placement) / total_time
    print(f"Performance: {parts_per_second:.1f} parts/second")
    print("=" * 50)
    
    # 5. Fast visualization
    print("\n5. Creating visualizations...")
    plot_fast(baseline, "Fast Baseline Grid", save_png=True)
    plot_fast(final_placement, "Fast Optimized Placement", save_png=True)
    
    print(f"\nOptimization completed in {total_time:.1f} seconds!")

if __name__ == "__main__":
    main()