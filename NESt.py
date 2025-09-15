#!/usr/bin/env python3
"""
nester_fixed.py

Fixed nesting optimizer with corrected BLF implementation.
"""

import random
import math
import time
import csv
from copy import deepcopy
from joblib import Parallel, delayed
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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

# --------------------------
# Simplified BLF Implementation
# --------------------------
class PlacementGrid:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=bool)
    
    def can_place(self, x, y, w, h):
        """Check if rectangle can be placed at (x, y)"""
        if x < 0 or y < 0 or x + w > self.width or y + h > self.height:
            return False
        return not self.grid[y:y+h, x:x+w].any()
    
    def place_rect(self, x, y, w, h):
        """Place rectangle and mark area as occupied"""
        self.grid[y:y+h, x:x+w] = True

def mm_to_grid(x_mm, y_mm):
    """Convert mm coordinates to grid coordinates"""
    return int((x_mm - MARGIN) / 1), int((y_mm - MARGIN) / 1)

def grid_to_mm(x_grid, y_grid):
    """Convert grid coordinates to mm coordinates"""
    return x_grid * 1 + MARGIN, y_grid * 1 + MARGIN

def simple_blf_decode(sequence_with_orients):
    """Simplified but correct BLF implementation"""
    # Create placement grid (1mm resolution for accuracy)
    grid_width = SHEET_W - 2 * MARGIN
    grid_height = SHEET_H - 2 * MARGIN
    placement_grid = PlacementGrid(grid_width, grid_height)
    
    placed = []
    anchors = [(MARGIN, MARGIN)]  # Start with bottom-left corner
    
    for part_id, orient in sequence_with_orients:
        # Determine part dimensions
        if orient == 0:
            width_mm, height_mm = RECT_W, RECT_H
        else:
            width_mm, height_mm = RECT_H, RECT_W
        
        width_grid = width_mm
        height_grid = height_mm
        
        placed_part = False
        
        # Try each anchor point
        for anchor_idx, (anchor_x_mm, anchor_y_mm) in enumerate(anchors):
            anchor_x_grid, anchor_y_grid = mm_to_grid(anchor_x_mm, anchor_y_mm)
            
            # Check if part fits at this anchor
            if (anchor_x_grid >= 0 and anchor_y_grid >= 0 and
                anchor_x_grid + width_grid <= grid_width and
                anchor_y_grid + height_grid <= grid_height and
                placement_grid.can_place(anchor_x_grid, anchor_y_grid, width_grid, height_grid)):
                
                # Place the part
                placement_grid.place_rect(anchor_x_grid, anchor_y_grid, width_grid, height_grid)
                placed.append((anchor_x_mm, anchor_y_mm, width_mm, height_mm, 0 if orient == 0 else 90))
                
                # Add new anchors (right and top of placed part)
                new_anchor_right = (anchor_x_mm + width_mm + GAP, anchor_y_mm)
                new_anchor_top = (anchor_x_mm, anchor_y_mm + height_mm + GAP)
                
                # Add new anchors if they're within bounds
                if new_anchor_right[0] + RECT_W <= SHEET_W - MARGIN:
                    anchors.append(new_anchor_right)
                if new_anchor_top[1] + max(RECT_H, RECT_W) <= SHEET_H - MARGIN:
                    anchors.append(new_anchor_top)
                
                # Remove used anchor
                anchors.pop(anchor_idx)
                placed_part = True
                break
        
        # Sort anchors by y then x for BLF strategy
        anchors.sort(key=lambda a: (a[1], a[0]))
    
    return placed

# --------------------------
# Fitness Function
# --------------------------
def fitness_function(genome):
    """Calculate fitness of a genome"""
    placed = simple_blf_decode(genome)
    placed_count = len(placed)
    
    if placed_count == 0:
        return 0, placed
    
    # Calculate utilization
    total_area = (SHEET_W - 2 * MARGIN) * (SHEET_H - 2 * MARGIN)
    used_area = placed_count * RECT_W * RECT_H
    utilization = used_area / total_area
    
    # Fitness is primarily part count, secondarily utilization
    fitness = placed_count * 1000 + int(utilization * 100)
    
    return fitness, placed

# --------------------------
# GA Functions
# --------------------------
def create_genome(n_parts):
    """Create a random genome"""
    parts = list(range(n_parts))
    random.shuffle(parts)
    if ALLOW_ROTATION:
        return [(part_id, random.randint(0, 1)) for part_id in parts]
    else:
        return [(part_id, 0) for part_id in parts]

def tournament_selection(population, fitnesses, tournament_size=3):
    """Select a genome using tournament selection"""
    contestants = random.sample(list(zip(population, fitnesses)), tournament_size)
    return deepcopy(max(contestants, key=lambda x: x[1])[0])

def ordered_crossover(parent1, parent2):
    """Ordered crossover for sequencing problems"""
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    
    child = [None] * size
    child[start:end] = parent1[start:end]
    
    # Fill remaining positions with genes from parent2
    parent2_idx = 0
    for i in range(size):
        if child[i] is None:
            while parent2[parent2_idx] in child:
                parent2_idx += 1
            child[i] = parent2[parent2_idx]
            parent2_idx += 1
    
    return child

def mutate(genome, mutation_rate=0.1):
    """Mutate a genome"""
    if random.random() < mutation_rate:
        # Swap mutation
        i, j = random.sample(range(len(genome)), 2)
        genome[i], genome[j] = genome[j], genome[i]
    
    if ALLOW_ROTATION and random.random() < mutation_rate:
        # Orientation mutation
        idx = random.randint(0, len(genome) - 1)
        part_id, orient = genome[idx]
        genome[idx] = (part_id, 1 - orient)
    
    return genome

# --------------------------
# Main GA Algorithm
# --------------------------
def run_genetic_algorithm():
    """Main genetic algorithm"""
    print("Running genetic algorithm...")
    
    # Parameters
    population_size = 50
    generations = 100
    n_parts = 700  # Target number of parts
    
    # Initialize population
    population = [create_genome(n_parts) for _ in range(population_size)]
    
    best_fitness = -1
    best_placement = None
    best_genome = None
    
    for generation in range(generations):
        # Evaluate fitness
        results = []
        for genome in population:
            fitness, placement = fitness_function(genome)
            results.append((fitness, placement, genome))
        
        # Update best solution
        for fitness, placement, genome in results:
            if fitness > best_fitness:
                best_fitness = fitness
                best_placement = placement
                best_genome = deepcopy(genome)
        
        # Select parents and create new population
        fitnesses = [f for f, _, _ in results]
        new_population = []
        
        # Elitism: keep best solution
        new_population.append(best_genome)
        
        # Create rest of population
        while len(new_population) < population_size:
            parent1 = tournament_selection(population, fitnesses)
            parent2 = tournament_selection(population, fitnesses)
            
            if random.random() < 0.8:  # Crossover probability
                child = ordered_crossover(parent1, parent2)
            else:
                child = deepcopy(parent1)
            
            child = mutate(child)
            new_population.append(child)
        
        population = new_population
        
        # Print progress
        if generation % 10 == 0:
            print(f"Generation {generation}: Best fitness = {best_fitness}, Parts = {len(best_placement)}")
    
    return best_genome, best_placement, best_fitness

# --------------------------
# Simulated Annealing
# --------------------------
def simulated_annealing(initial_genome, initial_placement):
    """Simulated annealing for local optimization"""
    print("Running simulated annealing...")
    
    current_genome = deepcopy(initial_genome)
    current_fitness, current_placement = fitness_function(current_genome)
    
    best_genome = deepcopy(current_genome)
    best_fitness = current_fitness
    best_placement = deepcopy(current_placement)
    
    temperature = 1.0
    cooling_rate = 0.995
    min_temperature = 0.01
    
    iterations = 0
    max_iterations = 1000
    
    while temperature > min_temperature and iterations < max_iterations:
        # Create neighbor
        neighbor = deepcopy(current_genome)
        
        # Apply mutation
        if random.random() < 0.7:
            # Swap mutation
            i, j = random.sample(range(len(neighbor)), 2)
            neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        else:
            # Orientation mutation
            idx = random.randint(0, len(neighbor) - 1)
            part_id, orient = neighbor[idx]
            neighbor[idx] = (part_id, 1 - orient)
        
        # Evaluate neighbor
        neighbor_fitness, neighbor_placement = fitness_function(neighbor)
        
        # Acceptance criterion
        if neighbor_fitness > current_fitness:
            current_genome = neighbor
            current_fitness = neighbor_fitness
            current_placement = neighbor_placement
        else:
            # Accept worse solution with probability
            acceptance_prob = math.exp((neighbor_fitness - current_fitness) / temperature)
            if random.random() < acceptance_prob:
                current_genome = neighbor
                current_fitness = neighbor_fitness
                current_placement = neighbor_placement
        
        # Update best solution
        if current_fitness > best_fitness:
            best_genome = deepcopy(current_genome)
            best_fitness = current_fitness
            best_placement = deepcopy(current_placement)
        
        # Cool down
        temperature *= cooling_rate
        iterations += 1
        
        if iterations % 100 == 0:
            print(f"SA Iteration {iterations}: Best fitness = {best_fitness}, Parts = {len(best_placement)}")
    
    return best_genome, best_placement, best_fitness

# --------------------------
# Visualization and Output
# --------------------------
def save_placements(placements, filename):
    """Save placements to CSV file"""
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x_mm', 'y_mm', 'width_mm', 'height_mm', 'rotation_deg'])
        for x, y, w, h, rot in placements:
            writer.writerow([x, y, w, h, rot])

def plot_placements(placements, title):
    """Plot the placements"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, SHEET_W)
    ax.set_ylim(0, SHEET_H)
    ax.set_aspect('equal')
    
    # Draw sheet boundary
    ax.add_patch(Rectangle((0, 0), SHEET_W, SHEET_H, fill=False, edgecolor='black', linewidth=2))
    
    # Draw placements
    for x, y, w, h, rot in placements:
        color = 'lightblue' if rot == 0 else 'lightgreen'
        ax.add_patch(Rectangle((x, y), w, h, fill=True, facecolor=color, edgecolor='darkblue', alpha=0.7))
    
    ax.set_title(f"{title} ({len(placements)} parts)")
    ax.invert_yaxis()
    plt.show()

def deterministic_grid():
    """Create baseline grid placement"""
    placements = []
    cols = (SHEET_W - 2 * MARGIN + GAP) // (RECT_W + GAP)
    rows = (SHEET_H - 2 * MARGIN + GAP) // (RECT_H + GAP)
    
    for row in range(rows):
        y = MARGIN + row * (RECT_H + GAP)
        for col in range(cols):
            x = MARGIN + col * (RECT_W + GAP)
            placements.append((x, y, RECT_W, RECT_H, 0))
    
    return placements

# --------------------------
# Main Function
# --------------------------
def main():
    print("Nesting Optimization Started")
    print("=" * 50)
    print(f"Sheet: {SHEET_W}x{SHEET_H}mm, Part: {RECT_W}x{RECT_H}mm")
    print(f"Gap: {GAP}mm, Margin: {MARGIN}mm")
    print("=" * 50)
    
    start_time = time.time()
    
    # 1. Baseline solution
    print("1. Creating baseline grid...")
    baseline = deterministic_grid()
    save_placements(baseline, "baseline_placements.csv")
    print(f"   Baseline: {len(baseline)} parts")
    
    # 2. Genetic Algorithm
    print("2. Running genetic algorithm...")
    ga_genome, ga_placement, ga_fitness = run_genetic_algorithm()
    print(f"   GA Result: {len(ga_placement)} parts")
    
    # 3. Simulated Annealing
    print("3. Running simulated annealing...")
    final_genome, final_placement, final_fitness = simulated_annealing(ga_genome, ga_placement)
    save_placements(final_placement, "optimized_placements.csv")
    print(f"   Final Result: {len(final_placement)} parts")
    
    # 4. Results
    total_time = time.time() - start_time
    improvement = ((len(final_placement) - len(baseline)) / len(baseline)) * 100
    
    print("=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)
    print(f"Baseline: {len(baseline)} parts")
    print(f"Optimized: {len(final_placement)} parts")
    print(f"Improvement: {improvement:+.1f}%")
    print(f"Time: {total_time:.1f} seconds")
    print("=" * 50)
    
    # 5. Visualization
    plot_placements(baseline, "Baseline Grid")
    plot_placements(final_placement, "Optimized Placement")

if __name__ == "__main__":
    main()