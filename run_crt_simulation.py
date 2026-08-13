#!/usr/bin/env python3
"""
Collective Rationality Trap (CRT) - Agent-Based Market Simulation
Author: Jitendra Singh Jadav / AI Assistant
Description: Beginner-friendly Python script to simulate how AI trader adoption
             synchronizes market sentiment and triggers sudden flash gaps.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for high-quality graphs
plt.style.use('ggplot')
sns.set_palette('deep')

def run_simulation(num_agents=1000, time_steps=120, ai_adoption=0.85, random_seed=42):
    """
    Simulates price paths under a given AI adoption rate.
    
    Parameters:
    - num_agents: Total number of traders in the market (e.g., 1000)
    - time_steps: Length of trading session (e.g., 120 minutes)
    - ai_adoption: Fraction of traders using AI (0.0 to 1.0)
    - random_seed: Seed for reproducible random numbers
    """
    np.random.seed(random_seed)
    num_ai = int(num_agents * ai_adoption)
    num_human = num_agents - num_ai
    
    price = 100.0  # Starting stock price
    price_path = [price]
    flash_gaps = 0
    
    for t in range(1, time_steps):
        # 1. AI traders get a shared consensus signal (+1 buy or -1 sell)
        ai_signal = np.random.choice([1.0, -1.0])
        ai_orders = np.random.normal(loc=ai_signal, scale=0.08, size=num_ai)
        
        # 2. Human noise traders act independently
        human_orders = np.random.normal(loc=0.0, scale=1.0, size=num_human)
        
        # 3. Total net buy/sell demand
        net_demand = np.sum(ai_orders) + np.sum(human_orders)
        
        # 4. Market Depth Decay Model:
        # As AI adoption grows, liquidity providers withdraw, making price more sensitive
        critical_threshold = 0.70  # 70% threshold
        depth_decay = 1.0 / (1.0 + np.exp(0.15 * (ai_adoption * 100 - critical_threshold * 100)))
        base_depth = 500.0
        effective_depth = base_depth * depth_decay
        
        # 5. Price movement calculation
        price_change = (net_demand / effective_depth) * 0.3
        
        # Check for flash gap (sudden crash > 1.5% drop in a single step)
        if price_change < -1.5:
            flash_gaps += 1
            
        price += price_change
        price_path.append(price)
        
    return np.array(price_path), flash_gaps

def run_full_sweep(output_dir):
    """Runs multiple simulation passes to compare low vs. high AI adoption."""
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print("RUNNING CRT AGENT-BASED MARKET SIMULATION")
    print("=" * 60)
    
    adoption_rates = np.linspace(0.10, 0.95, 10)
    gap_frequencies = []
    
    print(f"{'AI Adoption Rate (%)':<25} | {'Mean Flash Gaps / Session':<25}")
    print("-" * 55)
    
    for lambda_val in adoption_rates:
        mc_gaps = []
        for seed in range(50):  # 50 Monte Carlo runs per adoption rate
            _, gaps = run_simulation(ai_adoption=lambda_val, random_seed=seed)
            mc_gaps.append(gaps)
        avg_gaps = np.mean(mc_gaps)
        gap_frequencies.append(avg_gaps)
        print(f"{lambda_val*100:>20.1f}% | {avg_gaps:>23.2f}")
        
    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Chart 1: Price Paths Comparison (Low vs High Adoption)
    path_low, _ = run_simulation(ai_adoption=0.20, random_seed=7)
    path_high, _ = run_simulation(ai_adoption=0.85, random_seed=7)
    
    ax1.plot(path_low, label='Low AI Adoption (20%) - High Liquidity', color='blue', lw=2)
    ax1.plot(path_high, label='High AI Adoption (85%) - CRT Flash Risk', color='red', lw=2)
    ax1.set_title('Stock Price Trajectory: Normal vs. CRT Market')
    ax1.set_xlabel('Time Steps (Minutes)')
    ax1.set_ylabel('Stock Price ($)')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Chart 2: Flash Gap Frequency vs AI Adoption
    ax2.bar(adoption_rates * 100, gap_frequencies, width=6, color='darkred', alpha=0.75, edgecolor='black')
    ax2.axvline(x=70, color='gold', linestyle='--', linewidth=2, label='Critical Threshold (λc = 70%)')
    ax2.set_title('Flash Gap Frequency vs. AI Adoption Level')
    ax2.set_xlabel('AI Adoption Rate (%)')
    ax2.set_ylabel('Average Flash Crashes per Session')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    chart_path = os.path.join(output_dir, 'crt_simulation_results.png')
    plt.savefig(chart_path, dpi=300)
    print("-" * 60)
    print(f"SUCCESS: Simulation complete! Results chart saved to:\n  {chart_path}")
    print("=" * 60)

if __name__ == '__main__':
    out_dir = os.path.dirname(os.path.abspath(__file__))
    run_full_sweep(out_dir)
