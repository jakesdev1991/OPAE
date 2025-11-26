import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import pandas as pd
import sys
import numpy as np

# Fix font lookup
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'sans-serif']

try:
    print(">> Loading data...")
    # 1. Load with 'coerce' to turn text headers into NaNs (Not a Number)
    df = pd.read_csv('omega_wave.csv', header=None)
    
    # 2. SANITIZE DATA (The Fix)
    # Force columns to be numbers. Any text (like "Time_Step") becomes NaN
    df[0] = pd.to_numeric(df[0], errors='coerce')
    if df.shape[1] > 1:
        df[1] = pd.to_numeric(df[1], errors='coerce')
    
    # Drop the rows that were text
    df = df.dropna()
    
    # Assign X and Y
    if df.shape[1] > 1:
        x = df[0].values
        y = df[1].values
    else:
        y = df[0].values
        x = range(len(y))

    print(f">> Data Cleaned. {len(y)} valid physics points found.")
    print(">> Generating Diagnostic Plot...")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # PLOT 1: The Full Trend
    ax1.plot(x, y, color='#00ff00', linewidth=0.8)
    ax1.set_title("Full Chain Density (Accumulated)", color='black')
    ax1.grid(True, alpha=0.3)
    
    # Fix Y-axis black bar
    if len(y) > 0:
        ax1.set_yticks(np.linspace(min(y), max(y), 10))
        ax1.tick_params(axis='y', labelsize=8) 

    # PLOT 2: The "Derivative" (The Hidden Wave)
    # Calculate difference to remove the ramp and show the chirp
    dy = np.diff(y) 
    dx = x[1:] 
    
    # Zoom into the last 20%
    zoom_idx = int(len(dx) * 0.80)
    
    ax2.plot(dx[zoom_idx:], dy[zoom_idx:], color='#ff00ff', linewidth=1.0)
    ax2.set_title("Rate of Change (The Hidden Waveform)", color='black')
    ax2.grid(True, alpha=0.3)
    
    if len(dy) > 0:
        zoom_y = dy[zoom_idx:]
        ax2.set_yticks(np.linspace(min(zoom_y), max(zoom_y), 10))
    
    plt.tight_layout()
    plt.savefig('wave_debug.png')
    print("✅ Success! Saved diagnostic plot to: wave_debug.png")

except Exception as e:
    print(f"❌ Error: {e}")
    # Print the first few lines to debug if it fails again
    try:
        with open('omega_wave.csv', 'r') as f:
            print("First 3 lines of CSV:", [next(f).strip() for _ in range(3)])
    except:
        pass
