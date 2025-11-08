# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
import requests
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from datetime import datetime
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# %% [markdown]
# # 6

# %%
df = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/full_data.csv')
print(df.head())
train = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/train_data.csv')
print(train.head())
test = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/test_data.csv')
print(test.head())

# %%
# Precompute rolling max/min EPS for all possible w_values
w_values = list(range(5, 501, 15))
h_values = list(range(5, 501, 10))
n_values = list(range(1,4,1))
max_eps = {w: train["SP500_EPS_calculated"].rolling(w).max() for w in w_values}
min_eps = {w: train["SP500_EPS_calculated"].rolling(w).min() for w in w_values}

# Precompute relative P/E ratio and moving averages
train["rel_pe"] = train["MSFT_PE"] / train["SP500_PE"]
rel_pe_ma = {n: train["rel_pe"].rolling(n * 21).mean() for n in [1, 2, 3, 4]}

def compute_momentum(series, window=20):
    """Simple momentum: 1 if rising, -1 if falling."""
    return (series.diff(window) > 0).astype(int) * 2 - 1

train["eps_momentum"] = compute_momentum(train["MSFT_EPS_calculated"], window=20)

def vectorized_strategy(df, w, h, n):
    # Get precomputed data
    eps_max = max_eps[w]
    eps_min = min_eps[w]
    rel_pe_ma_vals = rel_pe_ma[n]
    
    # Generate long/short signals
    long_signal = (
        (df["SP500_EPS"] >= eps_max) &
        (df["rel_pe"] < rel_pe_ma_vals) &
        (df["eps_momentum"] == 1)
    )
    short_signal = (
        (df["SP500_EPS"] <= eps_min) &
        (df["rel_pe"] > rel_pe_ma_vals) &
        (df["eps_momentum"] == -1)
    )
    
    # Calculate positions
    positions = pd.Series(0, index=df.index)
    positions[long_signal] = 1
    positions[short_signal] = -1
    
    # Exit after h days (vectorized)
    exit_mask = positions.rolling(h).apply(lambda x: x[0] if len(x) >= h else 0, raw=True)
    positions = positions.where(exit_mask != 0, 0)
    
    # Calculate returns
    returns = positions.shift(1) * df["MSFT_price"].pct_change()
    return (1 + returns).cumprod().iloc[-1] - 1

# Generate all parameter combinations
params = [(w, h, n) for w in w_values 
                        for h in h_values 
                        for n in n_values]

# Parallel execution
results = Parallel(n_jobs=-1)(
    delayed(vectorized_strategy)(train, w, h, n) 
    for w, h, n in params
)

# Organize results
results_df = pd.DataFrame({
    "w": [p[0] for p in params],
    "h": [p[1] for p in params],
    "n": [p[2] for p in params],
    "return": results
})

# %%
# Find the row with the highest return
optimal_result = results_df.loc[results_df["return"].idxmax()]

# Extract optimal parameters
optimal_w = optimal_result["w"]
optimal_h = optimal_result["h"]
optimal_n = optimal_result["n"]
optimal_return = optimal_result["return"]

# Display the optimal parameters and the corresponding return
print(f"Optimal Rolling Window (w): {optimal_w}")
print(f"Optimal Holding Period (h): {optimal_h}")
print(f"Optimal Moving Average Window (n): {optimal_n}")
print(f"Max Return: {optimal_return:.2%}")

# %% [markdown]
# # 7

# %%
# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 18)

# Convert Date to datetime
train['Date'] = pd.to_datetime(train['Date'])
train.set_index('Date', inplace=True)

# Strategy parameters (using the optimal values)
w = 5 # Rolling window for EPS
h = 325  # Holding period
n = 3 # Moving average window multiplier

# Compute strategy components
max_eps = train["SP500_EPS_calculated"].rolling(5).max()
min_eps = train["SP500_EPS_calculated"].rolling(w).min()
rel_pe_ma = train["rel_pe"].rolling(n * 21).mean()

# Generate signals
long_signal = (
    (train["SP500_EPS"] >= max_eps) &
    (train["rel_pe"] < rel_pe_ma) &
    (train["eps_momentum"] == 1)
)
short_signal = (
    (train["SP500_EPS"] <= min_eps) &
    (train["rel_pe"] > rel_pe_ma) &
    (train["eps_momentum"] == -1)
)

# %%
# Initialize position tracking variables
positions = pd.Series(0, index=train.index)
entries = pd.Series(0, index=train.index)
exits = pd.Series(0, index=train.index)
holding_days = pd.Series(0, index=train.index)

# Apply the strategy logic
in_position = 0
position_start = None
holding_counter = 0

for i, date in enumerate(train.index):
    if i > 0:
        prev_date = train.index[i-1]
        
        # Check if we're in a position
        if in_position != 0:
            positions[date] = in_position
            holding_counter += 1
            
            # Check if we need to exit
            if holding_counter >= h:
                exits[date] = in_position
                in_position = 0
                holding_counter = 0
                holding_days[date] = 0
            else:
                holding_days[date] = holding_counter
        # Check for new signals if not in a position
        elif long_signal[date]:
            in_position = 1
            positions[date] = 1
            entries[date] = 1
            holding_counter = 1
            holding_days[date] = 1
        elif short_signal[date]:
            in_position = -1
            positions[date] = -1
            entries[date] = -1
            holding_counter = 1
            holding_days[date] = 1

# Calculate returns
train['position'] = positions
train['entry'] = entries
train['exit'] = exits
train['holding_days'] = holding_days
train['returns'] = positions.shift(1) * train["MSFT_price"].pct_change()
train['cum_returns'] = (1 + train['returns']).cumprod()

# Find entry points
entry_points = train[train['entry'] != 0]
exit_points = train[train['exit'] != 0]

# %%
# Find a couple of interesting time periods with trades
def find_interesting_periods(df, n_periods=10, window_size=1000):
    """Find interesting periods with trading activity."""
    entry_dates = df[df['entry'] != 0].index
    
    if len(entry_dates) == 0:
        return []
    
    # Try to find periods with multiple trades
    periods = []
    
    for i in range(min(n_periods, len(entry_dates))):
        # Use different entry points for each period
        idx = i * (len(entry_dates) // n_periods) # // means floor division
        # Selects evenly spaced entries among entry_dates, ensuring we spread out the selected periods.
        if idx >= len(entry_dates):
            break

        # Retrieves the actual date and its index position in df    
        entry_date = entry_dates[idx]
        entry_idx = df.index.get_loc(entry_date)
        
        # Ensure there's enough data before and after
        start_idx = max(0, entry_idx - window_size // 2)
        end_idx = min(len(df), start_idx + window_size)
        
        # Retrieves the actual dates corresponding to the indices
        period_start = df.index[start_idx]
        period_end = df.index[end_idx - 1]
        
        periods.append((period_start, period_end))
    
    return periods

interesting_periods = find_interesting_periods(train)

# If we couldn't find interesting periods, use default
if not interesting_periods:
    # Try to find any period with entries
    entries_exist = train['entry'].any()
    if entries_exist:
        first_entry = train[train['entry'] != 0].index[0]
        idx = train.index.get_loc(first_entry)
        period_start = train.index[max(0, idx - 100)]
        period_end = train.index[min(len(train) - 1, idx + 100)]
        interesting_periods = [(period_start, period_end)]
    else:
        # Default to early period
        period_start = train.index[100]
        period_end = train.index[300]
        interesting_periods = [(period_start, period_end)]

interesting_periods

# %%
# Create visualization for one of these periods
period_start, period_end = interesting_periods[4]
period_data = train.loc[period_start:period_end]

# %%
# Create the visualization with cleaner annotations
fig = plt.figure(figsize=(16, 22))  # Wider and taller figure for better spacing
gs = fig.add_gridspec(6, 1, height_ratios=[3, 1, 1, 1, 1, 2], hspace=0.5)  # Increased spacing between subplots
axes = [fig.add_subplot(gs[i]) for i in range(5)]  # Create first 5 subplots
for i in range(1, 5):
    axes[i].sharex(axes[0])  # Share x axis with first plot

# Define consistent colors for different types of signals
LONG_COLOR = '#2ca02c'  # Green
SHORT_COLOR = '#d62728'  # Red
EXIT_COLOR = '#9467bd'   # Purple
BULLISH_COLOR = '#1f77b4'  # Blue
BEARISH_COLOR = '#ff7f0e'  # Orange

# 1. Price chart with entry/exit points - IMPROVED LAYOUT
ax1 = axes[0]
ax1.plot(period_data.index, period_data['MSFT_price'], label='MSFT Price', color='#1f77b4', linewidth=2.5)

# Add entry and exit markers
long_entries = period_data[period_data['entry'] == 1].index
short_entries = period_data[period_data['entry'] == -1].index
exits_period = period_data[period_data['exit'] != 0].index

if len(long_entries) > 0:
    ax1.scatter(long_entries, period_data.loc[long_entries, 'MSFT_price'], 
                marker='^', color=LONG_COLOR, s=150, label='Long Entry', zorder=5, edgecolor='white', linewidth=1)
if len(short_entries) > 0:
    ax1.scatter(short_entries, period_data.loc[short_entries, 'MSFT_price'], 
                marker='v', color=SHORT_COLOR, s=150, label='Short Entry', zorder=5, edgecolor='white', linewidth=1)
if len(exits_period) > 0:
    ax1.scatter(exits_period, period_data.loc[exits_period, 'MSFT_price'], 
                marker='X', color=EXIT_COLOR, s=150, label='Exit', zorder=5, edgecolor='white', linewidth=1)

# Shade position periods with improved transparency
for i in range(len(period_data) - 1):
    curr_date = period_data.index[i]
    next_date = period_data.index[i+1]
    pos = period_data['position'].iloc[i]
    
    if pos == 1:  # Long position
        ax1.axvspan(curr_date, next_date, alpha=0.2, color=LONG_COLOR)
    elif pos == -1:  # Short position
        ax1.axvspan(curr_date, next_date, alpha=0.2, color=SHORT_COLOR)

# Improved title and styling
ax1.set_title(f'MSFT Price with Strategy Entry/Exit Points (w={w}, h={h}, n={n})', fontsize=16, fontweight='bold', pad=15)
ax1.set_ylabel('Price ($)', fontsize=14, fontweight='bold')
ax1.tick_params(axis='both', which='major', labelsize=12)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left', framealpha=0.9, fontsize=12, edgecolor='gray')

# 2. SP500 EPS with max/min thresholds - IMPROVED LAYOUT
ax2 = axes[1]
ax2.plot(period_data.index, period_data['SP500_EPS_calculated'], label='SP500 EPS', 
         color='#1f77b4', linewidth=2.5)
ax2.plot(period_data.index, max_eps.loc[period_data.index], 
         label='Rolling Max EPS (w-period)', color=LONG_COLOR, linestyle='--', linewidth=2)
ax2.plot(period_data.index, min_eps.loc[period_data.index], 
         label='Rolling Min EPS (w-period)', color=SHORT_COLOR, linestyle='--', linewidth=2)

# Reduce the number of annotations to only key crossing points
# Find the most significant crossings (near entry points)
significant_crossings_max = []
significant_crossings_min = []

for entry_date in long_entries:
    # Find EPS crossings within 20 days before entry
    entry_idx = period_data.index.get_loc(entry_date)
    for i in range(max(0, entry_idx - 20), entry_idx + 1):
        if i > 0 and i < len(period_data):
            curr_date = period_data.index[i]
            prev_date = period_data.index[i-1]
            
            # EPS crosses above max
            if (period_data['SP500_EPS'].iloc[i] >= max_eps.loc[curr_date] and 
                period_data['SP500_EPS'].iloc[i-1] < max_eps.loc[prev_date]):
                significant_crossings_max.append(curr_date)
                
for entry_date in short_entries:
    # Find EPS crossings within 20 days before entry
    entry_idx = period_data.index.get_loc(entry_date)
    for i in range(max(0, entry_idx - 20), entry_idx + 1):
        if i > 0 and i < len(period_data):
            curr_date = period_data.index[i]
            prev_date = period_data.index[i-1]
            
            # EPS crosses below min
            if (period_data['SP500_EPS'].iloc[i] <= min_eps.loc[curr_date] and 
                period_data['SP500_EPS'].iloc[i-1] > min_eps.loc[prev_date]):
                significant_crossings_min.append(curr_date)

# Add vertical lines at significant crossings
for date in significant_crossings_max:
    ax2.axvline(date, color=LONG_COLOR, linestyle=':', alpha=0.8, linewidth=1.5)
    ax2.annotate('EPS ≥ Max', xy=(date, period_data.loc[date, 'SP500_EPS_calculated']),
               xytext=(0, 15), textcoords='offset points', fontsize=10, ha='center',
               color=LONG_COLOR, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", fc='white', alpha=0.9, ec=LONG_COLOR))
    
for date in significant_crossings_min:
    ax2.axvline(date, color=SHORT_COLOR, linestyle=':', alpha=0.8, linewidth=1.5)
    ax2.annotate('EPS ≤ Min', xy=(date, period_data.loc[date, 'SP500_EPS_calculated']),
               xytext=(0, -25), textcoords='offset points', fontsize=10, ha='center',
               color=SHORT_COLOR, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", fc='white', alpha=0.9, ec=SHORT_COLOR))

# Improved title and styling
ax2.set_title('SP500 EPS with Rolling Max/Min Thresholds', fontsize=14, fontweight='bold', pad=15)
ax2.set_ylabel('EPS', fontsize=14, fontweight='bold')
ax2.tick_params(axis='both', which='major', labelsize=12)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right', framealpha=0.9, fontsize=12, edgecolor='gray')

# 3. Relative P/E with moving average - IMPROVED LAYOUT
ax3 = axes[2]
ax3.plot(period_data.index, period_data['rel_pe'], label='Relative P/E', 
         color='#1f77b4', linewidth=2.5)
ax3.plot(period_data.index, rel_pe_ma.loc[period_data.index], 
         label=f'Moving Avg ({n} months)', color=BULLISH_COLOR, linestyle='--', linewidth=2)

# Find the most significant crossovers (near entry points)
significant_crossovers_below = []
significant_crossovers_above = []

for entry_date in long_entries:
    # Find P/E crossovers within 20 days before entry
    entry_idx = period_data.index.get_loc(entry_date)
    for i in range(max(0, entry_idx - 20), entry_idx + 1):
        if i > 0 and i < len(period_data):
            curr_date = period_data.index[i]
            prev_date = period_data.index[i-1]
            
            # rel_pe crosses below MA (bullish)
            if (period_data['rel_pe'].iloc[i] < rel_pe_ma.loc[curr_date] and 
                period_data['rel_pe'].iloc[i-1] >= rel_pe_ma.loc[prev_date]):
                significant_crossovers_below.append(curr_date)
                
for entry_date in short_entries:
    # Find P/E crossovers within 20 days before entry
    entry_idx = period_data.index.get_loc(entry_date)
    for i in range(max(0, entry_idx - 20), entry_idx + 1):
        if i > 0 and i < len(period_data):
            curr_date = period_data.index[i]
            prev_date = period_data.index[i-1]
            
            # rel_pe crosses above MA (bearish)
            if (period_data['rel_pe'].iloc[i] > rel_pe_ma.loc[curr_date] and 
                period_data['rel_pe'].iloc[i-1] <= rel_pe_ma.loc[prev_date]):
                significant_crossovers_above.append(curr_date)

# Add vertical lines and annotations at significant crossovers
for date in significant_crossovers_below:
    ax3.axvline(date, color=LONG_COLOR, linestyle=':', alpha=0.8, linewidth=1.5)
    ax3.annotate('P/E < MA', xy=(date, period_data.loc[date, 'rel_pe']),
               xytext=(0, 15), textcoords='offset points', fontsize=10, ha='center',
               color=LONG_COLOR, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", fc='white', alpha=0.9, ec=LONG_COLOR))
    
for date in significant_crossovers_above:
    ax3.axvline(date, color=SHORT_COLOR, linestyle=':', alpha=0.8, linewidth=1.5)
    ax3.annotate('P/E > MA', xy=(date, period_data.loc[date, 'rel_pe']),
               xytext=(0, -25), textcoords='offset points', fontsize=10, ha='center',
               color=SHORT_COLOR, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", fc='white', alpha=0.9, ec=SHORT_COLOR))

# Improved title and styling
ax3.set_title('Relative P/E Ratio with Moving Average', fontsize=14, fontweight='bold', pad=15)
ax3.set_ylabel('MSFT P/E / SP500 P/E', fontsize=14, fontweight='bold')
ax3.tick_params(axis='both', which='major', labelsize=12)
ax3.grid(True, alpha=0.3)
ax3.legend(loc='upper right', framealpha=0.9, fontsize=12, edgecolor='gray')

# 4. EPS Momentum - Improved visualization
ax4 = axes[3]
ax4.clear()  # Clear previous plot

# Add a more informative title
ax4.set_title('EPS Momentum (20-day): Direction of MSFT EPS Movement', fontsize=14)

# Use a step plot instead of bars for clearer visualization
ax4.step(period_data.index, period_data['eps_momentum'], where='post', 
         linewidth=2, color='blue', label='EPS Momentum Indicator')

# Fill areas between line and zero - KEEPING THE RED AND GREEN SHADED AREAS
ax4.fill_between(period_data.index, period_data['eps_momentum'], 0,
                where=(period_data['eps_momentum'] > 0),
                color=LONG_COLOR, alpha=0.3, interpolate=True,
                label='Positive Momentum Zone')
ax4.fill_between(period_data.index, period_data['eps_momentum'], 0,
                where=(period_data['eps_momentum'] < 0),
                color=SHORT_COLOR, alpha=0.3, interpolate=True,
                label='Negative Momentum Zone')

# Add horizontal line at zero
ax4.axhline(0, color='black', linestyle='-', linewidth=0.5)

# Add labels for momentum states
for i in range(len(period_data) - 1):
    curr_date = period_data.index[i]
    mom = period_data['eps_momentum'].iloc[i]
    
    # Only label the first day of each momentum state
    if i == 0 or period_data['eps_momentum'].iloc[i] != period_data['eps_momentum'].iloc[i-1]:
        # Add labeled vertical lines for momentum changes
        if i > 0:  # Not the first point
            ax4.axvline(curr_date, color='blue', linestyle=':', alpha=0.7)
        
        label = "MSFT EPS Rising" if mom == 1 else "MSFT EPS Falling"
        color = LONG_COLOR if mom == 1 else SHORT_COLOR
        
        # Position label at start of section
        x_pos = curr_date
        y_pos = 1.1 if mom == 1 else -1.1
        
        # Add text label
        ax4.annotate(label, xy=(x_pos, y_pos), xytext=(0, 5 if mom == 1 else -5),
                   textcoords='offset points', ha='center', fontsize=9,
                   color=color, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", fc='white', alpha=0.8))

# Add explanation text box about momentum calculation
momentum_explanation = """
EPS Momentum: Calculated as sign of 20-day EPS change
+1: MSFT EPS is higher than 20 days ago (rising)
-1: MSFT EPS is lower than 20 days ago (falling)
"""
props = dict(boxstyle='round', facecolor='lightblue', alpha=0.5)
ax4.text(0.02, 0.05, momentum_explanation, transform=ax4.transAxes, fontsize=9,
        verticalalignment='bottom', bbox=props)

# Set y-axis limits with some padding
ax4.set_ylim(-1.5, 1.5)
ax4.set_yticks([-1, 0, 1])
ax4.set_yticklabels(['Negative', 'Neutral', 'Positive'])
ax4.set_ylabel('Momentum', fontsize=12)

# Add legend
ax4.legend(loc='upper left', framealpha=0.8, fontsize=8)

# 5. Position and holding period
ax5 = axes[4]
ax5.step(period_data.index, period_data['position'], where='post', 
         label='Position', color='blue', linewidth=2)
ax5.axhline(0, color='black', linestyle='-', linewidth=0.5)

# Add holding period markers more clearly
for entry_date in period_data[period_data['entry'] != 0].index:
    position_idx = period_data.index.get_loc(entry_date)
    pos = period_data['position'].iloc[position_idx]
    
    # Choose color based on position type
    arrow_color = LONG_COLOR if pos == 1 else SHORT_COLOR
    
    # Only annotate each position once
    ax5.annotate(f"Hold {h} days", 
               xy=(entry_date, pos),
               xytext=(0, 25 if pos == 1 else -25),
               textcoords='offset points',
               fontsize=10, fontweight='bold',
               color=arrow_color,
               bbox=dict(boxstyle="round,pad=0.3", fc='white', alpha=0.8),
               arrowprops=dict(arrowstyle="->", color=arrow_color, lw=1.5))

ax5.set_title('Strategy Position', fontsize=14)
ax5.set_ylabel('Position', fontsize=12)
ax5.set_yticks([-1, 0, 1])
ax5.set_yticklabels(['Short', 'Cash', 'Long'])

# Create custom legend for positions
position_handles = [
    Patch(facecolor=LONG_COLOR, alpha=0.15, label='Long Position'),
    Patch(facecolor=SHORT_COLOR, alpha=0.15, label='Short Position'),
]
ax5.legend(handles=position_handles, loc='upper left', framealpha=0.8)

# Format the x-axis dates
for i in range(4):  # Hide x-axis labels for all but the bottom subplot
    axes[i].tick_params(labelbottom=False)
    
# Show x-axis labels only on the bottom plot (position)
axes[4].tick_params(labelbottom=True)

# Add proper date formatting to the x-axis
date_format = mdates.DateFormatter('%Y-%m')
axes[4].xaxis.set_major_formatter(date_format)

# Use appropriate locator for dates
axes[4].xaxis.set_major_locator(mdates.MonthLocator(interval=3))  # Show every 3 months
axes[4].xaxis.set_minor_locator(mdates.MonthLocator(interval=1))  # Minor ticks every month

# Add x-axis label to the bottom subplot
axes[4].set_xlabel('Date', fontsize=12)

# Create comprehensive legend for signal types
signal_handles = [
    Line2D([0], [0], color=LONG_COLOR, lw=2, linestyle=':', label='Bullish Signal'),
    Line2D([0], [0], color=SHORT_COLOR, lw=2, linestyle=':', label='Bearish Signal'),
    Line2D([0], [0], marker='^', color=LONG_COLOR, lw=0, label='Long Entry'),
    Line2D([0], [0], marker='v', color=SHORT_COLOR, lw=0, label='Short Entry'),
    Line2D([0], [0], marker='X', color=EXIT_COLOR, lw=0, label='Position Exit'),
    Patch(facecolor=LONG_COLOR, alpha=0.15, label='Long Position'),
    Patch(facecolor=SHORT_COLOR, alpha=0.15, label='Short Position'),
]

# Add strategy rules as text
strategy_text = """
Trading Strategy Rules:

Long Entry Conditions (All must be met):
- SP500 EPS ≥ Rolling Max EPS (w-period)
- Relative P/E < Moving Average (n-period)
- EPS Momentum is Positive (+1)

Short Entry Conditions (All must be met):
- SP500 EPS ≤ Rolling Min EPS (w-period)
- Relative P/E > Moving Average (n-period)
- EPS Momentum is Negative (-1)

Exit: After holding for h days
"""

# Create the strategy rules in a separate text area
text_ax = fig.add_subplot(gs[5])
text_ax.axis('off')  # Hide axes

# Add strategy rules text to the dedicated subplot
props = dict(boxstyle='round', facecolor='wheat', alpha=0.4)
text_ax.text(0.5, 0.5, strategy_text, ha='center', va='center', fontsize=12, 
            bbox=props, transform=text_ax.transAxes, wrap=True)
text_ax.set_title("Trading Strategy Rules", fontsize=14, fontweight='bold')

# Create a figure legend with signal handles
fig.legend(handles=signal_handles, loc='lower center', ncol=4, 
           bbox_to_anchor=(0.5, 0.31), framealpha=0.9, fontsize=10)

# Adjust layout
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.subplots_adjust(hspace=0.4)  # Add more space between subplots for x-axis labels
plt.suptitle(f'Fundamental Trading Strategy Visualization\nTraining Period: {period_start.strftime("%Y-%m-%d")} to {period_end.strftime("%Y-%m-%d")}', 
            fontsize=16, y=0.99)

# Show plot
plt.show()

# Print performance stats for the visualization period
period_data = train.loc[period_start:period_end]
period_return = period_data['cum_returns'].iloc[-1] - 1 if len(period_data) > 0 else 0
n_longs = period_data['entry'].eq(1).sum()
n_shorts = period_data['entry'].eq(-1).sum()

print(f"\nStrategy Performance in Visualization Period:")
print(f"Period Return: {period_return:.2%}")
print(f"Number of Long Entries: {n_longs}")
print(f"Number of Short Entries: {n_shorts}")

# Overall strategy performance
total_return = train['cum_returns'].iloc[-1] - 1 if len(train) > 0 else 0
total_longs = train['entry'].eq(1).sum()
total_shorts = train['entry'].eq(-1).sum()

print(f"\nOverall Strategy Performance:")
print(f"Total Return: {total_return:.2%}")
print(f"Total Number of Long Entries: {total_longs}")
print(f"Total Number of Short Entries: {total_shorts}")

# %% [markdown]
# # 8

# %%
df = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/full_data.csv')
train = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/train_data.csv')
test = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/test_data.csv')

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from joblib import Parallel, delayed
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# Ensure dates are properly formatted
train['Date'] = pd.to_datetime(train['Date'])
test['Date'] = pd.to_datetime(test['Date'])

# Set train and test indices
train_indexed = train.copy()
test_indexed = test.copy()
train_indexed.set_index('Date', inplace=True)
test_indexed.set_index('Date', inplace=True)

# Define parameter ranges with safe values (all positive integers)
w_values = list(range(5, 501, 15))
h_values = list(range(5, 501, 10))
n_values = list(range(1, 4, 1))

# Function to compute momentum
def compute_momentum(series, window=20):
    """Simple momentum: 1 if rising, -1 if falling."""
    return (series.diff(window) > 0).astype(int) * 2 - 1

# Strategy evaluation function for a specific parameter set
def vectorized_strategy(df, w, h, n, precomputed_data=None):
    """Apply strategy with given parameters and return performance."""
    # Validate parameters
    w = max(1, int(w))  # Ensure w is a positive integer
    h = max(1, int(h))  # Ensure h is a positive integer
    n = max(1, int(n))  # Ensure n is a positive integer
    
    if precomputed_data is None:
        # Compute necessary data
        max_eps = df["SP500_EPS_calculated"].rolling(w).max()
        min_eps = df["SP500_EPS_calculated"].rolling(w).min()
        df["rel_pe"] = df["MSFT_PE"] / df["SP500_PE"]
        rel_pe_ma = df["rel_pe"].rolling(n * 21).mean()
        df["eps_momentum"] = compute_momentum(df["MSFT_EPS_calculated"], window=20)
    else:
        # Use precomputed data if available
        max_eps = precomputed_data['max_eps'][w]
        min_eps = precomputed_data['min_eps'][w]
        rel_pe_ma = precomputed_data['rel_pe_ma'][n]
    
    # Generate long/short signals
    long_signal = (
        (df["SP500_EPS"] >= max_eps) &
        (df["rel_pe"] < rel_pe_ma) &
        (df["eps_momentum"] == 1)
    )
    short_signal = (
        (df["SP500_EPS"] <= min_eps) &
        (df["rel_pe"] > rel_pe_ma) &
        (df["eps_momentum"] == -1)
    )
    
    # Calculate positions
    positions = pd.Series(0, index=df.index)
    positions[long_signal] = 1
    positions[short_signal] = -1
    
    # Exit after h days (vectorized)
    exit_mask = positions.rolling(h).apply(lambda x: x[0] if len(x) >= h else 0, raw=True)
    positions = positions.where(exit_mask != 0, 0)
    
    # Calculate returns
    returns = positions.shift(1) * df["MSFT_price"].pct_change()
    
    # Calculate cumulative return
    cumulative_return = (1 + returns.fillna(0)).cumprod().iloc[-1] - 1
    
    return cumulative_return, returns, positions

# Function to optimize parameters for a given time period
def optimize_parameters(data, w_values, h_values, n_values):
    """Find optimal parameters for the given data period."""
    print(f"Optimizing parameters for period: {data.index[0]} to {data.index[-1]}")
    print(f"Data size: {len(data)} rows")
    
    # Ensure we have enough data for calculation
    if len(data) < 30:
        print("Warning: Not enough data for optimization. Using default parameters.")
        return 60, 120, 2, 0
    
    # Precompute data for efficiency
    precomputed = {
        'max_eps': {w: data["SP500_EPS_calculated"].rolling(w).max() for w in w_values},
        'min_eps': {w: data["SP500_EPS_calculated"].rolling(w).min() for w in w_values}
    }
    
    # Calculate relative P/E
    data["rel_pe"] = data["MSFT_PE"] / data["SP500_PE"]
    precomputed['rel_pe_ma'] = {n: data["rel_pe"].rolling(n * 21).mean() for n in n_values}
    
    # Calculate EPS momentum (same for all parameter combinations)
    data["eps_momentum"] = compute_momentum(data["MSFT_EPS_calculated"], window=20)
    
    # Generate all parameter combinations
    params = [(w, h, n) for w in w_values for h in h_values for n in n_values]
    
    # Function to evaluate a single parameter set
    def evaluate_params(w, h, n):
        try:
            return_val, _, _ = vectorized_strategy(data, w, h, n, precomputed)
            return w, h, n, return_val
        except Exception as e:
            print(f"Error with parameters w={w}, h={h}, n={n}: {e}")
            return w, h, n, -999.0  # Return a very negative value on error
    
    # Parallel execution
    print("Running parallel parameter optimization...")
    results = Parallel(n_jobs=-1)(
        delayed(evaluate_params)(w, h, n) 
        for w, h, n in params
    )
    
    # Organize results
    results_df = pd.DataFrame(results, columns=["w", "h", "n", "return"])
    
    # Filter out error values
    results_df = results_df[results_df["return"] > -999]
    
    # Find the parameters with the highest return
    if len(results_df) > 0 and results_df["return"].max() > -1:
        optimal_result = results_df.loc[results_df["return"].idxmax()]
        return int(optimal_result["w"]), int(optimal_result["h"]), int(optimal_result["n"]), optimal_result["return"]
    else:
        # Fallback to default parameters if optimization fails
        print("Optimization failed. Using default parameters.")
        return 60, 120, 2, 0

# Function to check for sufficient data in a year
def has_sufficient_data(data, year, min_days=30):
    """Check if a year has enough trading days for optimization."""
    year_data = data[data.index.year == year]
    return len(year_data) >= min_days

# Implement walk-forward optimization
def walk_forward_optimization(train_data, test_data, w_values, h_values, n_values):
    """
    Perform walk-forward optimization with yearly re-optimization.
    Returns parameter history and performance metrics.
    """
    # Create containers for results
    param_history = []
    returns_list = []
    positions_list = []
    
    # Get all years in the test set
    test_years = sorted(test_data.index.year.unique())
    
    # Start with initial training data
    current_train = train_data.copy()
    
    # Default parameters in case optimization fails
    prev_w, prev_h, prev_n = 60, 120, 2
    
    for year in test_years:
        # Get this year's test data
        year_data = test_data[test_data.index.year == year]
        
        if len(year_data) == 0:
            print(f"No data for year {year}, skipping.")
            continue
            
        print(f"\nProcessing year {year}")
        
        try:
            # Optimize parameters using current training data
            w_opt, h_opt, n_opt, best_return = optimize_parameters(current_train, w_values, h_values, n_values)
            
            # Fallback to previous parameters if optimization returns invalid values
            if w_opt <= 0 or h_opt <= 0 or n_opt <= 0:
                print(f"Warning: Invalid parameters for {year}. Using previous valid parameters.")
                w_opt, h_opt, n_opt = prev_w, prev_h, prev_n
            else:
                # Update previous parameters for next iteration
                prev_w, prev_h, prev_n = w_opt, h_opt, n_opt
                
            print(f"Optimal parameters for {year}: w={w_opt}, h={h_opt}, n={n_opt}, training return={best_return:.2%}")
            
            # Store the optimized parameters
            param_history.append({
                'year': year,
                'period_start': year_data.index[0],
                'period_end': year_data.index[-1],
                'w': w_opt,
                'h': h_opt,
                'n': n_opt,
                'in_sample_return': best_return
            })
            
            # Apply the optimized strategy to this year's test data
            _, year_returns, year_positions = vectorized_strategy(year_data, w_opt, h_opt, n_opt)
            
            # Store the results
            returns_list.append(year_returns)
            positions_list.append(year_positions)
            
        except Exception as e:
            print(f"Error processing year {year}: {e}")
            print("Using previous parameters")
            
            # Try using previous parameters if available
            if prev_w > 0 and prev_h > 0 and prev_n > 0:
                try:
                    _, year_returns, year_positions = vectorized_strategy(year_data, prev_w, prev_h, prev_n)
                    
                    # Store the results
                    returns_list.append(year_returns)
                    positions_list.append(year_positions)
                    
                    # Store parameter history with previous values
                    param_history.append({
                        'year': year,
                        'period_start': year_data.index[0],
                        'period_end': year_data.index[-1],
                        'w': prev_w,
                        'h': prev_h,
                        'n': prev_n,
                        'in_sample_return': 0  # We don't know the in-sample return
                    })
                except Exception as e2:
                    print(f"Error applying previous parameters to year {year}: {e2}")
        
        # Add this year's data to the training set for the next iteration
        current_train = pd.concat([current_train, year_data])
    
    # Combine returns and positions from all years
    all_returns = pd.concat(returns_list) if returns_list else pd.Series(dtype=float)
    all_positions = pd.concat(positions_list) if positions_list else pd.Series(dtype=float)
    
    # Calculate cumulative returns
    cumulative_returns = (1 + all_returns.fillna(0)).cumprod()
    
    # Create parameter history DataFrame
    param_history_df = pd.DataFrame(param_history)
    
    return param_history_df, all_returns, all_positions, cumulative_returns

# Run walk-forward optimization
print("Starting walk-forward optimization...")
param_history, returns, positions, cumulative_returns = walk_forward_optimization(
    train_indexed, test_indexed, w_values, h_values, n_values
)

# Calculate performance metrics
total_return = cumulative_returns.iloc[-1] - 1 if len(cumulative_returns) > 0 else 0
annual_return = ((1 + total_return) ** (252 / len(returns)) - 1) if len(returns) > 0 else 0
sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if len(returns) > 0 and returns.std() != 0 else 0
max_drawdown = (cumulative_returns / cumulative_returns.cummax() - 1).min() if len(cumulative_returns) > 0 else 0

print("\nWalk-Forward Backtest Performance Metrics:")
print(f"Total Return: {total_return:.2%}")
print(f"Annualized Return: {annual_return:.2%}")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"Maximum Drawdown: {max_drawdown:.2%}")

# Visualize hyperparameter changes over time
plt.figure(figsize=(16, 12))
plt.suptitle('Hyperparameter Evolution Over Time (Walk-Forward Optimization)', fontsize=16, fontweight='bold')

# Style settings
sns.set_style('whitegrid')
colors = ['#1f77b4', '#2ca02c', '#d62728']  # Blue, Green, Red
markers = ['o', 's', '^']

# Plot rolling window parameter (w)
plt.subplot(3, 1, 1)
plt.plot(param_history['period_start'], param_history['w'], marker=markers[0], 
         linestyle='-', linewidth=2, color=colors[0], markersize=8)
plt.title('Rolling Window Size (w) Evolution', fontsize=14, fontweight='bold', pad=10)
plt.ylabel('Window Size (days)', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

# Add value labels
for i, v in enumerate(param_history['w']):
    plt.text(param_history['period_start'].iloc[i], v + 10, f"{v}", 
             ha='center', va='bottom', fontweight='bold', color=colors[0])

# Plot holding period parameter (h)
plt.subplot(3, 1, 2)
plt.plot(param_history['period_start'], param_history['h'], marker=markers[1], 
         linestyle='-', linewidth=2, color=colors[1], markersize=8)
plt.title('Holding Period (h) Evolution', fontsize=14, fontweight='bold', pad=10)
plt.ylabel('Holding Period (days)', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

# Add value labels
for i, v in enumerate(param_history['h']):
    plt.text(param_history['period_start'].iloc[i], v + 10, f"{v}", 
             ha='center', va='bottom', fontweight='bold', color=colors[1])

# Plot moving average parameter (n)
plt.subplot(3, 1, 3)
plt.plot(param_history['period_start'], param_history['n'], marker=markers[2], 
         linestyle='-', linewidth=2, color=colors[2], markersize=8)
plt.title('Moving Average Window (n) Evolution', fontsize=14, fontweight='bold', pad=10)
plt.ylabel('MA Window (months)', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

# Add value labels
for i, v in enumerate(param_history['n']):
    plt.text(param_history['period_start'].iloc[i], v + 0.1, f"{v}", 
             ha='center', va='bottom', fontweight='bold', color=colors[2])

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# Create a stacked area chart to show parameter evolution together
plt.figure(figsize=(16, 8))

# Normalize parameters for visualization (since they are on different scales)
w_norm = param_history['w'] / param_history['w'].max()
h_norm = param_history['h'] / param_history['h'].max()
n_norm = param_history['n'] / param_history['n'].max()

# Create the stacked chart
plt.stackplot(param_history['period_start'], 
              [w_norm, h_norm, n_norm],
              labels=['Window Size (w)', 'Holding Period (h)', 'MA Window (n)'],
              colors=colors, alpha=0.7)

plt.title('Relative Changes in Optimal Parameters Over Time', fontsize=16, fontweight='bold')
plt.ylabel('Normalized Parameter Value', fontsize=12, fontweight='bold')
plt.legend(loc='upper left', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

# Add year markers
for date in param_history['period_start']:
    plt.axvline(date, color='black', linestyle='--', alpha=0.2)

plt.tight_layout()
plt.show()

# Visualize strategy performance and parameter changes
plt.figure(figsize=(16, 12))

# Plot cumulative returns
plt.subplot(2, 1, 1)
plt.plot(cumulative_returns.index, cumulative_returns, linewidth=2.5, label='Strategy')

# Add MSFT buy-and-hold comparison
msft_returns = test_indexed['MSFT_price'].pct_change()
msft_cumulative = (1 + msft_returns.fillna(0)).cumprod()
plt.plot(msft_cumulative.index, msft_cumulative, linewidth=2, linestyle='--', 
         color='gray', label='MSFT Buy & Hold')

# Add vertical lines at parameter change points
for i in range(len(param_history)):
    plt.axvline(param_history['period_start'].iloc[i], color='r', linestyle='--', alpha=0.3)
    
plt.title('Cumulative Returns of Walk-Forward Strategy vs Buy & Hold', fontsize=16, fontweight='bold')
plt.ylabel('Cumulative Return', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)
plt.xticks(rotation=45)

# Plot positions and parameter changes
plt.subplot(2, 1, 2)
plt.step(positions.index, positions, where='post', linewidth=2, label='Position')

# Add colored background for different years
year_colors = ['#f5f5f5', '#e6f3ff']  # Alternating light colors
for i, year in enumerate(sorted(positions.index.year.unique())):
    year_data = positions[positions.index.year == year]
    if not year_data.empty:
        plt.axvspan(year_data.index[0], year_data.index[-1], 
                    color=year_colors[i % 2], alpha=0.3)

# Add parameter annotations
for i in range(len(param_history)):
    date = param_history['period_start'].iloc[i]
    w = param_history['w'].iloc[i]
    h = param_history['h'].iloc[i]
    n = param_history['n'].iloc[i]
    
    plt.axvline(date, color='r', linestyle='--', alpha=0.5)
    plt.text(date, 0, f"w={w}\nh={h}\nn={n}", 
             rotation=90, verticalalignment='center', fontsize=10,
             bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'))

plt.title('Trading Positions with Parameter Changes', fontsize=16, fontweight='bold')
plt.ylabel('Position', fontsize=12, fontweight='bold')
plt.yticks([-1, 0, 1], ['Short', 'Cash', 'Long'])
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Skip the heatmap if there are too few data points or if pivot fails
try:
    if len(param_history) > 2:
        # Create a heatmap visualization of parameter combinations
        plt.figure(figsize=(10, 8))
        heatmap_data = param_history.pivot_table(
            index='w', columns='h', values='n', aggfunc='mean')
        sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.1f',
                    linewidths=.5, cbar_kws={'label': 'Avg. Moving Average Window (n)'})
        plt.title('Parameter Combination Heatmap', fontsize=16, fontweight='bold')
        plt.xlabel('Holding Period (h)', fontsize=12, fontweight='bold')
        plt.ylabel('Window Size (w)', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.show()
    else:
        print("Not enough data points for heatmap visualization")
except Exception as e:
    print(f"Could not create heatmap: {e}")

# %% [markdown]
# # 9

# %%
# Function to compute momentum (used to calculate signals)
def compute_momentum(series, window=20):
    """Simple momentum: 1 if rising, -1 if falling."""
    return (series.diff(window) > 0).astype(int) * 2 - 1

# Function to calculate signals based on fundamentals and parameters
def calculate_signals(data, param_history):
    """Calculate signals for each period using optimized parameters."""
    # Create containers for signals and indicators
    signals = pd.DataFrame(index=data.index)
    signals['price'] = data['MSFT_price']
    signals['long_signal'] = False
    signals['short_signal'] = False
    signals['eps'] = data['SP500_EPS_calculated']
    signals['max_eps'] = np.nan
    signals['min_eps'] = np.nan
    signals['rel_pe'] = data['MSFT_PE'] / data['SP500_PE']
    signals['rel_pe_ma'] = np.nan
    signals['eps_momentum'] = compute_momentum(data['MSFT_EPS_calculated'], window=20)
    
    # For each period, apply optimized parameters
    for _, row in param_history.iterrows():
        period_start = row['period_start']
        period_end = row['period_end']
        w = int(row['w'])
        n = int(row['n'])
        
        # Get data for this period
        period_mask = (data.index >= period_start) & (data.index <= period_end)
        if not any(period_mask):
            continue
            
        # Calculate indicators for this period
        max_eps = data['SP500_EPS_calculated'].rolling(w).max()
        min_eps = data['SP500_EPS_calculated'].rolling(w).min()
        rel_pe_ma = signals['rel_pe'].rolling(n * 21).mean()
        
        # Store indicators for the period
        signals.loc[period_mask, 'max_eps'] = max_eps[period_mask]
        signals.loc[period_mask, 'min_eps'] = min_eps[period_mask]
        signals.loc[period_mask, 'rel_pe_ma'] = rel_pe_ma[period_mask]
        
        # Calculate signals for this period
        long_signal = (
            (data['SP500_EPS_calculated'][period_mask] >= max_eps[period_mask]) &
            (signals['rel_pe'][period_mask] < rel_pe_ma[period_mask]) &
            (signals['eps_momentum'][period_mask] == 1)
        )
        
        short_signal = (
            (data['SP500_EPS_calculated'][period_mask] <= min_eps[period_mask]) &
            (signals['rel_pe'][period_mask] > rel_pe_ma[period_mask]) &
            (signals['eps_momentum'][period_mask] == -1)
        )
        
        # Store signals
        signals.loc[period_mask, 'long_signal'] = long_signal
        signals.loc[period_mask, 'short_signal'] = short_signal
    
    return signals

# Calculate forecast signals
signals = calculate_signals(test_indexed, param_history)

# Identify position changes (entries and exits)
position_changes = positions.diff().fillna(0)
entries_long = position_changes[position_changes == 1].index
entries_short = position_changes[position_changes == -1].index
exits = position_changes[position_changes.abs() > 0].index.difference(entries_long.union(entries_short))

# Create visualization
plt.figure(figsize=(16, 18))
plt.suptitle('Forecast Signals and Fundamental Indicators', fontsize=18, fontweight='bold')

# Color definitions
LONG_COLOR = '#2ca02c'  # Green
SHORT_COLOR = '#d62728'  # Red
EXIT_COLOR = '#9467bd'   # Purple

# 1. Price chart with signals and trades
ax1 = plt.subplot(4, 1, 1)
ax1.plot(signals.index, signals['price'], color='blue', linewidth=1.5, label='MSFT Price')

# Mark signal points on price chart
ax1.scatter(signals[signals['long_signal']].index, signals[signals['long_signal']]['price'], 
           marker='o', color=LONG_COLOR, s=30, alpha=0.4, label='Long Signal')
ax1.scatter(signals[signals['short_signal']].index, signals[signals['short_signal']]['price'], 
           marker='o', color=SHORT_COLOR, s=30, alpha=0.4, label='Short Signal')

# Mark actual trades
ax1.scatter(entries_long, signals.loc[entries_long, 'price'], 
           marker='^', color=LONG_COLOR, s=100, zorder=5, label='Long Entry')
ax1.scatter(entries_short, signals.loc[entries_short, 'price'], 
           marker='v', color=SHORT_COLOR, s=100, zorder=5, label='Short Entry')
ax1.scatter(exits, signals.loc[exits, 'price'], 
           marker='x', color=EXIT_COLOR, s=100, zorder=5, label='Exit')

# Shade positions
for i in range(len(positions)-1):
    if i >= len(positions):
        continue
    curr_date = positions.index[i]
    next_date = positions.index[i+1]
    pos = positions.iloc[i]
    
    if pos == 1:  # Long position
        ax1.axvspan(curr_date, next_date, alpha=0.15, color=LONG_COLOR)
    elif pos == -1:  # Short position
        ax1.axvspan(curr_date, next_date, alpha=0.15, color=SHORT_COLOR)

ax1.set_title('MSFT Price with Signals and Trades', fontsize=14, fontweight='bold')
ax1.set_ylabel('Price ($)', fontsize=12)
ax1.legend(loc='upper left', framealpha=0.7)
ax1.grid(True, alpha=0.3)

# 2. EPS with max/min thresholds
ax2 = plt.subplot(4, 1, 2, sharex=ax1)
ax2.plot(signals.index, signals['eps'], color='blue', linewidth=1.5, label='SP500 EPS')
ax2.plot(signals.index, signals['max_eps'], linewidth=1, color=LONG_COLOR, 
        linestyle='--', label='Rolling Max (w)')
ax2.plot(signals.index, signals['min_eps'], linewidth=1, color=SHORT_COLOR, 
        linestyle='--', label='Rolling Min (w)')

# Mark signal points
for date in entries_long:
    if date in signals.index:
        ax2.axvline(date, color=LONG_COLOR, linestyle=':', alpha=0.5)
        ax2.scatter(date, signals.loc[date, 'eps'], marker='o', color=LONG_COLOR, s=80, zorder=5)

for date in entries_short:
    if date in signals.index:
        ax2.axvline(date, color=SHORT_COLOR, linestyle=':', alpha=0.5)
        ax2.scatter(date, signals.loc[date, 'eps'], marker='o', color=SHORT_COLOR, s=80, zorder=5)

ax2.set_title('SP500 EPS with Rolling Max/Min Thresholds', fontsize=14, fontweight='bold')
ax2.set_ylabel('EPS', fontsize=12)
ax2.legend(loc='upper left', framealpha=0.7)
ax2.grid(True, alpha=0.3)

# 3. Relative P/E with moving average
ax3 = plt.subplot(4, 1, 3, sharex=ax1)
ax3.plot(signals.index, signals['rel_pe'], color='blue', linewidth=1.5, label='Relative P/E')
ax3.plot(signals.index, signals['rel_pe_ma'], linewidth=1, color='orange', 
        linestyle='--', label='Moving Average (n)')

# Mark signal points
for date in entries_long:
    if date in signals.index:
        ax3.axvline(date, color=LONG_COLOR, linestyle=':', alpha=0.5)
        ax3.scatter(date, signals.loc[date, 'rel_pe'], marker='o', color=LONG_COLOR, s=80, zorder=5)

for date in entries_short:
    if date in signals.index:
        ax3.axvline(date, color=SHORT_COLOR, linestyle=':', alpha=0.5)
        ax3.scatter(date, signals.loc[date, 'rel_pe'], marker='o', color=SHORT_COLOR, s=80, zorder=5)

ax3.set_title('Relative P/E (MSFT P/E / SP500 P/E) with Moving Average', 
             fontsize=14, fontweight='bold')
ax3.set_ylabel('Relative P/E', fontsize=12)
ax3.legend(loc='upper left', framealpha=0.7)
ax3.grid(True, alpha=0.3)

# 4. EPS Momentum
ax4 = plt.subplot(4, 1, 4, sharex=ax1)
ax4.step(signals.index, signals['eps_momentum'], where='post', color='blue', linewidth=1.5)

# Fill areas for positive/negative momentum
ax4.fill_between(signals.index, signals['eps_momentum'], 0,
                where=(signals['eps_momentum'] > 0),
                color=LONG_COLOR, alpha=0.3, label='Positive')
ax4.fill_between(signals.index, signals['eps_momentum'], 0,
                where=(signals['eps_momentum'] < 0),
                color=SHORT_COLOR, alpha=0.3, label='Negative')

# Mark signal points
for date in entries_long:
    if date in signals.index:
        ax4.axvline(date, color=LONG_COLOR, linestyle=':', alpha=0.5)
        ax4.scatter(date, signals.loc[date, 'eps_momentum'], marker='o', color=LONG_COLOR, s=80, zorder=5)

for date in entries_short:
    if date in signals.index:
        ax4.axvline(date, color=SHORT_COLOR, linestyle=':', alpha=0.5)
        ax4.scatter(date, signals.loc[date, 'eps_momentum'], marker='o', color=SHORT_COLOR, s=80, zorder=5)

ax4.set_title('EPS Momentum (20-day)', fontsize=14, fontweight='bold')
ax4.set_ylabel('Momentum', fontsize=12)
ax4.set_yticks([-1, 0, 1])
ax4.set_yticklabels(['Negative', 'Neutral', 'Positive'])
ax4.legend(loc='upper left', framealpha=0.7)
ax4.grid(True, alpha=0.3)
ax4.set_xlabel('Date', fontsize=12, fontweight='bold')

# Format x-axis dates
plt.gcf().autofmt_xdate()
ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax4.xaxis.set_major_locator(mdates.YearLocator())

# Add explanatory text
explanation = """
Signal Logic:
• Long Signal: SP500 EPS ≥ Rolling Max AND Relative P/E < Moving Avg AND EPS Momentum = Positive
• Short Signal: SP500 EPS ≤ Rolling Min AND Relative P/E > Moving Avg AND EPS Momentum = Negative
• Parameters (w, n) are reoptimized annually using walk-forward optimization
"""

plt.figtext(0.5, 0.01, explanation, ha='center', fontsize=12, 
            bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))

plt.tight_layout(rect=[0, 0.05, 1, 0.97])
plt.show()

# Create a zoomed view of a specific period with trade activity
def plot_trade_detail(signals, positions, start_date=None, end_date=None, window=60):
    """Plot a detailed view of a specific trading period."""
    # Find a period with trade activity if dates not provided
    if start_date is None or end_date is None:
        position_changes = positions.diff().fillna(0)
        trade_dates = position_changes[position_changes != 0].index
        
        if len(trade_dates) > 0:
            # Find a date with a trade
            trade_date = trade_dates[len(trade_dates)//2]  # Pick a trade in the middle
            start_date = trade_date - pd.Timedelta(days=window//2)
            end_date = trade_date + pd.Timedelta(days=window//2)
        else:
            start_date = signals.index[0]
            end_date = signals.index[min(len(signals)-1, window)]
    
    # Filter data for the period
    period_signals = signals[(signals.index >= start_date) & (signals.index <= end_date)]
    period_positions = positions[(positions.index >= start_date) & (positions.index <= end_date)]
    
    # Find entries and exits in this period
    position_changes = period_positions.diff().fillna(0)
    entries_long = position_changes[position_changes == 1].index
    entries_short = position_changes[position_changes == -1].index
    exits = position_changes[position_changes.abs() > 0].index.difference(
        entries_long.union(entries_short))
    
    # Create visualization
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    plt.suptitle(f'Detailed Trade Analysis: {start_date.strftime("%Y-%m-%d")} to {end_date.strftime("%Y-%m-%d")}', 
                fontsize=16, fontweight='bold')
    
    # 1. Price with signals, entries and exits
    ax1 = axes[0]
    ax1.plot(period_signals.index, period_signals['price'], 
             color='blue', linewidth=2, label='MSFT Price')
    
    # Plot signal points
    long_signals = period_signals[period_signals['long_signal']]
    short_signals = period_signals[period_signals['short_signal']]
    
    if len(long_signals) > 0:
        ax1.scatter(long_signals.index, long_signals['price'], 
                   marker='o', color=LONG_COLOR, s=50, alpha=0.5, label='Long Signal')
    
    if len(short_signals) > 0:
        ax1.scatter(short_signals.index, short_signals['price'], 
                   marker='o', color=SHORT_COLOR, s=50, alpha=0.5, label='Short Signal')
    
    # Plot entries and exits
    if len(entries_long) > 0:
        ax1.scatter(entries_long, period_signals.loc[entries_long, 'price'], 
                   marker='^', color=LONG_COLOR, s=120, label='Long Entry')
    
    if len(entries_short) > 0:
        ax1.scatter(entries_short, period_signals.loc[entries_short, 'price'], 
                   marker='v', color=SHORT_COLOR, s=120, label='Short Entry')
    
    if len(exits) > 0:
        ax1.scatter(exits, period_signals.loc[exits, 'price'], 
                   marker='x', color=EXIT_COLOR, s=120, label='Exit')
    
    # Shade positions
    for i in range(len(period_positions) - 1):
        curr_date = period_positions.index[i]
        next_date = period_positions.index[i+1]
        pos = period_positions.iloc[i]
        
        if pos == 1:  # Long position
            ax1.axvspan(curr_date, next_date, alpha=0.15, color=LONG_COLOR)
        elif pos == -1:  # Short position
            ax1.axvspan(curr_date, next_date, alpha=0.15, color=SHORT_COLOR)
    
    # Add annotations for entries
    for date in entries_long:
        ax1.annotate('Long', xy=(date, period_signals.loc[date, 'price']),
                   xytext=(0, 20), textcoords='offset points',
                   arrowprops=dict(arrowstyle='->', color=LONG_COLOR),
                   color=LONG_COLOR, fontweight='bold')
    
    for date in entries_short:
        ax1.annotate('Short', xy=(date, period_signals.loc[date, 'price']),
                   xytext=(0, -20), textcoords='offset points',
                   arrowprops=dict(arrowstyle='->', color=SHORT_COLOR),
                   color=SHORT_COLOR, fontweight='bold')
    
    for date in exits:
        ax1.annotate('Exit', xy=(date, period_signals.loc[date, 'price']),
                   xytext=(10, 0), textcoords='offset points',
                   arrowprops=dict(arrowstyle='->', color=EXIT_COLOR),
                   color=EXIT_COLOR, fontweight='bold')
    
    ax1.set_title('MSFT Price with Trading Signals', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=12)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # 2. Show all three fundamental indicators together
    ax2 = axes[1]
    
    # Normalize all indicators to fit on same scale
    eps_norm = (period_signals['eps'] - period_signals['eps'].min()) / \
              (period_signals['eps'].max() - period_signals['eps'].min())
    max_eps_norm = (period_signals['max_eps'] - period_signals['eps'].min()) / \
                  (period_signals['eps'].max() - period_signals['eps'].min())
    min_eps_norm = (period_signals['min_eps'] - period_signals['eps'].min()) / \
                  (period_signals['eps'].max() - period_signals['eps'].min())
    rel_pe_norm = (period_signals['rel_pe'] - period_signals['rel_pe'].min()) / \
                 (period_signals['rel_pe'].max() - period_signals['rel_pe'].min())
    rel_pe_ma_norm = (period_signals['rel_pe_ma'] - period_signals['rel_pe'].min()) / \
                    (period_signals['rel_pe'].max() - period_signals['rel_pe'].min())
    
    # Plot normalized indicators
    ax2.plot(period_signals.index, eps_norm, 
            color='blue', linewidth=2, label='SP500 EPS')
    ax2.plot(period_signals.index, max_eps_norm, 
            color=LONG_COLOR, linestyle='--', linewidth=1.5, label='EPS Max Threshold')
    ax2.plot(period_signals.index, min_eps_norm, 
            color=SHORT_COLOR, linestyle='--', linewidth=1.5, label='EPS Min Threshold')
    ax2.plot(period_signals.index, rel_pe_norm, 
            color='purple', linewidth=2, label='Relative P/E')
    ax2.plot(period_signals.index, rel_pe_ma_norm, 
            color='orange', linestyle='--', linewidth=1.5, label='P/E Moving Avg')
    
    # Add vertical lines at entries
    for date in entries_long.union(entries_short):
        ax2.axvline(date, color='black', linestyle=':', alpha=0.5)
    
    ax2.set_title('Normalized Fundamental Indicators', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Normalized Value', fontsize=12)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # 3. EPS Momentum
    ax3 = axes[2]
    ax3.step(period_signals.index, period_signals['eps_momentum'], where='post', 
            color='blue', linewidth=2, label='EPS Momentum')
    
    # Fill areas
    ax3.fill_between(period_signals.index, period_signals['eps_momentum'], 0,
                    where=(period_signals['eps_momentum'] > 0),
                    color=LONG_COLOR, alpha=0.3, label='Positive')
    ax3.fill_between(period_signals.index, period_signals['eps_momentum'], 0,
                    where=(period_signals['eps_momentum'] < 0),
                    color=SHORT_COLOR, alpha=0.3, label='Negative')
    
    # Add vertical lines at entries
    for date in entries_long.union(entries_short):
        ax3.axvline(date, color='black', linestyle=':', alpha=0.5)
    
    ax3.set_title('EPS Momentum (20-day)', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Momentum', fontsize=12)
    ax3.set_yticks([-1, 0, 1])
    ax3.set_yticklabels(['Negative', 'Neutral', 'Positive'])
    ax3.legend(loc='best')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel('Date', fontsize=12, fontweight='bold')
    
    # Format x-axis dates
    plt.gcf().autofmt_xdate()
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

# Find a period with trade activity and create detailed view
position_changes = positions.diff().fillna(0)
trade_dates = position_changes[position_changes != 0].index

if len(trade_dates) > 0:
    # Find a good example trade
    for i in range(min(5, len(trade_dates))):
        trade_date = trade_dates[i]
        start_date = trade_date - pd.Timedelta(days=30)
        end_date = trade_date + pd.Timedelta(days=30)
        plot_trade_detail(signals, positions, start_date, end_date)
        break
else:
    print("No trades found in the backtest period.")

# Print a summary of forecast signals and trades
print("\nForecast Signal Summary:")
print(f"Total Long Signals: {signals['long_signal'].sum()}")
print(f"Total Short Signals: {signals['short_signal'].sum()}")
print(f"Total Executed Long Trades: {len(entries_long)}")
print(f"Total Executed Short Trades: {len(entries_short)}")
print(f"Signal-to-Trade Ratio: {(len(entries_long) + len(entries_short)) / (signals['long_signal'].sum() + signals['short_signal'].sum()):.2%}")

# %% [markdown]
# # 10

# %%
# Load the 1-Year Treasury data
rf_data = pd.read_csv('/Users/dndn/Desktop/UCLA/MQE/2024-2025 winter/ECON409/Economics 409 Final Project data/1Y_Treasury.csv')
rf_data['observation_date'] = pd.to_datetime(rf_data['observation_date'])
rf_data.set_index('observation_date', inplace=True)
rf_data.columns = ['risk_free_rate']  # Rename for clarity
    
# Convert percentage to decimal
rf_data['risk_free_rate'] = rf_data['risk_free_rate'] / 100.0
    
print(f"Successfully loaded Treasury data with {len(rf_data)} rows")

# %%
# Get strategy returns
strategy_returns = positions.shift(1) * test_indexed['MSFT_price'].pct_change()
    
# Get SP500 returns as benchmark
sp500_returns = test_indexed['SP500_price'].pct_change()
    
# Get buy-and-hold returns
buy_hold_returns = test_indexed['MSFT_price'].pct_change()
    
print("Successfully loaded returns data from previous tasks")

# Make sure all series have the same frequency and are properly aligned
strategy_returns = strategy_returns.asfreq('B').fillna(0)
sp500_returns = sp500_returns.asfreq('B').fillna(0)
buy_hold_returns = buy_hold_returns.asfreq('B').fillna(0)

# %%
# Align Treasury data to returns data
common_dates = strategy_returns.index.intersection(rf_data.index)
if len(common_dates) > 0:
    risk_free_rate = rf_data.loc[common_dates, 'risk_free_rate']
    print(f"Aligned risk-free rate data with {len(common_dates)} common dates")
else:
    print("Warning: No common dates between returns and risk-free rate. Using constant rate.")
    risk_free_rate = 0.02  # Default to 2% if no matching dates

# %%
# Convert daily returns to annual returns for all series
def convert_to_annual_returns(returns):
    """Convert daily returns to annual returns using log return method."""
    # Convert to log returns
    log_returns = np.log(1 + returns)
    
    # Resample to annual frequency (Year-End)
    annual_log_returns = log_returns.resample('A').sum()
    
    # Convert back to simple returns
    annual_returns = np.exp(annual_log_returns) - 1
    
    return annual_returns

# Convert all return series to annual
try:
    annual_strategy_returns = convert_to_annual_returns(strategy_returns)
    annual_sp500_returns = convert_to_annual_returns(sp500_returns)
    annual_buy_hold_returns = convert_to_annual_returns(buy_hold_returns)
    
    # Convert risk-free rate to annual if it's a series
    if isinstance(risk_free_rate, pd.Series):
        annual_rf = risk_free_rate.resample('A').mean()  # Use average annual rate
    else:
        # If it's a constant, use as is (assuming it's already annual)
        annual_rf = risk_free_rate
    
    print(f"Successfully converted returns to annual frequency:")
    print(f"  Strategy: {len(annual_strategy_returns)} years")
    print(f"  SP500: {len(annual_sp500_returns)} years")
    print(f"  Buy & Hold: {len(annual_buy_hold_returns)} years")
except Exception as e:
    print(f"Error converting to annual returns: {e}")
    # Create empty series if conversion fails
    annual_strategy_returns = pd.Series()
    annual_sp500_returns = pd.Series()
    annual_buy_hold_returns = pd.Series()
    annual_rf = risk_free_rate

# %%
# Calculate performance metrics based on annual returns
def calculate_performance_metrics(daily_returns, annual_returns, benchmark_annual, rf_annual, daily_benchmark=None):
    """
    Calculate comprehensive performance metrics based on annual returns.
    
    Parameters:
    daily_returns: daily return series (for detailed statistics)
    annual_returns: annual return series (for primary performance metrics)
    benchmark_annual: annual benchmark returns
    rf_annual: annual risk-free rate
    daily_benchmark: daily benchmark returns (for beta calculation)
    
    Returns:
    Dictionary of calculated metrics
    """
    metrics = {}
    
    # 1. Basic Return Metrics
    
    # Annualized Return (geometric mean of annual returns)
    if len(annual_returns) > 0:
        # Calculate annualized return directly from annual returns (geometric mean)
        total_annual_return = (1 + annual_returns).prod() - 1
        years = len(annual_returns)
        metrics['Annualized Return'] = (1 + total_annual_return) ** (1 / years) - 1
    else:
        # Fallback if no annual data
        total_return = (1 + daily_returns).prod() - 1
        years = len(daily_returns) / 252
        metrics['Annualized Return'] = (1 + total_return) ** (1 / years) - 1
    
    # CCROR (Compound Cumulative Rate of Return)
    metrics['CCROR'] = (1 + daily_returns).prod() - 1
    
    # 2. Risk Metrics
    
    # Max Drawdown
    cumulative_returns = (1 + daily_returns).cumprod()
    rolling_max = cumulative_returns.cummax()
    drawdowns = (cumulative_returns / rolling_max) - 1
    metrics['Max Drawdown'] = drawdowns.min()
    
    # Volatility - use annual standard deviation directly from annual returns
    if len(annual_returns) > 0:
        metrics['Annualized Standard Deviation'] = annual_returns.std()
    else:
        # Fallback to daily volatility * sqrt(252)
        metrics['Annualized Standard Deviation'] = daily_returns.std() * np.sqrt(252)
    
    # Skewness
    metrics['Skewness of returns'] = daily_returns.skew()
    
    # 3. Risk-Adjusted Performance
    
    # Sharpe Ratio using annual data
    if len(annual_returns) > 0 and isinstance(rf_annual, pd.Series):
        # Align annual returns with risk-free rate
        common_years = annual_returns.index.intersection(rf_annual.index)
        if len(common_years) > 0:
            excess_returns = annual_returns.loc[common_years] - rf_annual.loc[common_years]
            metrics['Sharpe Ratio'] = excess_returns.mean() / annual_returns.loc[common_years].std() if annual_returns.loc[common_years].std() > 0 else 0
        else:
            # Fallback to using average annual values
            excess_annual = annual_returns.mean() - (rf_annual.mean() if isinstance(rf_annual, pd.Series) else rf_annual)
            metrics['Sharpe Ratio'] = excess_annual / annual_returns.std() if annual_returns.std() > 0 else 0
    else:
        # If no annual data, calculate from daily
        if isinstance(rf_annual, float):
            daily_rf = (1 + rf_annual) ** (1/252) - 1
        else:
            daily_rf = (1 + rf_annual.mean()) ** (1/252) - 1
        excess_daily = daily_returns - daily_rf
        metrics['Sharpe Ratio'] = excess_daily.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0
    
    # Sortino Ratio
    downside_std = daily_returns[daily_returns < 0].std()
    if isinstance(rf_annual, float):
        daily_rf = (1 + rf_annual) ** (1/252) - 1
    else:
        daily_rf = (1 + rf_annual.mean()) ** (1/252) - 1
    excess_daily = daily_returns - daily_rf
    metrics['Sortino Ratio'] = excess_daily.mean() / downside_std * np.sqrt(252) if downside_std > 0 else 0
    
    # 4. Alpha and Beta
    
    # Ensure we have daily benchmark returns for these calculations
    if daily_benchmark is not None:
        # Align data
        common_idx = daily_returns.index.intersection(daily_benchmark.index)
        returns = daily_returns.loc[common_idx]
        bench = daily_benchmark.loc[common_idx]
        
        # Beta calculation
        cov_matrix = np.cov(returns, bench)
        if cov_matrix.shape == (2, 2) and cov_matrix[1, 1] != 0:
            beta = cov_matrix[0, 1] / cov_matrix[1, 1]
        else:
            beta = 0
        metrics['Beta'] = beta
        
        # Alpha calculation using annual data
        if len(annual_returns) > 0 and len(benchmark_annual) > 0:
            # Use annual data for alpha
            common_years = annual_returns.index.intersection(benchmark_annual.index)
            if len(common_years) > 0:
                if isinstance(rf_annual, pd.Series) and len(rf_annual.index.intersection(common_years)) > 0:
                    rf_vals = rf_annual.loc[common_years]
                    annual_alpha = annual_returns.loc[common_years] - (rf_vals + beta * (benchmark_annual.loc[common_years] - rf_vals))
                    metrics['Alpha'] = annual_alpha.mean()
                else:
                    # Use constant risk-free rate
                    rf_val = rf_annual if isinstance(rf_annual, float) else rf_annual.mean()
                    annual_alpha = annual_returns.loc[common_years] - (rf_val + beta * (benchmark_annual.loc[common_years] - rf_val))
                    metrics['Alpha'] = annual_alpha.mean()
            else:
                # Fallback to daily calculation
                if isinstance(rf_annual, float):
                    daily_rf = (1 + rf_annual) ** (1/252) - 1
                else:
                    daily_rf = (1 + rf_annual.mean()) ** (1/252) - 1
                daily_alpha = returns - (daily_rf + beta * (bench - daily_rf))
                metrics['Alpha'] = daily_alpha.mean() * 252
        else:
            # Fallback to daily calculation
            if isinstance(rf_annual, float):
                daily_rf = (1 + rf_annual) ** (1/252) - 1
            else:
                daily_rf = (1 + rf_annual.mean()) ** (1/252) - 1
            daily_alpha = returns - (daily_rf + beta * (bench - daily_rf))
            metrics['Alpha'] = daily_alpha.mean() * 252
        
        # Up/Down market analysis
        up_market = bench > 0
        down_market = bench <= 0
        
        # Up Beta and Alpha
        if up_market.sum() > 0:
            up_returns = returns[up_market]
            up_bench = bench[up_market]
            cov_matrix = np.cov(up_returns, up_bench)
            if cov_matrix.shape == (2, 2) and cov_matrix[1, 1] != 0:
                up_beta = cov_matrix[0, 1] / cov_matrix[1, 1]
            else:
                up_beta = 0
            
            metrics['Up Beta'] = up_beta
            
            # Up Alpha
            if isinstance(rf_annual, float):
                daily_rf = (1 + rf_annual) ** (1/252) - 1
            else:
                daily_rf = (1 + rf_annual.mean()) ** (1/252) - 1
            up_alpha = up_returns - (daily_rf + up_beta * (up_bench - daily_rf))
            metrics['Up Alpha'] = up_alpha.mean() * 252
        else:
            metrics['Up Beta'] = 0
            metrics['Up Alpha'] = 0
        
        # Down Beta and Alpha
        if down_market.sum() > 0:
            down_returns = returns[down_market]
            down_bench = bench[down_market]
            cov_matrix = np.cov(down_returns, down_bench)
            if cov_matrix.shape == (2, 2) and cov_matrix[1, 1] != 0:
                down_beta = cov_matrix[0, 1] / cov_matrix[1, 1]
            else:
                down_beta = 0
            
            metrics['Down Beta'] = down_beta
            
            # Down Alpha
            if isinstance(rf_annual, float):
                daily_rf = (1 + rf_annual) ** (1/252) - 1
            else:
                daily_rf = (1 + rf_annual.mean()) ** (1/252) - 1
            down_alpha = down_returns - (daily_rf + down_beta * (down_bench - daily_rf))
            metrics['Down Alpha'] = down_alpha.mean() * 252
        else:
            metrics['Down Beta'] = 0
            metrics['Down Alpha'] = 0
    else:
        # Set defaults if benchmark not available
        metrics['Alpha'] = 0
        metrics['Beta'] = 0
        metrics['Up Alpha'] = 0
        metrics['Up Beta'] = 0
        metrics['Down Alpha'] = 0
        metrics['Down Beta'] = 0
    
    # 5. Monthly statistics
    
    # Create monthly returns
    monthly_returns = daily_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    
    # Highest and lowest monthly returns
    metrics['Highest Month RoR'] = monthly_returns.max()
    metrics['Lowest Month RoR'] = monthly_returns.min()
    
    # 6. Gini Coefficient
    def gini(returns):
        # Sort returns in ascending order
        sorted_returns = np.sort(returns)
        n = len(sorted_returns)
        if n == 0:
            return np.nan
        
        # Calculate cumulative sum
        cumsum = np.cumsum(sorted_returns)
        # Calculate Gini coefficient using formula
        return (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n if cumsum[-1] != 0 else np.nan
    
    metrics['Gini Coefficient'] = gini(daily_returns.values)
    
    # 7. Return on Account (total return)
    metrics['Return on Account'] = metrics['CCROR']
    
    return metrics

def calculate_statistical_tests(strategy_returns, benchmark_returns, strategy_positions):
    """Calculate statistical tests for the strategy's forecasting ability."""
    # Statistical tests (requires position data)
    wdt_value = np.nan
    wdt_pvalue = np.nan
    bfa_value = np.nan
    bfa_pvalue = np.nan
    
    if strategy_positions is not None:
        try:
            # Align data
            common_index = strategy_returns.index.intersection(benchmark_returns.index).intersection(strategy_positions.index)
            strat_ret = strategy_returns.loc[common_index]
            bench_ret = benchmark_returns.loc[common_index]
            positions = strategy_positions.loc[common_index]
            
            # Weighted Directional Test
            # Group returns by position direction
            long_returns = strat_ret[positions.shift() == 1]
            short_returns = strat_ret[positions.shift() == -1]
            
            if len(long_returns) > 0 and len(short_returns) > 0:
                # Calculate mean returns
                mean_long = long_returns.mean()
                mean_short = short_returns.mean()
                
                # Calculate standard errors
                se_long = long_returns.std() / np.sqrt(len(long_returns))
                se_short = short_returns.std() / np.sqrt(len(short_returns))
                
                # Calculate WDT statistic
                wdt_value = (mean_long - mean_short) / np.sqrt(se_long**2 + se_short**2)
                wdt_pvalue = 2 * (1 - stats.norm.cdf(abs(wdt_value)))
            
            # Binomial Forecast Accuracy Test
            if len(positions) > 0:
                # Calculate direction changes
                market_direction = np.sign(bench_ret)
                forecast_direction = positions.shift()
                
                # Count correct forecasts
                correct_forecasts = (market_direction == forecast_direction).sum()
                total_forecasts = (~forecast_direction.isna() & (forecast_direction != 0)).sum()
                
                if total_forecasts > 0:
                    success_rate = correct_forecasts / total_forecasts
                    expected_rate = 0.5  # Under null hypothesis
                    
                    # Use scipy's binomial test properly
                    try:
                        # Try the newer method first
                        from scipy.stats import binomtest
                        result = binomtest(correct_forecasts, total_forecasts, p=expected_rate)
                        bfa_pvalue = result.pvalue
                    except ImportError:
                        # If not available, calculate manually
                        # Calculate binomial CDF and p-value
                        if correct_forecasts > total_forecasts * expected_rate:
                            # Right-tailed test (success rate > expected)
                            bfa_pvalue = 1 - stats.binom.cdf(correct_forecasts - 1, total_forecasts, expected_rate)
                        else:
                            # Left-tailed test (success rate < expected)
                            bfa_pvalue = stats.binom.cdf(correct_forecasts, total_forecasts, expected_rate)
                    
                    bfa_value = success_rate
        except Exception as e:
            print(f"Error calculating statistical tests: {e}")
    
    return {
        'Weighted Directional Test': wdt_value,
        'WDT p-value': wdt_pvalue,
        'Binomial Forecast Accuracy': bfa_value,
        'BFA p-value': bfa_pvalue
    }

# Calculate metrics using the annual returns
try:
    print("Calculating strategy metrics...")
    strategy_metrics = calculate_performance_metrics(
        strategy_returns, 
        annual_strategy_returns, 
        annual_sp500_returns, 
        annual_rf, 
        sp500_returns
    )
    
    print("Calculating buy & hold metrics...")
    buy_hold_metrics = calculate_performance_metrics(
        buy_hold_returns, 
        annual_buy_hold_returns, 
        annual_sp500_returns, 
        annual_rf, 
        sp500_returns
    )
    
    print("Calculating benchmark metrics...")
    benchmark_metrics = calculate_performance_metrics(
        sp500_returns, 
        annual_sp500_returns, 
        annual_sp500_returns, 
        annual_rf, 
        sp500_returns
    )
    
    # Calculate statistical tests for the strategy
    print("Calculating statistical tests...")
    stat_tests = calculate_statistical_tests(strategy_returns, sp500_returns, positions)
    
    # Add statistical tests to strategy metrics
    strategy_metrics.update(stat_tests)
except Exception as e:
    print(f"Error in metrics calculation: {e}")
    # Create empty dictionaries if calculation fails
    strategy_metrics = {}
    buy_hold_metrics = {}
    benchmark_metrics = {}

# Print results in a nice format
print("\n===== PERFORMANCE METRICS =====\n")
print(f"{'Metric':<30} {'Strategy':<15} {'Buy & Hold':<15} {'Benchmark (SP500)':<15}")
print("="*75)

# List of metrics to display
display_metrics = [
    'Annualized Return', 'CCROR', 'Max Drawdown', 'Skewness of returns',
    'Gini Coefficient', 'Annualized Standard Deviation', 'Alpha', 'Beta',
    'Up Alpha', 'Up Beta', 'Down Alpha', 'Down Beta', 'Sharpe Ratio',
    'Sortino Ratio', 'Return on Account', 'Highest Month RoR', 'Lowest Month RoR'
]

for metric in display_metrics:
    strategy_value = strategy_metrics.get(metric, np.nan)
    buy_hold_value = buy_hold_metrics.get(metric, np.nan)
    benchmark_value = benchmark_metrics.get(metric, np.nan)
    
    # Format the values based on their magnitudes
    if metric in ['Annualized Return', 'CCROR', 'Max Drawdown', 'Return on Account', 
                 'Highest Month RoR', 'Lowest Month RoR']:
        strategy_str = f"{strategy_value:.2%}" if not np.isnan(strategy_value) else "N/A"
        buy_hold_str = f"{buy_hold_value:.2%}" if not np.isnan(buy_hold_value) else "N/A"
        benchmark_str = f"{benchmark_value:.2%}" if not np.isnan(benchmark_value) else "N/A"
    else:
        strategy_str = f"{strategy_value:.4f}" if not np.isnan(strategy_value) else "N/A"
        buy_hold_str = f"{buy_hold_value:.4f}" if not np.isnan(buy_hold_value) else "N/A"
        benchmark_str = f"{benchmark_value:.4f}" if not np.isnan(benchmark_value) else "N/A"
    
    print(f"{metric:<30} {strategy_str:<15} {buy_hold_str:<15} {benchmark_str:<15}")

# Print statistical tests separately (only for strategy)
print("\n===== STATISTICAL TESTS (Strategy Only) =====\n")

# Weighted Directional Test
wdt_value = strategy_metrics.get('Weighted Directional Test', np.nan)
wdt_pvalue = strategy_metrics.get('WDT p-value', np.nan)

print("Weighted Directional Test:")
if not np.isnan(wdt_value) and not np.isnan(wdt_pvalue):
    print(f"  Value: {wdt_value:.4f}")
    print(f"  p-value: {wdt_pvalue:.4f}")
    print(f"  Interpretation: {'Statistically significant directional forecasting ability' if wdt_pvalue < 0.05 else 'No significant directional forecasting ability'}")
else:
    print("  Not applicable or insufficient data")

# Binomial Forecast Accuracy
bfa_value = strategy_metrics.get('Binomial Forecast Accuracy', np.nan)
bfa_pvalue = strategy_metrics.get('BFA p-value', np.nan)

print("\nBinomial Forecast Accuracy Test:")
if not np.isnan(bfa_value) and not np.isnan(bfa_pvalue):
    print(f"  Success Rate: {bfa_value:.2%}")
    print(f"  p-value: {bfa_pvalue:.4f}")
    print(f"  Interpretation: {'Significantly better than random' if bfa_pvalue < 0.05 else 'Not significantly better than random'}")
else:
    print("  Not applicable or insufficient data")

# %%
# Visualization
if len(strategy_metrics) > 0 and len(buy_hold_metrics) > 0 and len(benchmark_metrics) > 0:
    try:
        # Plot key performance metrics comparison
        metrics_to_plot = ['Annualized Return', 'Sharpe Ratio', 'Max Drawdown', 'Sortino Ratio']
        strategy_values = [strategy_metrics.get(m, 0) for m in metrics_to_plot]
        buy_hold_values = [buy_hold_metrics.get(m, 0) for m in metrics_to_plot]
        benchmark_values = [benchmark_metrics.get(m, 0) for m in metrics_to_plot]
        
        plt.figure(figsize=(12, 6))
        x = range(len(metrics_to_plot))
        width = 0.25
        
        plt.bar([i - width for i in x], strategy_values, width, label='Strategy')
        plt.bar(x, buy_hold_values, width, label='Buy & Hold')
        plt.bar([i + width for i in x], benchmark_values, width, label='S&P 500')
        
        plt.xlabel('Metrics')
        plt.ylabel('Values')
        plt.title('Performance Comparison')
        plt.xticks(x, metrics_to_plot)
        plt.legend()
        
        # Adjust y-axis for Max Drawdown (negative value)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
        
        # Create returns distribution plots
        plt.figure(figsize=(15, 6))
        
        # Strategy returns
        plt.subplot(1, 3, 1)
        sns.histplot(strategy_returns.dropna(), kde=True, bins=50)
        plt.axvline(x=0, color='red', linestyle='--')
        plt.title('Strategy Returns Distribution')
        plt.xlabel('Daily Return')
        plt.ylabel('Frequency')
        
        # Buy & Hold returns
        plt.subplot(1, 3, 2)
        sns.histplot(buy_hold_returns.dropna(), kde=True, bins=50)
        plt.axvline(x=0, color='red', linestyle='--')
        plt.title('Buy & Hold Returns Distribution')
        plt.xlabel('Daily Return')
        
        # Benchmark returns
        plt.subplot(1, 3, 3)
        sns.histplot(sp500_returns.dropna(), kde=True, bins=50)
        plt.axvline(x=0, color='red', linestyle='--')
        plt.title('S&P 500 Returns Distribution')
        plt.xlabel('Daily Return')
        
        plt.tight_layout()
        plt.show()
        
        # Create performance plots
        cumulative_strategy = (1 + strategy_returns).cumprod()
        cumulative_buy_hold = (1 + buy_hold_returns).cumprod()
        cumulative_sp500 = (1 + sp500_returns).cumprod()
        
        # Create drawdown comparison plot
        drawdown_strategy = (cumulative_strategy / cumulative_strategy.cummax()) - 1
        drawdown_buy_hold = (cumulative_buy_hold / cumulative_buy_hold.cummax()) - 1
        drawdown_sp500 = (cumulative_sp500 / cumulative_sp500.cummax()) - 1
        
        plt.figure(figsize=(14, 7))
        plt.plot(drawdown_strategy, label='Strategy', color='blue')
        plt.plot(drawdown_buy_hold, label='Buy & Hold', color='green')
        plt.plot(drawdown_sp500, label='S&P 500', color='red')
        plt.title('Drawdown Comparison')
        plt.xlabel('Date')
        plt.ylabel('Drawdown')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Create a cumulative returns plot
        plt.figure(figsize=(14, 7))
        plt.plot(cumulative_strategy, label='Strategy', color='blue')
        plt.plot(cumulative_buy_hold, label='Buy & Hold', color='green')
        plt.plot(cumulative_sp500, label='S&P 500', color='red')
        plt.title('Cumulative Returns Comparison')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Create a visualization of annual returns
        plt.figure(figsize=(14, 7))
        
        # Plot annual returns as bar chart
        width = 0.25
        x = np.arange(len(annual_strategy_returns))
        
        # Only plot years that exist in all series
        common_years = annual_strategy_returns.index.intersection(
            annual_buy_hold_returns.index.intersection(annual_sp500_returns.index)
        )
        
        if len(common_years) > 0:
            strat_annual = annual_strategy_returns.loc[common_years]
            bh_annual = annual_buy_hold_returns.loc[common_years]
            sp_annual = annual_sp500_returns.loc[common_years]
            
            # Get years as strings for x-axis
            years = [str(year.year) for year in common_years]
            x = np.arange(len(years))
            
            plt.bar(x - width, strat_annual, width, label='Strategy', color='blue')
            plt.bar(x, bh_annual, width, label='Buy & Hold', color='green')
            plt.bar(x + width, sp_annual, width, label='S&P 500', color='red')
            
            plt.xlabel('Year')
            plt.ylabel('Annual Return')
            plt.title('Annual Returns by Year')
            plt.xticks(x, years, rotation=45)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print(f"Error creating plots: {e}")
else:
    print("\nSkipping plots due to missing metrics")

# %%



