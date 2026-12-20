import numpy as np
import matplotlib.pyplot as plt

# Setup the dark theme seen in the screenshot
plt.style.use('dark_background')

# Simulate the X axis (Time in seconds)
x = np.linspace(0, 100, 1000)
y = np.zeros_like(x)

# Helper for gaussian spikes
def add_peak(x_loc, x_center, width, height=1.0):
    return height * np.exp(-((x_loc - x_center)**2) / (2 * width**2))

# Helper for flat-top blocks (sigmoid approximation)
def add_block(x_loc, start, end):
    return 1 / (1 + np.exp(-1.5*(x_loc - start))) * 1 / (1 + np.exp(1.5*(x_loc - end)))

# Add peaks mirroring the user's graph
y += add_peak(x, 15, 1.5)             # First spike
y += add_peak(x, 25, 2.5)             # Second spike
y += add_peak(x, 40, 1.5)             # Third spike
y += add_block(x, 50, 65)             # First flat plateau block
y += add_block(x, 80, 93)             # Second flat plateau block
y += add_peak(x, 102, 1)              # Edge spike at the end

# Clip limits to 0 and 1
y = np.clip(y, 0, 1)

# Create the figure
fig, ax = plt.subplots(figsize=(10, 4.5), facecolor='#161618')
ax.set_facecolor('#161618')

# Plot the main red line
ax.plot(x, y, color='#f23c5e', linewidth=3.5)

# Add that slight red glow/fill underneath
ax.fill_between(x, y, color='#f23c5e', alpha=0.15)

# Set the requested Axis Titles
ax.set_xlabel('Elapsed Time (Seconds)', color='#ccd0d5', fontsize=12, labelpad=15, fontweight='bold')
ax.set_ylabel('Mobile Detection State (Confidence Ratio)', color='#ccd0d5', fontsize=12, labelpad=15, fontweight='bold')
ax.set_title('📱 MOBILE DETECTED RATIOS', color='white', loc='left', pad=20, fontsize=14, fontweight='bold')

# Format the grid and ticks
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#444')
ax.spines['left'].set_color('#444')
ax.tick_params(colors='#aaa')

ax.set_ylim(-0.05, 1.1)
ax.set_yticks([0, 0.5, 1])
ax.set_yticklabels(['0.0 (Absent)', '0.5', '1.0 (Present)'], fontweight='bold')

plt.tight_layout()
plt.savefig('labeled_mobile_ratio.png', dpi=200, facecolor=fig.get_facecolor(), edgecolor='none')
print("Graph saved to labeled_mobile_ratio.png")
