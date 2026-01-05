import matplotlib.pyplot as plt
import numpy as np
import json
import matplotlib.font_manager as font_manager

# --- 1. ACL Style Settings ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['figure.dpi'] = 300

# --- 2. Read Data from scalars.json ---
log_path = 'scalars.json'
steps = []
losses = []

print(f"Reading data from {log_path}...")
try:
    with open(log_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line)
                # We use 'loss_mask' as it is most relevant to the segmentation task
                # You can also use 'loss' (total loss)
                if 'step' in data and 'loss_mask' in data:
                    steps.append(data['step'])
                    losses.append(data['loss_mask'])
            except json.JSONDecodeError:
                continue
except Exception as e:
    print(f"Error reading file: {e}")
    exit(1)

if not steps:
    print("No data found in scalars.json!")
    exit(1)

print(f"Found {len(steps)} data points.")

# Convert to numpy arrays
steps = np.array(steps)
losses = np.array(losses)

# Sort by step just in case
idx = np.argsort(steps)
steps = steps[idx]
losses = losses[idx]

# --- 3. Process Data ---
# Smooth the loss curve (Moving Average)
def moving_average(a, n=100):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

# Apply smoothing
window_size = 500  # Adjust window size for smoothness
if len(losses) > window_size:
    losses_smooth = moving_average(losses, n=window_size)
    steps_smooth = steps[window_size-1:]
else:
    losses_smooth = losses
    steps_smooth = steps

# Calculate Warmup Scale
# Assuming total_iters based on the last step in the log
total_iters = steps[-1]
warmup_ratio = 0.1 # Default from cma_warmup_hook.py
warmup_steps = total_iters * warmup_ratio
cma_scale = np.minimum(1.0, steps_smooth / warmup_steps)

print(f"Total steps: {total_iters}, Warmup steps: {warmup_steps}")

# --- 4. Plotting (Dual Axis) ---
fig, ax1 = plt.subplots(figsize=(8, 5))

# Plot Loss on Left Axis
color_loss = '#1f77b4'  # ACL Blue
# We plot Loss. Note: Lower is better.
line1, = ax1.plot(steps_smooth, losses_smooth, color=color_loss, linewidth=1.5, label='Training Mask Loss')
ax1.set_xlabel('Training Iterations')
ax1.set_ylabel('Mask Loss (Lower is Better)', color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.grid(True, linestyle=':', alpha=0.6)

# Plot Warmup Scale on Right Axis
ax2 = ax1.twinx()
color_warmup = '#ff7f0e' # Orange
line2, = ax2.plot(steps_smooth, cma_scale, color=color_warmup, linestyle='--', linewidth=2.0, label='CMA Residual Scale $\omega$')
ax2.set_ylabel('CMA Residual Scale $\omega$', color=color_warmup)
ax2.tick_params(axis='y', labelcolor=color_warmup)
ax2.set_ylim(0, 1.1)

# --- 5. Legend and Annotations ---
lines = [line1, line2]
labels = [l.get_label() for l in lines]
# Changed location to 'center right' to avoid blocking the curves
ax1.legend(lines, labels, loc='center right', frameon=True, framealpha=0.9, edgecolor='gray')

# Mark Warmup End
plt.axvline(x=warmup_steps, color='gray', linestyle='-', alpha=0.3, linewidth=1)
plt.text(warmup_steps + (total_iters*0.02), 0.5, 'Warmup End', color='gray', fontsize=10, rotation=90, transform=ax2.transData)

plt.tight_layout()

# Save
output_pdf = 'figure2_training_dynamics_real.pdf'
output_png = 'figure2_training_dynamics_real.png'
plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
plt.savefig(output_png, format='png', dpi=300, bbox_inches='tight')
print(f"Figure 2 saved as {output_pdf} and {output_png}")
