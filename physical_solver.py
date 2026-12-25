
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================

rng = np.random.default_rng(42)

g = 9.81
pitch_length = 20.1168

number_of_bins = 20
samples_per_bin = 50

bins = np.linspace(
    0,
    pitch_length,
    number_of_bins + 1
)

bin_width = pitch_length / number_of_bins

counts = np.zeros(number_of_bins, dtype=int)

inputs = []
outputs = []
phases = []

total_generated = 0
total_rejected = 0


# ==========================================
# 2. DATASET GENERATION
# ==========================================

while np.any(counts < samples_per_bin):

    total_generated += 1

    # --------------------------------------
    # Random physical parameters
    # --------------------------------------

    speed_kmh = rng.uniform(80, 150)
    speed = speed_kmh / 3.6

    theta = np.deg2rad(rng.uniform(5, 20))

    ux = speed * np.cos(theta)
    uy = speed * np.sin(theta)

    h0 = rng.uniform(1.5, 2.2)
    e = rng.uniform(0.25, 0.53)

    # --------------------------------------
    # First impact time
    # Downward-positive convention
    # --------------------------------------

    ti = (
        -uy + np.sqrt(uy**2 + 2*g*h0)
    ) / g

    vy_before = uy + g*ti

    vy_after = -e * vy_before

    rebound_time = 2 * e * vy_before / g

    # --------------------------------------
    # Random phase and observation time
    # --------------------------------------

    phase = rng.integers(0, 2)

    if phase == 0:

        # Pre-impact
        t = rng.uniform(0, ti)

        y = (
            -h0
            + uy*t
            + 0.5*g*t**2
        )

    else:

        # Post-impact
        tau = rng.uniform(0.05, 0.95) * rebound_time

        t = ti + tau

        y = (
            vy_after*tau
            + 0.5*g*tau**2
        )

    # --------------------------------------
    # Calculate trajectory
    # --------------------------------------

    x_candidate = ux * t

    height_candidate = -y

    # --------------------------------------
    # Physical validity checks
    # --------------------------------------

    valid = (
        np.isfinite(x_candidate)
        and np.isfinite(height_candidate)
        and np.isfinite(t)
        and 0 <= x_candidate <= pitch_length
        and height_candidate >= -1e-9
        and t < ti + rebound_time
    )

    if not valid:
        total_rejected += 1
        continue

    # --------------------------------------
    # Identify spatial bin
    # --------------------------------------

    bin_index = np.searchsorted(
        bins,
        x_candidate,
        side="right"
    ) - 1

    if bin_index == number_of_bins:
        bin_index -= 1

    # --------------------------------------
    # EXACTLY 100 samples per bin
    # --------------------------------------

    if counts[bin_index] >= samples_per_bin:

        total_rejected += 1
        continue

    # Accept sample
    inputs.append([
        ux, uy, h0, e, t
    ])

    outputs.append([
        x_candidate, height_candidate
    ])

    phases.append(phase)

    counts[bin_index] += 1


# ==========================================
# 3. CONVERT TO NUMPY ARRAYS
# ==========================================

X = np.array(inputs, dtype=np.float64)
Y = np.array(outputs, dtype=np.float64)

phase_array = np.array(phases, dtype=int)


# ==========================================
# 4. DATASET SUMMARY
# ==========================================

print("PROJECT YORKER DATASET")
print("----------------------")

print("Input shape:", X.shape)
print("Output shape:", Y.shape)

print("\nInput parameter ranges:")

input_names = ["ux", "uy", "h0", "e", "t"]

for i, name in enumerate(input_names):

    print(
        f"{name}:",
        X[:, i].min(),
        X[:, i].max()
    )

print("\nOutput parameter ranges:")

print("X distance:", Y[:, 0].min(), Y[:, 0].max())
print("Height:", Y[:, 1].min(), Y[:, 1].max())

speed_values = np.sqrt(
    X[:, 0]**2 + X[:, 1]**2
) * 3.6

print("\nSpeed range (km/h):")
print(speed_values.min(), speed_values.max())


# ==========================================
# 5. BIN DISTRIBUTION
# ==========================================

print("\n20-BIN DISTANCE DISTRIBUTION")
print("----------------------------")

for i in range(number_of_bins):

    print(
        f"{bins[i]:.3f} - {bins[i+1]:.3f} m:",
        counts[i]
    )


# ==========================================
# 6. PHASE DISTRIBUTION
# ==========================================

print("\nPHASE DISTRIBUTION")
print("------------------")

print("Pre-impact:", np.sum(phase_array == 0))
print("Post-impact:", np.sum(phase_array == 1))


# ==========================================
# 7. VALIDATION
# ==========================================

print("\nDATASET VALIDATION")
print("------------------")

print("Beyond pitch:",
      np.sum(Y[:, 0] > pitch_length))

print("Negative heights:",
      np.sum(Y[:, 1] < -1e-9))

print("Non-finite inputs:",
      np.sum(~np.isfinite(X)))

print("Non-finite outputs:",
      np.sum(~np.isfinite(Y)))

print("Minimum bin count:", counts.min())
print("Maximum bin count:", counts.max())

print("Total accepted samples:", len(X))
print("Total generated candidates:", total_generated)
print("Total rejected candidates:", total_rejected)

print("Acceptance rate:",
      100 * len(X) / total_generated, "%")


# ==========================================
# 8. SAVE DATASET
# ==========================================

np.savez(
    "project_yorker_dataset_exact50.npz",
    X=X,
    Y=Y,
    phase=phase_array,
    bin_counts=counts,
    bin_boundaries=bins
)

print("\nDataset saved successfully!")
