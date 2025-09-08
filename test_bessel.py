from scipy import special
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt


xs = np.logspace(0.5, 7, 1000)
ys = np.log(special.ive(1, xs))

log_xs = np.log(xs)


slope, intercept, r_value, p_value, std_err = stats.linregress(log_xs, ys)

# 4. Print the results of the fit
print("Linear Fit Results:")
print(f"  Slope (m)      : {slope:.6f}")
print(f"  Intercept (c)  : {intercept:.6f}")
print(f"  R-squared value: {r_value**2:.6f}") # R-squared is a measure of how well the line fits the data

# 5. Compare with the theoretical asymptotic formula
# Theory says: y ≈ -0.5 * log(2πx) = -0.5 * log(x) - 0.5 * log(2π)
theoretical_slope = -0.5
theoretical_intercept = -0.5 * np.log(2 * np.pi)
print("\nTheoretical Asymptotic Values:")
print(f"  Theoretical Slope    : {theoretical_slope}")
print(f"  Theoretical Intercept: {theoretical_intercept:.6f}")


# 6. Visualize the fit
# Create the fitted line using the calculated slope and intercept
y_fit = slope * log_xs + intercept

plt.figure(figsize=(10, 6))
# Plot the original data points
plt.plot(xs, ys, 'o', markersize=2, label='Original Data (log(I₁ₑ(x)))')
# Plot the linear fit line
plt.plot(xs, y_fit, 'r-', linewidth=2, label=f'Linear Fit (y = {slope:.3f}*log(x) + {intercept:.3f})')

plt.xscale('log') # Use a log scale on the x-axis to make the linear relationship visible
plt.xlabel("x (log scale)")
plt.ylabel("log(I₁ₑ(x))")
plt.title("Linear Fit of the Asymptotic Behavior of log(I₁ₑ(x))")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()
