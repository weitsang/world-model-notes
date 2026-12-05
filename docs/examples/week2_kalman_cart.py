"""Kalman filtering of a cart whose position is measured with noise and whose velocity is not.

Runnable: python week2_kalman_cart.py   (needs only NumPy)
State z = (position, velocity); observation o = position + noise. The filter infers velocity
from successive positions, then the predict step alone is run open-loop to show how the
uncertainty grows when no observations arrive.
"""
import numpy as np

dt = 0.1
A = np.array([[1.0, dt], [0.0, 1.0]])          # position += velocity * dt
B = np.array([[0.0], [dt]])                     # the action is a force that changes velocity
C = np.array([[1.0, 0.0]])                      # the sensor measures position only
Sigma_w = np.diag([1e-4, 1e-3])                 # process noise covariance
Sigma_v = np.array([[0.05]])                    # sensor noise covariance (std about 0.22 m)


def predict(mu, Sigma, a):
    return A @ mu + B @ a, A @ Sigma @ A.T + Sigma_w


def correct(mu, Sigma, o):
    S = C @ Sigma @ C.T + Sigma_v               # predicted observation covariance
    K = Sigma @ C.T @ np.linalg.inv(S)          # Kalman gain
    return mu + K @ (o - C @ mu), (np.eye(2) - K @ C) @ Sigma, K


rng = np.random.default_rng(0)
z = np.array([0.0, 1.0])                        # true start: at 0 m, moving at 1 m/s
mu, Sigma = np.zeros(2), np.diag([1.0, 1.0])    # belief: position and velocity unknown
a = np.array([0.0])
print(" step | true vel | est. vel | std of vel | gain on pos | gain on vel")
for t in range(1, 31):
    z = A @ z + B @ a + rng.multivariate_normal(np.zeros(2), Sigma_w)
    o = C @ z + rng.normal(0.0, np.sqrt(Sigma_v[0, 0]), size=1)
    mu, Sigma = predict(mu, Sigma, a)
    mu, Sigma, K = correct(mu, Sigma, o)
    if t in (1, 2, 5, 10, 30):
        print(f"{t:5d} | {z[1]:8.2f} | {mu[1]:8.2f} | {np.sqrt(Sigma[1, 1]):10.3f} |"
              f" {K[0, 0]:11.3f} | {K[1, 0]:11.3f}")

print("\nopen-loop prediction (no observations): standard deviation of position")
for k in range(1, 21):
    mu, Sigma = predict(mu, Sigma, a)
    if k in (1, 5, 10, 20):
        print(f"  {k:2d} steps ahead: {np.sqrt(Sigma[0, 0]):.3f} m")
