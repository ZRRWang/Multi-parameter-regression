import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import io

data_text = """0.138894866	1.131601859	0.843255606
0.428639497	0.733389632	0.744420421
0.938290541	0.691613947	0.731286745
1.671922482	0.701305319	0.747451177
2.634953129	0.733144915	0.779632615
3.83365929	0.781859634	0.827782107
5.274467996	0.8474538	0.88700761
6.962979677	0.932043695	0.944776661
8.902699691	1.039212775	0.992043179
11.09350301	1.174033503	1
0.200089437	1.62850812	0.938425938
0.511977979	1.08882487	0.909210203
1.02984138	1.001897953	0.908445644
1.757513811	0.991216383	0.924041438
2.699965837	1.009134198	0.957655549
3.862881086	1.044346764	1
5.252047166	1.093675176	1
6.872526721	1.15661601	1
8.727590286	1.233880255	1
10.81742952	1.326942884	1
"""

data = np.loadtxt(io.StringIO(data_text))
delta_f = data[:, 0]
r = data[:, 1]
beta_obs = data[:, 2]

def piecewise(df, m, c, x):
    const_val = m * x + c
    return np.where(df <= x, m * df + c, const_val)

def beta_pred_from_params(params, df_vals, r_vals):
    m_a, c_a, x_a, m_b, c_b, x_b = params
    a_vals = piecewise(df_vals, m_a, c_a, x_a)
    b_vals = piecewise(df_vals, m_b, c_b, x_b)
    if np.any(a_vals <= 0) or np.any(b_vals > 0.25):
        return None
    thresh = (0.5 + np.sqrt(0.25 - b_vals)) ** (1.0 / (2.0 * a_vals))
    beta_pred = np.ones_like(r_vals)
    eta = (1.0 / r_vals) ** 0.5
    mask = eta > thresh
    if np.any(mask):
        rr = r_vals[mask]
        aa = a_vals[mask]
        bb = b_vals[mask]
        inside = (1.0 - bb * (rr ** aa)) * (rr ** aa)
        if np.any(inside <= 0) or np.any(~np.isfinite(inside)):
            return None
        beta_pred[mask] = inside
    if np.any(~np.isfinite(beta_pred)):
        return None
    return beta_pred

def mse_objective(params, df_vals, r_vals, beta_obs_vals):
    beta_p = beta_pred_from_params(params, df_vals, r_vals)
    if beta_p is None:
        return 1e6 
    return float(np.mean((beta_p - beta_obs_vals) ** 2))

np.random.seed(42)
best_x = None
best_mse = np.inf
num_trials = 100
for trial in range(num_trials):
    x0 = np.array([
        np.random.uniform(0.00, 0.50),  # m_a
        np.random.uniform(0.00, 4.00),  # c_a
        np.random.uniform(0.10, 15.0),  # x_a
        np.random.uniform(0.00, 0.05),  # m_b
        np.random.uniform(0.00, 0.25),  # c_b
        np.random.uniform(0.10, 15.0),  # x_b
    ])

    res = minimize(
        mse_objective,
        x0,
        args=(delta_f, r, beta_obs),
        method="Nelder-Mead",         
        options={"maxiter": 50000, "xatol": 1e-12, "fatol": 1e-12}
    )

    if res.fun < best_mse:
        best_mse = res.fun
        best_x = res.x
    print(f"Trial {trial+1:02d}: MSE={res.fun:.3e}  x={res.x}")
opt_params = best_x
opt_mse = best_mse


param_names = ['m_a','c_a','x_a','m_b','c_b','x_b']
print("\nBest optimized params (no constraints):")
for n, v in zip(param_names, opt_params):
    print(f"  {n} = {v:.6g}")
print(f"Optimized MSE = {opt_mse:.6e}")

beta_opt_pred = beta_pred_from_params(opt_params, delta_f, r)
plt.figure(figsize=(7,5))
plt.scatter(delta_f, beta_obs, label='Observed β', marker='o')
plt.scatter(delta_f, beta_opt_pred, label='Optimized β', marker='x')
plt.xlabel('Δf')
plt.ylabel('β')
plt.title('Optimized fit (no constraints; MSE only)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()