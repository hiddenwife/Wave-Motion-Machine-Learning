import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

G = 9.81  # gravitational acceleration in m/s^2
T = 0.074  # surface tension of water in N/m
p = 1000  # density of water in kg/m^3

class Dispersion():
  def __init__(self):
    self.wavenumber = None
    self.angular_frequency = None
    self.phase_velocity = None
    self.group_velocity = None

  def simulate_data(self, n_samples=1000, random_state=None):
    rng = np.random.default_rng(random_state)
    self.wavenumber = rng.uniform(0.1, 10.0, n_samples)
    print("Wavenumber data simulated.")
    return self.wavenumber
  
  def dispersion_relation(self):
    self.angular_frequency = np.sqrt(G * self.wavenumber + (T / p) * self.wavenumber**3)
    self.phase_velocity = self.angular_frequency / self.wavenumber
    self.group_velocity = (G + 3 * (T / p)*self.wavenumber**2) / (2 * self.angular_frequency)

  def plot_data(self, df):
      fig, axes = plt.subplots(4, 1, figsize=(12, 10), constrained_layout=True)

      # 1) Velocity vs Wavenumber
      ax = axes[0]
      ax.scatter(df['Wavenumber'], df['Phase Velocity'], alpha=0.5, label='Phase Velocity')
      ax.scatter(df['Wavenumber'], df['Group Velocity'], alpha=0.5, label='Group Velocity')
      ax.set_xlabel('Wavenumber (1/m)')
      ax.set_ylabel('Velocity (m/s)')
      ax.set_title('Velocity vs Wavenumber')
      ax.legend()

      # 2) Group Velocity vs Wavenumber (with prediction)
      ax = axes[1]
      ax.scatter(df['Wavenumber'], df['Group Velocity'], alpha=0.5, color='orange', label='Group Velocity')
      ax.scatter(df['Wavenumber'], df['Predicted Group Velocity'], alpha=0.7, color='blue', label='Predicted Group Velocity')
      ax.set_xlabel('Wavenumber (1/m)')
      ax.set_ylabel('Group Velocity (m/s)')
      ax.set_title('Group Velocity vs Wavenumber')
      ax.legend()

      # 3) Group Velocity vs Phase Velocity (with prediction)
      ax = axes[2]
      ax.scatter(df['Phase Velocity'], df['Group Velocity'], alpha=0.5, color='green', label='Group Velocity')
      ax.scatter(df['Phase Velocity'], df['Predicted Group Velocity'], alpha=0.7, color='red', linestyle='--', label='Predicted Group Velocity')
      ax.set_xlabel('Phase Velocity (m/s)')
      ax.set_ylabel('Group Velocity (m/s)')
      ax.set_title('Group Velocity vs Phase Velocity')
      ax.legend()

      # 4) Residuals vs Phase Velocity
      ax = axes[3]
      residuals = df['Group Velocity'] - df['Predicted Group Velocity']
      ax.scatter(df['Phase Velocity'], residuals, alpha=0.7, color='green', label='Residuals')
      ax.set_xlabel('Phase Velocity (m/s)')
      ax.set_ylabel('Residual Group Velocity (m/s)')
      ax.set_title('Residuals of Group Velocity vs Phase Velocity')
      ax.legend()

      plt.show()
  
  def main(self):
    self.simulate_data()
    self.dispersion_relation()

    df = pd.DataFrame({
        'Wavenumber': self.wavenumber,
        'Angular Frequency': self.angular_frequency,
        'Phase Velocity': self.phase_velocity,
        'Group Velocity': self.group_velocity
    })

    X = df[['Wavenumber', 'Phase Velocity']].values
    y = df['Group Velocity'].values

    
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=2)),
        ('lin_reg', DecisionTreeRegressor())
    ])
    param_grid = {'lin_reg__max_depth': [None, 2, 4, 5, 6, 7, 8, 10],
                  'lin_reg__min_samples_split': [2, 4, 5, 7, 10],
                  'poly__degree': [1, 2, 3]
                }
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, n_jobs=-1) #, error_score='raise')
    grid_search.fit(X, y)
    print("Best parameters found: ", grid_search.best_params_)
    predictions = grid_search.predict(X)

    print("Best cross-validation score: ", grid_search.best_score_)

    df['Predicted Group Velocity'] = predictions

    self.plot_data(df)

dispersion = Dispersion()
dispersion.main()