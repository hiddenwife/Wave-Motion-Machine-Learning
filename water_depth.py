import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from collections import Counter
from matplotlib.patches import Patch


class WaterDepth():
  def __init__(self, model, param_grid, cv=5):
    self.model = model
    self.param_grid = param_grid
    self.cv = cv
    self.grid_search = None
    self.wavelength = None
    self.depth = None
    self.labels = None
    self.best = None
    self.predictions = None

  def simulate_data(self, n_samples=1000, random_state=None):
    rng = np.random.default_rng(random_state)
    self.wavelength = rng.uniform(0.1, 5000.0, n_samples)
    self.depth = rng.uniform(0.1, 1000.0, n_samples)
    print("Wavelength and depth data simulated.")
    return self.wavelength, self.depth

  def classification(self):
    # Simple classification based on wavelength and depth

    self.labels = np.empty(self.wavelength.shape, dtype=object)
    self.labels[self.wavelength / self.depth < 0.5] = 'deep'
    self.labels[self.wavelength / self.depth > 20] = 'shallow'
    # intermediate includes everything else (0.5 <= ratio <= 20)
    mask_inter = (self.wavelength / self.depth >= 0.5) & (self.wavelength / self.depth <= 20)
    self.labels[mask_inter] = 'intermediate'
    print(f"Classification done. Class distribution: {Counter(self.labels)}")

  def classification_2(self):
    ratio = self.wavelength / self.depth
    self.labels = np.empty_like(ratio, dtype=object)

    self.labels[ratio < 0.3] = 'deep'
    self.labels[ratio > 20]  = 'shallow'

    # Always intermediate between 3 and 10
    self.labels[(ratio >= 3) & (ratio <= 10)] = 'intermediate'

    # Ambiguous bands: between 0.3 and 3, and between 10 and 20
    rng = np.random.default_rng(None)

    # probability ramps (example: linear in log-space)
    def ramp_prob(x, a, b):
        return (np.log10(x) - np.log10(a)) / (np.log10(b) - np.log10(a))

    mask_low = (ratio >= 0.3) & (ratio < 3)
    p_low = ramp_prob(ratio[mask_low], 0.3, 3)
    u = rng.random(p_low.shape)
    self.labels[mask_low] = np.where(u < p_low, 'intermediate', 'deep')

    mask_high = (ratio > 10) & (ratio <= 20)
    p_high = 1 - ramp_prob(ratio[mask_high], 10, 20)  # ramps down from 1->0
    u = rng.random(p_high.shape)
    self.labels[mask_high] = np.where(u < p_high, 'intermediate', 'shallow')
    print(f"Classification 2 done. Class distribution: {Counter(self.labels)}")

  def plot_data(self, df, df_predictions):
      if self.wavelength is None or self.depth is None or self.labels is None:
          raise ValueError("Data not simulated or classified yet.")

      categories = ['deep', 'intermediate', 'shallow']
      cmap = plt.get_cmap('viridis')
      colors = cmap(np.linspace(0, 1, len(categories)))

      fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6))

      # left plot
      cat = pd.Categorical(df['labels'], categories=categories)
      codes = cat.codes
      sc1 = ax1.scatter(df['wavelength'], df['depth'], c=codes, cmap=cmap, alpha=0.6)
      ax1.set_xlabel('Wavelength')
      ax1.set_ylabel('Depth')
      ax1.set_title('Wavelength vs Depth Classification')
      ax1.grid(True)

      # right plot
      catp = pd.Categorical(df_predictions['Predicted Label'], categories=categories)
      codesp = catp.codes
      sc2 = ax2.scatter(df_predictions['Wavelength'], df_predictions['Depth'], c=codesp, cmap=cmap, alpha=0.6)
      ax2.set_xlabel('Wavelength')
      ax2.set_ylabel('Depth')
      ax2.set_title('Wavelength vs Depth Predictions')
      ax2.grid(True)

      handles = [Patch(color=colors[i], label=categories[i]) for i in range(len(categories))]
 
      fig.legend(handles=handles, title='Class', loc='lower center', ncol=len(categories),
                bbox_to_anchor=(0.5, -0.02), frameon=False)

      plt.tight_layout(rect=[0, 0.03, 1, 1]) 
      plt.show()


  def main(self):

    self.simulate_data(n_samples=1000, random_state=None)
    self.classification_2()

    df = pd.DataFrame({
        'wavelength': self.wavelength,
        'depth': self.depth,
        'labels': self.labels
    })

    X = df[['wavelength', 'depth']].values
    y = df['labels'].values

    self.model = Pipeline([
    ('poly', PolynomialFeatures()),
    ('knn', KNeighborsClassifier())
    ])

    self.param_grid = {
        'poly__degree': [1, 2, 3],
        'knn__n_neighbors': [1, 2, 3, 4, 5, 6, 7, 8, 9]
    }

    self.grid_search = GridSearchCV(estimator=self.model,
                                    param_grid=self.param_grid, 
                                    cv=self.cv,
                                    n_jobs=-1)
    self.grid_search.fit(X, y)
    
    self.best = self.grid_search.best_estimator_
    self.predictions = self.best.predict(X)

    print(f"Class distribution from algorithm: {Counter(self.predictions)}")

    print("Best parameters found: ", self.grid_search.best_params_)
    print("Best cross-validation score: ", self.grid_search.best_score_)

    df_predictions = pd.DataFrame({
        'Wavelength': self.wavelength,
        'Depth': self.depth,
        'True Label': self.labels,
        'Predicted Label': self.predictions
    })

    self.plot_data(df, df_predictions)
    return

water_depth = WaterDepth(model=None, param_grid=None)
water_depth.main()