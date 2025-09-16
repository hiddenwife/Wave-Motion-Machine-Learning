import numpy as np
import pandas as pd
from scipy.integrate import quad
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


class VibratingString():
  def __init__(self):
    self.length = None
    self.height = None

  def triangle(self, x, pluck_point):
    # use chained comparisons to avoid ambiguity with array booleans
    if 0 <= x <= pluck_point:
      return (2.0 * self.height * x) / self.length
    elif pluck_point < x <= self.length:
      return (2.0 * self.height * (pluck_point - x)) / self.length
    else:
      return 0.0

  def gaussian(self, x):
    sigma = self.length / 8.0
    return self.height * np.exp(-((x - self.length / 2.0) ** 2) / (2.0 * sigma ** 2))
  
  def square(self, x, lift_position):
    a, b = lift_position
    if x < a:
      return (2.0 * self.height * x) / self.length
    elif a <= x <= b:
      return float(self.height)
    else:
      return (2.0 * self.height * (b - x)) / self.length
    

  # Define the integrand for A_n; quad will pass scalar x
  def integrand(self, x, n, point_position, model=None):
    if model == 'triangle':
      return self.triangle(x, point_position) * np.sin(n * np.pi * x / self.length)
    elif model == 'gaussian':
      return self.gaussian(x) * np.sin(n * np.pi * x / self.length)
    elif model == 'square':
      if not (isinstance(point_position, (list, tuple)) and len(point_position) == 2):
        raise ValueError("lift_position must be a tuple or list of two elements (start, end).")
      return self.square(x, point_position) * np.sin(n * np.pi * x / self.length)
    else:
      raise ValueError("Model must be 'triangle', 'gaussian', or 'square'.")

  # Evaluate the integral for A_n using scipy.integrate.quad
  def A_n(self, n, model, point_position):
    integral, error = quad(self.integrand, 0.0, self.length, args=(n, point_position, model))
    return (2.0 / self.length) * integral

  def simulate_data(self, n_points=300):
    self.x_values = np.linspace(0, self.length, n_points)
    self.t_values = np.linspace(0, 20, n_points)
    return self.x_values, self.t_values
  

  def A_n_modeller(self):
    
    self.length = 1.0
    self.simulate_data()

    df = self.get_data()

    X_shapes = np.vstack(df['u'].values)
    y_coeffs = np.vstack(df['A_n'].values)
    y_types = df['type'].values

    # Split once (stratify ensures class balance)
    X_train, X_test, y_coeffs_train, y_coeffs_test, y_types_train, y_types_test = train_test_split(
              X_shapes, y_coeffs, y_types, test_size=0.5, random_state=42, stratify=y_types)

    # Train regressor on training shapes
    print(f"Teaching a machine learning algorithm to learn the Fourier Transform relating initial shape u(x) to its the amplitude of the nth harmonic (A_n)")
    A_n_pred_test, A_n_pred_train = self.learning_1(X_train, X_test, y_coeffs_train, y_coeffs_test)

    print(f"\nUsing the harmonic output to train another algorithm to predict the initial base-shape of the string (square, triangle, gaussian)")
    self.learning_2(y_types_train, y_coeffs_test, y_types_test, A_n_pred_train, A_n_pred_test)



  def get_data(self, n_harmonics=10):
    print(f"Simulating data with {self.n_samples} different 'sqaures', 'triangles', 'gaussians' each.\n")
    data = []

    # multiplied n-samples by 3 as it randomly chooses one shape (out of 3) for each n_sample
    for i in range(self.n_samples * 3):
      x = np.random.choice([1, 2, 3])

      if x == 1:
        #triangle pluck
        self.height = np.random.uniform(0.01, 0.3)
        point_pos_triangle = np.random.uniform(1e-5, self.length - 1e-5)
        u = np.array([self.triangle(x, point_pos_triangle) for x in self.x_values])
        A_n = np.array([self.A_n(n, 'triangle', point_pos_triangle) for n in range(1, n_harmonics + 1)])
        data.append({'u': u, 'A_n': A_n, 'type': 'triangle'})

      elif x == 2:
        #gaussian pluck
        self.height = np.random.uniform(0.01, 0.3)
        u = np.array([self.gaussian(x) for x in self.x_values])
        A_n = np.array([self.A_n(n, 'gaussian', None) for n in range(1, n_harmonics + 1)])
        data.append({'u': u, 'A_n': A_n, 'type': 'gaussian'})

      elif x==3:
        #square pluck
        self.height = np.random.uniform(0.01, 0.3)
        lift_start = np.random.uniform(1e-5, self.length / 2.0)
        lift_end = np.random.uniform(self.length / 2.0, self.length - 1e-5)
        point_pos_square = (lift_start, lift_end)
        u = np.array([self.square(x, point_pos_square) for x in self.x_values])
        A_n = np.array([self.A_n(n, 'square', point_pos_square) for n in range(1, n_harmonics + 1)])
        data.append({'u': u, 'A_n': A_n, 'type': 'square'})

    df = pd.DataFrame(data)
    
    return df


  def learning_1(self, X_train, X_test, y_coeffs_train, y_coeffs_test):

    base_regressor = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    multi_output_model = MultiOutputRegressor(estimator=base_regressor)

    multi_output_model.fit(X_train, y_coeffs_train)

    A_n_pred_test = multi_output_model.predict(X_test)
    A_n_pred_train = multi_output_model.predict(X_train)

    mse = mean_squared_error(y_coeffs_test, A_n_pred_test)
    print(f"\nOverall Mean Squared Error on Test Set: {mse:.6f}")

    print("\nPredictions vs. True Values (first 10 harmonics):")
    for i in range(3):
      print(f"\n--- Sample {i+1} ---")
      print(f"True A_n:      {[f'{val:.4f}' for val in y_coeffs_test[i, :10]]}")
      print(f"Predicted A_n: {[f'{val:.4f}' for val in A_n_pred_test[i, :10]]}")

    return A_n_pred_test, A_n_pred_train


  def learning_2(self, y_types_train, y_coeffs_test, y_types_test, A_n_pred_train, A_n_pred_test):

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    clf.fit(A_n_pred_train, y_types_train)

    type_predictions = clf.predict(A_n_pred_test)

    print("\nExample Predicted Types (first 10 samples):")
    for i in range(min(10, len(type_predictions))):
      correct_str = "✔" if type_predictions[i] == y_types_test[i] else "✘"
      print(f"Sample {i+1}: True type = {y_types_test[i]}, Predicted type = {type_predictions[i]} {correct_str}")

    # final accuracy
    accuracy = np.mean(type_predictions == y_types_test)
    print(f"\nFinal Classification Accuracy on Test Set: {accuracy * 100:.2f}%")

    return


# --- Run the workflow ---
string_model = VibratingString()
string_model.n_samples = 300   # edit here for more data for training - better model
string_model.A_n_modeller()
