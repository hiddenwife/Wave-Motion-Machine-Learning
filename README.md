# Wave Motion Machine Learning 

This repository contains Python scripts that apply machine learning with scikit-learn to model various wave-motion phenomena.

**dispersion.py**
- This script simulates water wave data and uses a Decision Tree Regressor within a Pipeline to predict wave group velocity.

**vibrating_string.py**
- This script uses a Random Forest Regressor to predict harmonic coefficients of a vibrating string and a Random Forest Classifier to identify the string's initial shape.
- The output of the first machine learning algorithm is used to train the second machine learning algorithm, which is then compared against the real simulated data.

**water_depth.py**
- This script simulates and classifies water waves into categories 'deep' or 'shallow' or 'intermediate' using a K-Nearest Neighbors Classifier within a Pipeline.

