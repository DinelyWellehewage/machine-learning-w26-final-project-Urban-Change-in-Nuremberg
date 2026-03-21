## 🔄 Recent Model Improvements (No Data Leakage Version)

This update focuses on improving model validity, stability, and real-world performance.

---

# Removed Data Leakage (Critical Fix)

Previous versions mistakenly included label-derived features such as:

* `built_up_prop_diff`
* `veg_prop_diff`

These directly encode the target values and led to unrealistically high performance (R² ≈ 0.95).

✔ These features were **removed**
✔ Model now uses only **Sentinel-2 derived inputs**

👉 Result: Performance is now **realistic and trustworthy**

---

# Improved Feature Engineering

#### ✅ Sentinel Change Features

* Added spectral difference features:

  * `Bxx_diff`
  * `NDVI_diff`, `NDBI_diff`, `NDWI_diff`

These capture real temporal change signals.

---

#### ✅ Spatial Feature

* Added:

  * `dist_center` (distance from city center)

Helps model urban growth patterns.

---

#### ✅ Interaction Feature

* Added:

  * `NDVI / NDBI ratio`

Captures competition between vegetation and built-up areas.

---

# Feature Selection Optimization

Reduced noisy inputs by keeping only:

* Spectral indices (NDVI, NDBI, NDWI)
* Change features (`_diff`)
* Key spatial feature (`dist_center`)

👉 Result: Less noise, better generalization

---

### 🌲 4. Random Forest Improvements

Model simplified to reduce overfitting:

* `n_estimators = 400`
* `max_depth = 12`
* `min_samples_leaf = 5`
* `max_features = "sqrt"`

👉 Result: Better train–test balance

---

# Training Strategy Improvements

#Sample Weighting

* Increased focus on meaningful changes:

```python
weights = 1 + 5 * abs(y)
```

# Vegetation Noise Filtering

* Removed near-zero changes for vegetation:

```python
abs(d_veg) > threshold
```

👉 Result: Improved learning signal

---

# Improved Model Stability

* Reduced prediction variance (bootstrap uncertainty ↓)
* More consistent outputs across runs

---

# Realistic Final Performance

| Target  | R²    | MAE     | Notes              |
| ------- | ----- | ------- | ------------------ |
| d_built | ~0.36 | ~0.0127 | Strong performance |
| d_veg   | ~0.17 | ~0.017  | Harder task        |

---

# Improved Interpretability

Feature importance now reflects real signals:

* Spectral band changes (`B04_diff`, `B03_diff`)
* Vegetation indices (`NDVI_diff`)
* Water/moisture (`NDWI_diff`)

✔ No reliance on label-derived features

---

# Summary

This update transforms the model from:

* ❌ Overfitted and invalid
  to
* ✅ Valid, stable, and physically meaningful

The pipeline now reflects **real-world machine learning practice** for geospatial change detection.
