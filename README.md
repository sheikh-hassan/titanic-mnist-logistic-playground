# Assignment 1: Logistic Regression

## Overview
This assignment implements **Logistic Regression** on both tabular and image data, fulfilling the requirement to:
- Train Logistic Regression on CSV dataset (Titanic Survival Prediction)
- Train Logistic Regression on Image dataset (MNIST Handwritten Digits)
- Evaluate models with comprehensive metrics
- Deploy using Flask web application

## Project Structure
```
assignment_1_logistic_regression/
├── train_model.py              # Training script
├── app.py                       # Flask application
├── requirements.txt             # Dependencies
├── models/                      # Saved models directory
│   ├── logistic_regression_csv.pkl
│   ├── logistic_regression_mnist.pkl
│   ├── csv_scaler.pkl
│   ├── mnist_scaler.pkl
│   └── model_stats.pkl
├── static/
│   ├── css/style.css
│   └── js/main.js
└── templates/
    ├── index.html
    └── dashboard.html
```

## Datasets

### 1. CSV Dataset (Titanic)
- **Source**: Kaggle (yasserh/titanic-dataset)
- **Task**: Binary Classification (Survived/Not Survived)
- **Features**: 5 numerical features (Pclass, Age, SibSp, Parch, Fare)
- **Samples**: ~891 records
- **Train/Test Split**: 80/20

### 2. Image Dataset (MNIST)
- **Source**: Kaggle (gobrando/mnist-dataset)
- **Task**: Multi-class Classification (10 digit classes: 0-9)
- **Images**: 28×28 pixel grayscale images (784 features)
- **Classes**: 10 (digits 0-9)
- **Train/Test Split**: 80/20

## Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Datasets
The datasets are automatically downloaded from Kaggle using `kagglehub` when you run the training script. Make sure you have:
- Kaggle account (free)
- Kaggle API credentials configured (optional, but recommended for faster downloads)

### 3. Train Models
```bash
python train_model.py
```

This will:
1. Download datasets from Kaggle
2. Preprocess and prepare data
3. Train Logistic Regression on CSV data
4. Train Logistic Regression on MNIST data
5. Evaluate models with metrics
6. Save models and statistics

**Expected Output:**
```
[PHASE 1] Downloading datasets from Kaggle...
[PHASE 2] Preparing CSV Data (Titanic)...
[PHASE 3] Training Logistic Regression on CSV Data...
[PHASE 4] Preparing MNIST Image Data...
[PHASE 5] Training Logistic Regression on MNIST Image Data...
[PHASE 6] Saving Comparison Statistics...
```

## Running the Application

### Start Flask Server
```bash
python app.py
```

### Access the Application
- **Home Page**: http://localhost:5001
- **Dashboard**: http://localhost:5001/dashboard
- **API Test**: http://localhost:5001/test

## Model Metrics

### Evaluation Metrics
Both models are evaluated on:
- **Accuracy**: Percentage of correct predictions
- **Precision**: TP / (TP + FP) - How many predicted positives were correct
- **Recall**: TP / (TP + FN) - How many actual positives were found
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve
- **Confusion Matrix**: True Positives, True Negatives, False Positives, False Negatives

### Expected Performance
- **CSV Model (Titanic)**: 
  - Accuracy: ~80-85%
  - ROC-AUC: ~0.85-0.88

- **MNIST Model (Digits)**:
  - Accuracy: ~90-95%
  - ROC-AUC: ~0.98+

## API Endpoints

### 1. Home Page
```
GET /
```
Returns the home page with project information.

### 2. Dashboard
```
GET /dashboard
```
Returns the dashboard with all metrics and visualizations.

### 3. Get Statistics
```
GET /api/stats
```
Returns JSON with all model statistics.
```json
{
    "csv": {
        "accuracy": 0.8234,
        "precision": 0.8156,
        "recall": 0.8145,
        "f1_score": 0.8150,
        "roc_auc": 0.8765,
        "confusion_matrix": [[..], [..]],
        "test_samples": 179,
        "dataset": "Titanic",
        "task": "Binary Classification"
    },
    "mnist": {
        "accuracy": 0.9234,
        ...
    }
}
```

### 4. Predict on CSV Data
```
POST /predict/csv
Content-Type: application/json

{
    "Pclass": 1,
    "Age": 25,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 100
}
```
Returns:
```json
{
    "success": true,
    "prediction": 1,
    "prediction_label": "Survived",
    "probability": {
        "not_survived": 0.3456,
        "survived": 0.6544
    },
    "confidence": 0.6544
}
```

### 5. Predict on MNIST Image
```
POST /predict/mnist
Form Data:
- image: <image_file> (28x28 PNG)
```
Returns:
```json
{
    "success": true,
    "prediction": 5,
    "probabilities": {
        "0": 0.0123,
        "1": 0.0245,
        "2": 0.0156,
        "3": 0.0234,
        "4": 0.0345,
        "5": 0.8234,
        ...
    },
    "confidence": 0.8234
}
```

### 6. Predict on MNIST Raw Pixel Array
```
POST /predict/mnist/raw
Content-Type: application/json

{
    "pixels": [0, 1, 2, ..., 255]  // 784 values (28x28)
}
```

### 7. Test Connection
```
GET /test
```
Returns model status and connectivity check.

## Key Features

✅ **Two Model Types**: Binary classification (CSV) and Multi-class (MNIST)  
✅ **Comprehensive Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC  
✅ **Data Preprocessing**: Scaling, encoding, train/test split  
✅ **Web Dashboard**: Real-time metrics visualization  
✅ **REST API**: Full API for programmatic predictions  
✅ **Confusion Matrices**: Heatmap visualization  
✅ **Model Comparison**: Side-by-side metrics comparison  
✅ **Model Persistence**: Save/load trained models  

## Assignment Requirements Checklist

- [x] Logistic Regression on tabular dataset (CSV)
- [x] Logistic Regression on image data (MNIST)
- [x] Model training and evaluation
- [x] Flask application interface
- [x] Dashboard with metrics
- [x] Comparison between models
- [x] REST API endpoints
- [x] HTML templates with styling
- [x] Confusion matrices visualization
- [x] ROC-AUC metrics

## Technologies Used

- **Python 3.8+**
- **scikit-learn**: Machine learning library
- **Flask**: Web framework
- **NumPy & Pandas**: Data manipulation
- **PIL**: Image processing
- **Plotly**: Interactive visualizations
- **kagglehub**: Dataset download

## Troubleshooting

### Models not found
```
Error: FileNotFoundError - models/logistic_regression_csv.pkl not found
Solution: Run python train_model.py first
```

### Kaggle API error
```
Error: kagglehub.KaggleApiError
Solution: Ensure kagglehub is installed (pip install kagglehub)
```

### Port already in use
```
Error: Address already in use
Solution: Change port in app.py or kill existing process
```

## Performance Optimization

- Model preprocessing is cached
- Feature scaling improves convergence
- Train/test split prevents overfitting
- Limited MNIST classes for faster training
- Database caching for statistics

## Future Enhancements

- [ ] Add batch prediction API
- [ ] Implement model retraining UI
- [ ] Add more evaluation metrics
- [ ] Support for custom datasets
- [ ] Model comparison with other algorithms
- [ ] Interactive feature importance visualization
- [ ] Export prediction results to CSV
- [ ] Add cross-validation metrics

## References

- Scikit-learn Logistic Regression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- MNIST Dataset: https://www.kaggle.com/datasets/gobrando/mnist-dataset
- Titanic Dataset: https://www.kaggle.com/datasets/yasserh/titanic-dataset

## License
Academic Assignment - ML Course

## Contact
For issues or questions, please contact the course instructor.
# titanic-mnist-logistic-playground
