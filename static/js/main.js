// Main JavaScript for Assignment 1

document.addEventListener('DOMContentLoaded', function() {
    console.log('Assignment 1 - Logistic Regression loaded');
});

// Utility function to fetch API
async function fetchAPI(url, options = {}) {
    try {
        const response = await fetch(url, {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        });
        
        if (!response.ok) {
            throw new Error(`API error: ${response.status}`);
        }
        
        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        throw error;
    }
}

// Format percentage
function formatPercent(value) {
    return (value * 100).toFixed(2) + '%';
}

// Format number to 4 decimal places
function formatMetric(value) {
    return parseFloat(value).toFixed(4);
}

// Show notification
function showNotification(message, type = 'info') {
    const alert = document.createElement('div');
    alert.className = `alert alert-${type}`;
    alert.textContent = message;
    alert.style.position = 'fixed';
    alert.style.top = '20px';
    alert.style.right = '20px';
    alert.style.zIndex = '1000';
    alert.style.minWidth = '300px';
    
    document.body.appendChild(alert);
    
    setTimeout(() => {
        alert.remove();
    }, 5000);
}

// Predict CSV function
async function predictCSV(data) {
    try {
        const result = await fetchAPI('/predict/csv', {
            method: 'POST',
            body: JSON.stringify(data)
        });
        
        if (result.success) {
            showNotification(`Prediction: ${result.prediction_label}`, 'success');
            return result;
        } else {
            showNotification(`Error: ${result.error}`, 'error');
            return null;
        }
    } catch (error) {
        showNotification('Failed to make prediction', 'error');
        return null;
    }
}

// Predict MNIST function
async function predictMNIST(imageFile) {
    try {
        const formData = new FormData();
        formData.append('image', imageFile);
        
        const response = await fetch('/predict/mnist', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Prediction failed');
        }
        
        const result = await response.json();
        
        if (result.success) {
            showNotification(`Predicted digit: ${result.prediction}`, 'success');
            return result;
        } else {
            showNotification(`Error: ${result.error}`, 'error');
            return null;
        }
    } catch (error) {
        showNotification('Failed to make prediction', 'error');
        return null;
    }
}

// Export data to CSV
function exportToCSV(data, filename) {
    const csv = convertToCSV(data);
    downloadCSV(csv, filename);
}

function convertToCSV(data) {
    const headers = Object.keys(data[0]);
    const csv = [headers.join(',')];
    
    data.forEach(row => {
        const values = headers.map(header => {
            const value = row[header];
            return typeof value === 'string' ? `"${value}"` : value;
        });
        csv.push(values.join(','));
    });
    
    return csv.join('\n');
}

function downloadCSV(csv, filename) {
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    window.URL.revokeObjectURL(url);
}

// Load model info
async function loadModelInfo() {
    try {
        const response = await fetch('/test');
        const data = await response.json();
        console.log('Model Status:', data);
        return data;
    } catch (error) {
        console.error('Error loading model info:', error);
    }
}

// Format confusion matrix for display
function formatConfusionMatrix(cm) {
    return cm.map(row => row.join(', ')).join('\n');
}

function renderInlineResult(elementId, title, lines, tone = 'info') {
    const element = document.getElementById(elementId);
    if (!element) {
        return;
    }

    element.className = `result-box result-${tone}`;
    element.innerHTML = `<strong>${title}</strong><br>${lines.join('<br>')}`;
}

async function parseCsvFile(file) {
    const text = await file.text();
    const rows = text.trim().split(/\r?\n/).filter(Boolean);
    if (rows.length < 2) {
        throw new Error('CSV must contain a header row and at least one data row');
    }

    const headers = rows[0].split(',').map(value => value.trim());
    const values = rows[1].split(',').map(value => value.trim());
    const record = {};

    headers.forEach((header, index) => {
        record[header] = values[index];
    });

    return record;
}

async function handleCsvFilePrediction() {
    const fileInput = document.getElementById('csv-file-input');
    const file = fileInput?.files?.[0];

    if (!file) {
        showNotification('Choose a CSV file first', 'error');
        return;
    }

    try {
        const record = await parseCsvFile(file);
        const payload = {
            Pclass: Number(record.Pclass),
            Age: Number(record.Age),
            SibSp: Number(record.SibSp),
            Parch: Number(record.Parch),
            Fare: Number(record.Fare)
        };

        const result = await fetchAPI('/predict/csv', {
            method: 'POST',
            body: JSON.stringify(payload)
        });

        if (result.success) {
            renderInlineResult('csv-file-result', 'Prediction Ready', [
                `Prediction: ${result.prediction_label}`,
                `Confidence: ${(result.confidence * 100).toFixed(2)}%`
            ], 'success');
        } else {
            renderInlineResult('csv-file-result', 'Prediction Failed', [result.error], 'danger');
        }
    } catch (error) {
        renderInlineResult('csv-file-result', 'Upload Error', [error.message], 'danger');
    }
}

async function handleMnistFilePrediction() {
    const fileInput = document.getElementById('mnist-file-input');
    const file = fileInput?.files?.[0];

    if (!file) {
        showNotification('Choose an image first', 'error');
        return;
    }

    try {
        const result = await predictMNIST(file);
        if (result) {
            renderInlineResult('mnist-file-result', 'Prediction Ready', [
                `Predicted Digit: ${result.prediction}`,
                `Confidence: ${(result.confidence * 100).toFixed(2)}%`
            ], 'success');
        }
    } catch (error) {
        renderInlineResult('mnist-file-result', 'Prediction Failed', [error.message], 'danger');
    }
}

document.addEventListener('DOMContentLoaded', function () {
    const csvButton = document.getElementById('csv-file-btn');
    const mnistButton = document.getElementById('mnist-file-btn');

    if (csvButton) {
        csvButton.addEventListener('click', handleCsvFilePrediction);
    }

    if (mnistButton) {
        mnistButton.addEventListener('click', handleMnistFilePrediction);
    }
});
