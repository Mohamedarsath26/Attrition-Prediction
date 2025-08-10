# app.py

import os
import io
import pandas as pd
from flask import Flask, render_template_string, request, jsonify
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from feature import FeatureEngineeringTransformer   



app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

# --- Frontend HTML, CSS, and JavaScript Code (embedded as a multiline string) ---
# This approach keeps the entire application in a single file for simplicity.
# It includes Tailwind CSS via CDN for modern styling.
html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Employee Attrition Predictor</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css" xintegrity="sha512-SnH5WK+bZxgPHs44uWIX+LLJAJ9I4sK/e/d0h3y2sW4FpP0cWvjW5R9aJ2g5g5i0w==" crossorigin="anonymous" referrerpolicy="no-referrer" />
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        body {
            font-family: 'Inter', sans-serif;
            background-color: #f3f4f6;
        }
        .container {
            max-width: 1200px;
        }
    </style>
</head>
<body class="bg-gray-100 flex flex-col min-h-screen">

    <!-- Header -->
    <header class="bg-white shadow-md py-4">
        <div class="container mx-auto px-6 flex justify-between items-center">
            <h1 class="text-2xl font-bold text-gray-800">Attrition Predictor</h1>
            <nav>
                <a href="#" class="text-gray-600 hover:text-blue-600 px-4">Home</a>
                <a href="#" class="text-gray-600 hover:text-blue-600 px-4">About</a>
            </nav>
        </div>
    </header>

    <!-- Main Content -->
    <main class="flex-grow container mx-auto p-8">
        <section class="bg-white rounded-xl shadow-lg p-8 mb-8">
            <h2 class="text-3xl font-bold text-center text-gray-800 mb-4">Upload Employee Data</h2>
            <p class="text-center text-gray-600 mb-6">Upload a CSV file to predict which employees are at risk of attrition.</p>

            <!-- File Upload and Drag & Drop -->
            <div id="drop-area" class="border-2 border-dashed border-gray-300 rounded-xl p-8 text-center text-gray-500 hover:border-blue-500 hover:bg-blue-50 transition-colors duration-200 cursor-pointer">
                <i class="fas fa-cloud-upload-alt text-4xl mb-4 text-blue-500"></i>
                <p class="text-lg font-medium">Drag & drop your CSV file here</p>
                <p class="text-sm">or</p>
                <button onclick="document.getElementById('fileInput').click()" class="mt-4 px-6 py-2 bg-blue-500 text-white rounded-lg shadow-lg hover:bg-blue-600 transition-colors duration-200">
                    Browse Files
                </button>
                <input type="file" id="fileInput" accept=".csv" class="hidden">
            </div>

            <div id="progress" class="hidden mt-4 text-center">
                <div class="w-full bg-gray-200 rounded-full h-2.5">
                    <div id="progressBar" class="bg-blue-600 h-2.5 rounded-full" style="width: 0%"></div>
                </div>
                <p id="progressText" class="mt-2 text-sm text-gray-600">Uploading...</p>
            </div>
            
            <div id="message" class="mt-4 text-center text-red-500"></div>

            <!-- Uploaded File Summary and Row Selector -->
            <div id="fileSummary" class="hidden mt-8 p-6 bg-gray-50 rounded-xl">
                <h3 class="text-xl font-semibold text-gray-800 mb-4">File Preview</h3>
                <p id="fileName" class="text-gray-600 mb-4"></p>
                
                <!-- Row Selector -->
                <div class="flex items-center space-x-2 mb-4">
                    <label for="numRowsInput" class="text-gray-600">Rows to predict:</label>
                    <input type="number" id="numRowsInput" value="10" min="1" class="w-20 rounded-md border-gray-300 shadow-sm focus:border-blue-300 focus:ring focus:ring-blue-200 focus:ring-opacity-50">
                </div>

                <div class="overflow-x-auto mt-4">
                    <table id="csvTable" class="min-w-full divide-y divide-gray-200"></table>
                </div>
            </div>

            <div class="text-center mt-6">
                <button id="predictButton" class="px-8 py-3 bg-green-500 text-white rounded-lg shadow-lg hover:bg-green-600 transition-colors duration-200 font-semibold hidden" disabled>
                    Predict Attrition
                </button>
            </div>
        </section>

        <!-- Prediction Results -->
        <section id="resultsSection" class="hidden bg-white rounded-xl shadow-lg p-8 mb-8">
            <h2 class="text-3xl font-bold text-center text-gray-800 mb-6">Prediction Results</h2>
            <div id="resultCards" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                <!-- Result cards will be injected here -->
            </div>
        </section>

    </main>

    <!-- Footer -->
    <footer class="bg-gray-800 text-white py-6 mt-auto">
        <div class="container mx-auto px-6 text-center text-gray-400">
            <p>&copy; 2024 Attrition Predictor. All rights reserved.</p>
        </div>
    </footer>

    <script>
        document.addEventListener('DOMContentLoaded', () => {
            const dropArea = document.getElementById('drop-area');
            const fileInput = document.getElementById('fileInput');
            const predictButton = document.getElementById('predictButton');
            const messageDiv = document.getElementById('message');
            const fileSummaryDiv = document.getElementById('fileSummary');
            const fileNameElem = document.getElementById('fileName');
            const csvTable = document.getElementById('csvTable');
            const resultsSection = document.getElementById('resultsSection');
            const resultCardsDiv = document.getElementById('resultCards');
            const progressDiv = document.getElementById('progress');
            const progressText = document.getElementById('progressText');
            const numRowsInput = document.getElementById('numRowsInput');
            
            let fileToUpload = null;
            let fullFileContent = null;

            // Prevent default drag behaviors
            ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
                dropArea.addEventListener(eventName, preventDefaults, false);
            });

            function preventDefaults(e) {
                e.preventDefault();
                e.stopPropagation();
            }

            // Highlight drop area when dragging over
            ['dragenter', 'dragover'].forEach(eventName => {
                dropArea.addEventListener(eventName, () => dropArea.classList.add('border-blue-500', 'bg-blue-50'), false);
            });

            ['dragleave', 'drop'].forEach(eventName => {
                dropArea.addEventListener(eventName, () => dropArea.classList.remove('border-blue-500', 'bg-blue-50'), false);
            });

            // Handle dropped files
            dropArea.addEventListener('drop', handleDrop, false);

            function handleDrop(e) {
                const dt = e.dataTransfer;
                const files = dt.files;
                handleFiles(files);
            }

            // Handle files from input
            fileInput.addEventListener('change', (e) => handleFiles(e.target.files));

            function handleFiles(files) {
                if (files.length > 0) {
                    const file = files[0];
                    if (file.type !== 'text/csv' && !file.name.endsWith('.csv')) {
                        showMessage('Invalid file type. Please upload a CSV file.', 'error');
                        return;
                    }
                    if (file.size > 16 * 1024 * 1024) {
                        showMessage('File is too large. Maximum size is 16MB.', 'error');
                        return;
                    }

                    fileToUpload = file;
                    showMessage(`File selected: ${file.name}`, 'success');
                    predictButton.classList.remove('hidden');
                    predictButton.disabled = false;
                    
                    // Display file summary
                    fileNameElem.textContent = file.name;
                    fileSummaryDiv.classList.remove('hidden');
                    
                    // Read full CSV file content for later slicing
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        fullFileContent = e.target.result;
                        displayCsvPreview(fullFileContent, numRowsInput.value);
                    };
                    reader.readAsText(file);
                }
            }

            // Function to display a sliced CSV preview
            function displayCsvPreview(csvText, numRows) {
                const rows = csvText.split('\\n');
                const table = document.createElement('table');
                table.className = 'min-w-full divide-y divide-gray-200';
                csvTable.innerHTML = '';
                
                // Add header row
                const header = table.createTHead();
                const headerRow = header.insertRow();
                rows[0].split(',').forEach(col => {
                    const th = document.createElement('th');
                    th.textContent = col.trim();
                    th.className = 'px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider';
                    headerRow.appendChild(th);
                });
                
                // Add specified number of data rows
                const body = table.createTBody();
                for (let i = 1; i <= Math.min(numRows, rows.length - 1); i++) {
                    const dataRow = body.insertRow();
                    rows[i].split(',').forEach(col => {
                        const td = document.createElement('td');
                        td.textContent = col.trim();
                        td.className = 'px-6 py-4 whitespace-nowrap text-sm text-gray-500';
                        dataRow.appendChild(td);
                    });
                }
                
                csvTable.appendChild(table);
            }

            // Update preview when number of rows changes
            numRowsInput.addEventListener('change', () => {
                if (fullFileContent) {
                    displayCsvPreview(fullFileContent, numRowsInput.value);
                }
            });

            // Prediction button click handler
            predictButton.addEventListener('click', async () => {
                if (!fileToUpload || !fullFileContent) {
                    showMessage('Please upload a file first.', 'error');
                    return;
                }
                
                // Slice the content to get only the specified number of rows
                const numRows = parseInt(numRowsInput.value, 10);
                const rows = fullFileContent.split('\\n');
                const header = rows[0];
                const dataRows = rows.slice(1, numRows + 1);
                const slicedContent = [header, ...dataRows].join('\\n');

                const slicedFileBlob = new Blob([slicedContent], { type: 'text/csv' });

                // Show progress bar
                progressDiv.classList.remove('hidden');
                progressText.textContent = 'Uploading and predicting...';
                
                const formData = new FormData();
                formData.append('file', slicedFileBlob, fileToUpload.name);
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData,
                    });

                    const result = await response.json();

                    if (!response.ok) {
                        const errorMessage = result.error || `Server responded with status: ${response.status}`;
                        throw new Error(errorMessage);
                    }
                    
                    displayResults(result.predictions);
                    showMessage('Predictions complete!', 'success');
                } catch (error) {
                    console.error('Error:', error);
                    showMessage(`An error occurred during prediction: ${error.message}`, 'error');
                } finally {
                    progressDiv.classList.add('hidden');
                }
            });

            function showMessage(msg, type) {
                messageDiv.textContent = msg;
                messageDiv.className = `mt-4 text-center ${type === 'success' ? 'text-green-500' : 'text-red-500'}`;
            }

            function displayResults(predictions) {
                resultsSection.classList.remove('hidden');
                resultCardsDiv.innerHTML = ''; // Clear previous results

                predictions.forEach((p, index) => {
                    const isAttrition = p.prediction === 'Yes';
                    const badgeColor = isAttrition ? 'bg-red-100 text-red-800' : 'bg-green-100 text-green-800';
                    const borderColor = isAttrition ? 'border-red-500' : 'border-green-500';
                    
                    // Use a fallback for ID if the key is missing
                    const employeeId = p.id || `Employee ${index + 1}`;

                    const card = `
                        <div class="bg-gray-50 rounded-xl shadow-md p-6 border-l-4 ${borderColor} transition-transform transform hover:scale-105">
                            <h4 class="text-lg font-bold text-gray-800 mb-2">Employee ID: ${employeeId}</h4>
                            <div class="flex items-center space-x-2">
                                <span class="text-sm font-medium">Attrition Risk:</span>
                                <span class="px-3 py-1 rounded-full text-xs font-semibold ${badgeColor}">
                                    ${p.prediction}
                                </span>
                            </div>
                        </div>
                    `;
                    resultCardsDiv.innerHTML += card;
                });

                // Scroll to results section
                resultsSection.scrollIntoView({ behavior: 'smooth' });
            }
        });
    </script>
</body>
</html>
"""

# --- Flask Backend API Endpoints ---
@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template_string(html_template)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the file upload and runs the prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and file.filename.endswith('.csv'):
        try:
            # Read the file directly into a pandas DataFrame
            stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
            df = pd.read_csv(stream)

            # Load the preprocessor and model pipeline
            preprocessor = joblib.load("preprocessor.pkl")
            pipeline = joblib.load("gradient_boosting_pipeline.pkl")

            # Transform the data using the preprocessor
            data = preprocessor.transform(df)

            # Get predictions
            predictions_raw = pipeline.predict(data)

            results = []
            for index, row in df.iterrows():
                # Map the raw prediction (0 or 1) to 'No' or 'Yes'
                prediction_text = 'Yes' if predictions_raw[index] == 1 else 'No'

                # Check for an 'EmployeeID' column, otherwise use index
                employee_id = row.get('EmployeeID', f'Employee {index + 1}')

                results.append({
                    'id': employee_id,
                    'prediction': prediction_text
                })
            
            return jsonify({'predictions': results})
            
        except FileNotFoundError:
            return jsonify({'error': 'Model or preprocessor file not found. Please ensure "preprocessor.pkl" and "gradient_boosting_pipeline.pkl" are in the same directory.'}), 500
        except KeyError as e:
            return jsonify({'error': f'A required column is missing from your CSV file: {str(e)}. Please check your data format.'}), 400
        except ValueError as e:
            return jsonify({'error': f'Invalid data format. Your CSV file may contain unexpected values or data types: {str(e)}.'}), 400
        except Exception as e:
            return jsonify({'error': f'An unexpected error occurred on the server: {str(e)}'}), 500
    else:
        return jsonify({'error': 'Invalid file type. Please upload a CSV file.'}), 400

# --- Entry Point ---
if __name__ == '__main__':
    # Ensure the uploads directory exists
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)
