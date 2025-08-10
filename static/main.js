// static/main.js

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
    const progressBar = document.getElementById('progressBar');
    const progressText = document.getElementById('progressText');

    let fileToUpload = null;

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
            
            // Read and display CSV preview
            const reader = new FileReader();
            reader.onload = function(e) {
                const text = e.target.result;
                const rows = text.split('\\n');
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
                
                // Add first 5 data rows
                const body = table.createTBody();
                for (let i = 1; i <= Math.min(5, rows.length - 1); i++) {
                    const dataRow = body.insertRow();
                    rows[i].split(',').forEach(col => {
                        const td = document.createElement('td');
                        td.textContent = col.trim();
                        td.className = 'px-6 py-4 whitespace-nowrap text-sm text-gray-500';
                        dataRow.appendChild(td);
                    });
                }
                
                csvTable.appendChild(table);
            };
            reader.readAsText(file);
        }
    }

    // Prediction button click handler
    predictButton.addEventListener('click', async () => {
        if (!fileToUpload) {
            showMessage('Please upload a file first.', 'error');
            return;
        }
        
        // Show progress bar
        progressDiv.classList.remove('hidden');
        progressBar.style.width = '0%';
        progressText.textContent = 'Uploading and predicting...';
        
        const formData = new FormData();
        formData.append('file', fileToUpload);
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error(`Server responded with status: ${response.status}`);
            }

            const result = await response.json();
            displayResults(result.predictions);
            showMessage('Predictions complete!', 'success');
        } catch (error) {
            console.error('Error:', error);
            showMessage('An error occurred during prediction. Please try again.', 'error');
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

        predictions.forEach(p => {
            const isAttrition = p.prediction === 'Yes';
            const badgeColor = isAttrition ? 'bg-red-100 text-red-800' : 'bg-green-100 text-green-800';
            const borderColor = isAttrition ? 'border-red-500' : 'border-green-500';

            const card = `
                <div class="bg-gray-50 rounded-xl shadow-md p-6 border-l-4 ${borderColor} transition-transform transform hover:scale-105">
                    <h4 class="text-lg font-bold text-gray-800 mb-2">Employee ID: ${p.id}</h4>
                    <div class="flex items-center space-x-2">
                        <span class="text-sm font-medium">Attrition Risk:</span>
                        <span class="px-3 py-1 rounded-full text-xs font-semibold ${badgeColor}">
                            ${p.prediction}
                        </span>
                    </div>
                    <p class="text-sm text-gray-600 mt-2">Confidence Score: ${p.confidence.toFixed(2)}</p>
                </div>
            `;
            resultCardsDiv.innerHTML += card;
        });

        // Scroll to results section
        resultsSection.scrollIntoView({ behavior: 'smooth' });
    }
});
