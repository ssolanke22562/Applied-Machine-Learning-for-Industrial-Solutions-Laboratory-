document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('health-form');
    const submitBtn = document.getElementById('submit-btn');
    const errorBox = document.getElementById('error-message');
    const resultsSection = document.getElementById('results-section');

    const resChance = document.getElementById('res-chance');
    const resRisk = document.getElementById('res-risk');
    const resType = document.getElementById('res-type');
    const resAccuracy = document.getElementById('res-accuracy');
    const cmImg = document.getElementById('cm-img');
    const heatmapImg = document.getElementById('heatmap-img');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // Reset error and hide results initially
        errorBox.classList.add('hidden');
        errorBox.textContent = '';
        resultsSection.classList.add('hidden');

        // Extract payload
        const payload = {
            age: parseFloat(document.getElementById('age').value),
            bmi: parseFloat(document.getElementById('bmi').value),
            blood_pressure: parseFloat(document.getElementById('blood_pressure').value),
            cholesterol: parseFloat(document.getElementById('cholesterol').value),
            glucose: parseFloat(document.getElementById('glucose').value),
            model: document.getElementById('model').value
        };

        // UI loading state
        submitBtn.disabled = true;
        submitBtn.textContent = 'Calculating...';

        try {
            // Support both local development and relative Vercel deployment paths
            const apiUrl = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1' 
                ? 'http://127.0.0.1:5000/api/predict'
                : '/api/predict';

            const response = await fetch(apiUrl, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Prediction server returned an error');
            }

            // Populate UI with simple plain numbers
            resChance.textContent = `${data.disease_chance}%`;
            resRisk.textContent = data.risk_level;
            
            // Visual risk coloring
            if (data.risk_level === 'High Risk') {
                resRisk.style.color = 'var(--danger)';
            } else {
                resRisk.style.color = 'var(--success)';
            }

            resType.textContent = data.disease_type;
            resAccuracy.textContent = `${data.accuracy}%`;

            cmImg.src = data.confusion_matrix_img;
            heatmapImg.src = data.heatmap_img;

            // Unhide results panel
            resultsSection.classList.remove('hidden');
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        } catch (err) {
            errorBox.textContent = err.message;
            errorBox.classList.remove('hidden');
        } finally {
            submitBtn.disabled = false;
            submitBtn.textContent = 'Calculate Risk';
        }
    });
});
