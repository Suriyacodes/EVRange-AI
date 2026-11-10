const form = document.getElementById("predictionForm");
const button = document.getElementById("predictBtn");
const result = document.getElementById("resultContent");

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const formData = new FormData(form);
    const payload = {};

    for (const [key, value] of formData.entries()) {
        payload[key] = value.trim() === "" ? "" : Number.isNaN(Number(value))
            ? value
            : Number(value);
    }

    button.disabled = true;
    button.textContent = "ANALYSING...";
    result.innerHTML = `
        <div class="range-symbol">↗</div>
        <div class="placeholder-title">Calculating range...</div>
        <p>Processing vehicle specifications and driving conditions.</p>
    `;

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        result.innerHTML = `
            <div class="range-symbol">↗</div>
            <div class="range-number">${data.predicted_range_km.toFixed(2)}</div>
            <div class="range-unit">KILOMETRES</div>
            <p class="result-caption">Estimated real-world driving range</p>
        `;
    } catch (error) {
        result.innerHTML = `
            <div class="range-symbol">!</div>
            <div class="placeholder-title">Prediction unavailable</div>
            <p>${error.message.replace(/[&<>"']/g, char => ({
                "&": "&amp;", "<": "&lt;", ">": "&gt;",
                '"': "&quot;", "'": "&#39;"
            }[char]))}</p>
        `;
    } finally {
        button.disabled = false;
        button.innerHTML = 'PREDICT RANGE <span>↗</span>';
    }
});
