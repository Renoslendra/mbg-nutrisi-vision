// charts.js — Nutrition chart visualizations using Chart.js

const CLASS_COLORS = {
    buah: '#ff7f0e',
    lauk: '#d62728',
    makanan_pokok: '#1f77b4',
    sayur: '#2ca02c',
    susu: '#9467bd',
};

const CLASS_LABELS = {
    buah: 'Buah',
    lauk: 'Lauk',
    makanan_pokok: 'M. Pokok',
    sayur: 'Sayur',
    susu: 'Susu',
};

let macroChartInstance = null;
let componentChartInstance = null;

function renderMacroChart(totals) {
    const ctx = document.getElementById('macroChart');
    if (!ctx) return;

    if (macroChartInstance) macroChartInstance.destroy();

    const data = [totals.karbohidrat_g, totals.protein_g, totals.lemak_g];
    const labels = ['Karbohidrat', 'Protein', 'Lemak'];
    const colors = ['#3b82f6', '#22c55e', '#f59e0b'];

    macroChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors,
                borderColor: '#0f172a',
                borderWidth: 3,
                hoverOffset: 8,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#94a3b8', font: { family: 'Inter', size: 11 }, padding: 12 },
                },
                title: {
                    display: true,
                    text: 'Komposisi Makro',
                    color: '#f1f5f9',
                    font: { family: 'Inter', size: 13, weight: '600' },
                    padding: { bottom: 8 },
                },
            },
        },
    });
}

function renderComponentChart(foods) {
    const ctx = document.getElementById('componentChart');
    if (!ctx) return;

    if (componentChartInstance) componentChartInstance.destroy();

    const labels = foods.map(f => CLASS_LABELS[f.class_name] || f.class_name);
    const kcalData = foods.map(f => f.nutrition.kalori_kcal);
    const bgColors = foods.map(f => CLASS_COLORS[f.class_name] || '#64748b');

    componentChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Kalori (kcal)',
                data: kcalData,
                backgroundColor: bgColors.map(c => c + '99'),
                borderColor: bgColors,
                borderWidth: 2,
                borderRadius: 6,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            indexAxis: 'y',
            plugins: {
                legend: { display: false },
                title: {
                    display: true,
                    text: 'Kalori per Komponen',
                    color: '#f1f5f9',
                    font: { family: 'Inter', size: 13, weight: '600' },
                    padding: { bottom: 8 },
                },
            },
            scales: {
                x: {
                    grid: { color: 'rgba(148,163,184,0.08)' },
                    ticks: { color: '#94a3b8', font: { family: 'Inter', size: 11 } },
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#f1f5f9', font: { family: 'Inter', size: 11 } },
                },
            },
        },
    });
}
