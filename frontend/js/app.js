// app.js — Main application logic for Tailwind v2.0 UI

let currentFile = null;
let lastResult = null;

const CLASS_ICONS = {
    buah: '🍊', lauk: '🍗', makanan_pokok: '🍚', sayur: '🥬', susu: '🥛'
};

const CLASS_COLORS = {
    buah: '#f97316', lauk: '#ef4444', makanan_pokok: '#3b82f6',
    sayur: '#22c55e', susu: '#a855f7'
};

// ===== Init =====
document.addEventListener('DOMContentLoaded', () => {
    loadSettings();
    initFileInput();
    renderHistory();
});

// ===== Toast =====
function showToast(msg) {
    const toast = document.getElementById('toast');
    toast.textContent = msg;
    toast.setAttribute('data-show', 'true');
    setTimeout(() => toast.setAttribute('data-show', 'false'), 3000);
}

// ===== Upload Zone =====
function initFileInput() {
    const input = document.getElementById('fileInput');
    if (!input) return;
    input.addEventListener('change', e => {
        if (e.target.files.length) handleFile(e.target.files[0]);
    });
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showToast('❌ File harus berupa gambar');
        return;
    }
    currentFile = file;
    const url = URL.createObjectURL(file);
    showPreview(url);
}

function showPreview(url) {
    document.getElementById('previewImage').src = url;
    document.getElementById('previewContainer').classList.remove('hidden');
    document.getElementById('scanLine').classList.remove('hidden');
    document.getElementById('analyzeBtn').classList.remove('hidden');
    document.getElementById('uploadLabel').classList.add('hidden');
    document.getElementById('scanStatus').textContent = "Gambar Siap!";
    
    document.getElementById('resultsContainer').classList.add('hidden');
    document.getElementById('detectionOverlays').innerHTML = ''; 
}

function clearPreview() {
    currentFile = null;
    document.getElementById('previewContainer').classList.add('hidden');
    document.getElementById('scanLine').classList.add('hidden');
    document.getElementById('analyzeBtn').classList.add('hidden');
    document.getElementById('uploadLabel').classList.remove('hidden');
    document.getElementById('scanStatus').textContent = "Menunggu Gambar...";
    document.getElementById('fileInput').value = '';
    document.getElementById('detectionOverlays').innerHTML = ''; 
    document.getElementById('resultsContainer').classList.add('hidden');
}

// ===== Analysis =====
async function analyzeFood() {
    const file = currentFile;
    if (!file) { showToast('❌ Pilih gambar terlebih dahulu'); return; }

    const settings = getSettings();
    const loading = document.getElementById('loadingOverlay');
    const results = document.getElementById('resultsContainer');
    const analyzeBtn = document.getElementById('analyzeBtn');

    loading.classList.remove('hidden');
    results.classList.add('hidden');
    analyzeBtn.classList.add('hidden');
    document.getElementById('scanStatus').textContent = "Menganalisis Makanan...";

    try {
        const result = await detectFood(file, settings);
        lastResult = result;
        lastResult._fileName = file.name || 'capture.jpg';
        
        document.getElementById('scanLine').classList.add('hidden');
        document.getElementById('scanStatus').textContent = "Analisis Selesai";

        renderResults(result);
        addToHistory(result, file);
        
        loading.classList.add('hidden');
        results.classList.remove('hidden');
        
        // Tiny delay so CSS transitions can catch the display change
        setTimeout(() => {
            renderMetrics(result.totals);
        }, 100);

        results.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (e) {
        loading.classList.add('hidden');
        analyzeBtn.classList.remove('hidden');
        document.getElementById('scanStatus').textContent = "Gambar Siap!";
        showToast('❌ Gagal menganalisis: ' + e.message);
    }
}

// ===== Render Results =====
function renderResults(result) {
    // 1. Image with Bounding Boxes
    const overlays = document.getElementById('detectionOverlays');
    overlays.innerHTML = '';
    
    // We assume the previewImage is square logic, but we'll use percentages for bounding boxes
    const imgWidth = result.debug_info.original_width || 800;
    const imgHeight = result.debug_info.original_height || 800;

    result.detections.forEach(d => {
        // [x_min, y_min, x_max, y_max]
        const left = (d.bbox[0] / imgWidth) * 100;
        const top = (d.bbox[1] / imgHeight) * 100;
        const width = ((d.bbox[2] - d.bbox[0]) / imgWidth) * 100;
        const height = ((d.bbox[3] - d.bbox[1]) / imgHeight) * 100;
        
        const color = CLASS_COLORS[d.class_name] || '#3bbffa';
        
        const box = document.createElement('div');
        box.className = 'absolute border-2 rounded-lg';
        box.style.left = `${left}%`;
        box.style.top = `${top}%`;
        box.style.width = `${width}%`;
        box.style.height = `${height}%`;
        box.style.borderColor = color;
        box.style.boxShadow = `0 0 10px ${color}`;
        
        const label = document.createElement('span');
        label.className = 'absolute -top-6 left-0 text-[9px] font-bold px-2 py-0.5 rounded-full uppercase tracking-tighter text-white';
        label.style.backgroundColor = color;
        label.innerText = `${CLASS_ICONS[d.class_name] || ''} ${d.class_name}`;
        
        box.appendChild(label);
        overlays.appendChild(box);
    });

    // 2. Table Breakdown
    const tbody = document.getElementById('foodTableBody');
    tbody.innerHTML = result.foods.map(f => `
        <tr class="border-b border-outline-variant/10 last:border-0">
            <td class="py-3 font-bold flex items-center gap-2">
                <div class="w-3 h-3 rounded-full shadow-lg" style="background:${CLASS_COLORS[f.class_name]||'#ccc'}"></div>
                ${CLASS_ICONS[f.class_name] || ''} <span class="capitalize">${f.class_name.replace('_',' ')}</span>
            </td>
            <td class="py-3 text-on-surface-variant">${f.estimasi_gram}g</td>
            <td class="py-3 text-primary font-bold">${f.nutrition.kalori_kcal.toFixed(0)}</td>
        </tr>
    `).join('');

    // 3. Smart Warning / Summary
    document.getElementById('summaryText').innerHTML = `<span class="font-bold">Hasil Analisis:</span> ${result.summary}`;
}

// ===== Render Metrics (SVG Rings) =====
function renderMetrics(totals) {
    const elKcal = document.getElementById('valKcal');
    const elPro = document.getElementById('valPro');
    const elCarbs = document.getElementById('valCarbs');
    const elFats = document.getElementById('valFats');

    if (elKcal) elKcal.textContent = totals.kalori_kcal.toFixed(0);
    if (elPro) elPro.textContent = totals.protein_g.toFixed(0);
    if (elCarbs) elCarbs.textContent = totals.karbohidrat_g.toFixed(0);
    if (elFats) elFats.textContent = totals.lemak_g.toFixed(0);

    // Calculate percentages for the rings (mock targets for standard 2000kcal diet per meal)
    // Assume per meal max: 700 kcal, 30g protein
    const calPct = Math.min((totals.kalori_kcal / 700) * 100, 100);
    const proPct = Math.min((totals.protein_g / 30) * 100, 100);

    // Circumference of r=34 is 2 * PI * 34 = 213.6
    const circumference = 213.6;
    
    const calOffset = circumference - (calPct / 100) * circumference;
    const proOffset = circumference - (proPct / 100) * circumference;

    const calRing = document.getElementById('calRing');
    const proRing = document.getElementById('proRing');
    
    if (calRing) {
        calRing.style.strokeDashoffset = calOffset;
        document.getElementById('calPct').textContent = `${calPct.toFixed(0)}%`;
    }
    
    if (proRing) {
        proRing.style.strokeDashoffset = proOffset;
        document.getElementById('proPct').textContent = `${proPct.toFixed(0)}%`;
    }
}

// ===== Actions =====
function newAnalysis() {
    clearPreview();
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function shareResult() {
    if (!lastResult) return;
    const text = `🍱 MyMBG Analysis\n\n` +
        `🔥 Kalori: ${lastResult.totals.kalori_kcal.toFixed(0)} kcal\n` +
        `💪 Protein: ${lastResult.totals.protein_g.toFixed(0)} g\n` +
        `🌾 Karbo: ${lastResult.totals.karbohidrat_g.toFixed(0)} g\n` +
        `🧈 Lemak: ${lastResult.totals.lemak_g.toFixed(0)} g\n\n${lastResult.summary}`;

    if (navigator.share) {
        try { await navigator.share({ title: 'MyMBG Analysis', text }); } catch (e) { /* cancelled */ }
    } else {
        await navigator.clipboard.writeText(text);
        showToast('📋 Ringkasan gizi disalin ke clipboard!');
    }
}

function downloadResult() {
    showToast('⬇️ Mempersiapkan PDF Laporan Gizi...');
    setTimeout(() => {
        showToast('✅ Berhasil menyalin laporan!');
        // Note: Actual PDF generation requires libraries like html2pdf.js or jsPDF.
        // As a placeholder, we use sharing logic or open print dialog.
        window.print();
    }, 1500);
}

// ===== History =====
function addToHistory(result, file) {
    const history = getHistory();
    const entry = {
        id: Date.now(),
        date: new Date().toLocaleString('id-ID'),
        classes: result.detections.map(d => d.class_name),
        kcal: result.totals.kalori_kcal,
        thumb: result.annotated_image_b64.substring(0, 2000), // truncated for storage 
        total_gram: result.total_gram,
    };
    history.unshift(entry);
    if (history.length > 20) history.pop(); // limit
    localStorage.setItem('mbg_history_v2', JSON.stringify(history));
    renderHistory();
}

function getHistory() {
    try {
        return JSON.parse(localStorage.getItem('mbg_history_v2') || '[]');
    } catch { return []; }
}

function renderHistory() {
    const list = document.getElementById('historyList');
    if (!list) return;
    const history = getHistory();

    if (!history.length) {
        list.innerHTML = `<div class="p-6 text-center text-on-surface-variant">Belum ada riwayat. Mulai analisis pertama Anda!</div>`;
        return;
    }

    list.innerHTML = history.map(h => `
        <div class="glass-card p-4 rounded-2xl flex items-center gap-4 cursor-pointer hover:bg-surface-container-high transition-all">
            <div class="w-16 h-16 rounded-xl overflow-hidden bg-surface-container-highest shrink-0 relative">
                <img src="data:image/jpeg;base64,${h.thumb}..." class="w-full h-full object-cover">
            </div>
            <div class="flex-1">
                <p class="text-xs text-on-surface-variant mb-1">${h.date}</p>
                <div class="flex flex-wrap gap-1 mb-1">
                    ${h.classes.map(c => `
                        <span class="text-[9px] font-bold bg-primary/20 text-primary px-2 py-0.5 rounded-full capitalize">${c.replace('_',' ')}</span>
                    `).join('')}
                </div>
                <p class="text-sm font-bold"><span class="text-orange-500">🔥 ${h.kcal.toFixed(0)} kcal</span> | ⚖️ ${h.total_gram?.toFixed(0) || '?'} g</p>
            </div>
            <span class="material-symbols-outlined text-outline-variant">chevron_right</span>
        </div>
    `).join('');
}


// ===== Settings =====
function getSettings() {
    return {
        aiMode: document.getElementById('aiMode')?.value || 'hybrid',
        llmModel: document.getElementById('llmModel')?.value || 'openrouter/google/gemini-2.5-flash',
        apiKey: document.getElementById('apiKey')?.value || '',
        confidence: parseFloat(document.getElementById('confidence')?.value || '0.25'),
        scaleFactor: parseFloat(document.getElementById('scaleFactor')?.value || '0.5'),
        highRecall: document.getElementById('highRecall')?.checked ?? true,
        trayFilter: document.getElementById('trayFilter')?.checked ?? true,
        semanticSlot: document.getElementById('semanticSlot')?.checked ?? true,
        autoEggFix: document.getElementById('autoEggFix')?.checked ?? true,
        eggTarget: 'makanan_pokok',
        rescueConf: 0.12,
        minConfPost: 0.35,
    };
}

function loadSettings() {
    fetchConfig().then(config => {
        if (config && config.default_api_key && document.getElementById('apiKey')) {
            document.getElementById('apiKey').value = config.default_api_key;
        }
    });

    try {
        const saved = JSON.parse(localStorage.getItem('mbg_settings_v2') || '{}');
        if (saved.aiMode && document.getElementById('aiMode')) document.getElementById('aiMode').value = saved.aiMode;
        if (saved.llmModel && document.getElementById('llmModel')) document.getElementById('llmModel').value = saved.llmModel;
    } catch { /* ignore */ }
}

function saveSettingsToLocal() {
    const settings = {
        aiMode: document.getElementById('aiMode')?.value,
        llmModel: document.getElementById('llmModel')?.value,
    };
    localStorage.setItem('mbg_settings_v2', JSON.stringify(settings));
}
