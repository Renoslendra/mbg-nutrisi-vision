// api.js — Communication with FastAPI backend

const API_BASE = window.location.origin;

async function fetchConfig() {
    try {
        const resp = await fetch(`${API_BASE}/api/config`);
        return await resp.json();
    } catch (e) {
        console.error('Config fetch failed:', e);
        return null;
    }
}

async function detectFood(imageFile, settings) {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('confidence', settings.confidence || 0.25);
    formData.append('scale_factor', settings.scaleFactor || 1.0);
    formData.append('high_recall', settings.highRecall !== false);
    formData.append('rescue_conf', settings.rescueConf || 0.12);
    formData.append('min_conf_post', settings.minConfPost || 0.35);
    formData.append('tray_slot_filter', settings.trayFilter !== false);
    formData.append('semantic_slot', settings.semanticSlot !== false);
    formData.append('auto_egg_fix', settings.autoEggFix !== false);
    formData.append('egg_target', settings.eggTarget || 'makanan_pokok');
    formData.append('ai_mode', settings.aiMode || 'llm_primary');
    formData.append('llm_api_key', settings.apiKey || '');
    formData.append('llm_model', settings.llmModel || 'google/gemini-2.0-flash-001');

    const resp = await fetch(`${API_BASE}/api/detect`, {
        method: 'POST',
        body: formData,
    });

    if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.error || 'Detection failed');
    }
    return await resp.json();
}

async function saveCorrections(sourceLabel, imageWidth, imageHeight, corrections) {
    const formData = new FormData();
    formData.append('source_label', sourceLabel);
    formData.append('image_width', imageWidth);
    formData.append('image_height', imageHeight);
    formData.append('corrections_json', JSON.stringify(corrections));

    const resp = await fetch(`${API_BASE}/api/correct`, {
        method: 'POST',
        body: formData,
    });
    return await resp.json();
}
