// @ts-nocheck
/* eslint-disable */
const API_BASE = 'https://api-mbg.zenx.my.id';

export async function fetchConfig() {
    try {
        const resp = await fetch(`${API_BASE}/api/config`);
        return await resp.json();
    } catch (e) {
        console.error('Config fetch failed:', e);
        return null;
    }
}

export async function detectFood(imageFile: File, settings: Record<string, any>) {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('confidence', settings.confidence || "0.25");
    formData.append('scale_factor', settings.scaleFactor || "1.0");
    formData.append('high_recall', settings.highRecall !== false ? "true" : "false");
    formData.append('rescue_conf', settings.rescueConf || "0.12");
    formData.append('min_conf_post', settings.minConfPost || "0.35");
    formData.append('tray_slot_filter', settings.trayFilter !== false ? "true" : "false");
    formData.append('semantic_slot', settings.semanticSlot !== false ? "true" : "false");
    formData.append('auto_egg_fix', settings.autoEggFix !== false ? "true" : "false");
    formData.append('egg_target', settings.eggTarget || 'makanan_pokok');
    formData.append('ai_mode', settings.aiMode || 'llm_primary');
    formData.append('llm_api_key', settings.apiKey || '');
    formData.append('llm_model', settings.llmModel || 'google/gemini-2.0-flash-001');

    const resp = await fetch(`${API_BASE}/api/detect`, {
        method: 'POST',
        body: formData,
    });

    if (!resp.ok) {
        const err = await resp.json().catch(() => ({ error: 'Network response was not ok' }));
        throw new Error(err.error || 'Detection failed');
    }
    return await resp.json();
}
