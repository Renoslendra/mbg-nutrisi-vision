// @ts-nocheck
/* eslint-disable */
"use client";

import { useState, useRef, useEffect } from "react";
import { detectFood, fetchConfig } from "@/lib/api";

type Section = "analyze" | "history" | "settings";

const CLASS_ICONS: Record<string, string> = {
  buah: "🍊", lauk: "🍗", makanan_pokok: "🍚", sayur: "🥬", susu: "🥛"
};

const CLASS_COLORS: Record<string, string> = {
  buah: "#f97316", lauk: "#ef4444", makanan_pokok: "#3b82f6",
  sayur: "#22c55e", susu: "#a855f7"
};

export default function Home() {
  const [activeSection, setActiveSection] = useState<Section>("analyze");
  
  // Analyze State
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Settings State
  const [settings, setSettings] = useState({
    aiMode: "llm_primary",
    llmModel: "gemini-2.5-flash",
    apiKey: "",
    confidence: "0.15",
    scaleFactor: "1.0",
    highRecall: true,
    trayFilter: true,
    semanticSlot: true,
    autoEggFix: true,
    eggTarget: "lauk",
  });

  // History State
  const [historyList, setHistoryList] = useState<any[]>([]);

  // Toast
  const [toastMsg, setToastMsg] = useState<{msg: string, show: boolean}>({msg: "", show: false});

  const showToast = (msg: string) => {
    setToastMsg({ msg, show: true });
    setTimeout(() => setToastMsg({ msg, show: false }), 3500);
  };

  useEffect(() => {
    // Load local storage
    try {
      const savedHist = JSON.parse(localStorage.getItem("mbg_history_v2") || "[]");
      setHistoryList(savedHist);
      const savedSettings = JSON.parse(localStorage.getItem("mbg_settings_v2") || "{}");
      
      // Paksa ganti model lama ke model 2.5 jika nyangkut di cache browser
      if (savedSettings.llmModel === "gemini-1.5-pro" || savedSettings.llmModel === "gemini-2.5-pro" || savedSettings.llmModel === "openrouter/google/gemini-2.5-flash") {
        savedSettings.llmModel = "gemini-2.5-flash";
      }

      setSettings(s => ({ ...s, ...savedSettings }));
    } catch {}

    fetchConfig().then(config => {
      if (config?.default_api_key) {
        setSettings(s => ({ ...s, apiKey: config.default_api_key }));
      }
    });
  }, []);

  const saveSettings = () => {
    localStorage.setItem("mbg_settings_v2", JSON.stringify({
      aiMode: settings.aiMode,
      llmModel: settings.llmModel,
    }));
    showToast("Setelan berhasil disimpan ✨");
  };

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      showToast("❌ File harus berupa gambar");
      return;
    }
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setResult(null);

    const compressBase64 = (base64Str: string): Promise<string> => {
      return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
          const canvas = document.createElement("canvas");
          const ctx = canvas.getContext("2d");
          const size = 120; // 120px is crisp enough for thumbnails
          
          let width = img.width;
          let height = img.height;
          if (width > height) {
            width = size * (width / height);
            height = size;
          } else {
            height = size * (height / width);
            width = size;
          }
          
          canvas.width = size;
          canvas.height = size;
          if (ctx) {
              ctx.fillStyle = "#0f172a";
              ctx.fillRect(0,0,size,size);
              ctx.drawImage(img, (size - width) / 2, (size - height) / 2, width, height);
          }
          resolve(canvas.toDataURL("image/jpeg", 0.5).split(",")[1]);
        };
        img.onerror = () => resolve("");
        img.src = "data:image/jpeg;base64," + base64Str;
      });
    };

    try {
      console.log("====== MEMULAI ANALISIS ======");
      console.log("Settings yang dikirim:", settings);
      
      const res = await detectFood(file, settings);
      console.log("✅ API Respons Diterima:", res);
      
      const allEmptyFoodNames = res.detections?.every((d: any) => !d.food_name || d.food_name.trim() === "");
      if (settings.aiMode !== "yolo_only" && allEmptyFoodNames && res.detections?.length > 0) {
        console.warn("⚠️ PERINGATAN LLM: Gemini tidak memberikan nama spesifik makanan (food_name kosong).");
        console.warn("Terdapat kemungkinan: (1) Server API tidak mengonfigurasi GEMINI_API_KEY di .env. (2) Limit akses Gemini tercapai. Sistem jatuh ke YOLO Dasar.");
      }

      setResult(res);
      showToast("Analisis Selesai");
      
      // Save to history
      const thumbB64 = await compressBase64(res.annotated_image_b64);
      const entry = {
        id: Date.now(),
        date: new Date().toLocaleString("id-ID"),
        classes: res.detections.map((d: any) => d.class_name),
        kcal: res.totals.kalori_kcal,
        thumb: thumbB64,
        total_gram: res.total_gram,
      };
      
      setHistoryList(prev => {
        const newHist = [entry, ...prev].slice(0, 20);
        localStorage.setItem("mbg_history_v2", JSON.stringify(newHist));
        return newHist;
      });
      
    } catch (err: any) {
      console.error("❌ Analisis Gagal/Terjadi Error:", err);
      showToast("❌ Gagal menganalisis: " + err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleShare = async () => {
    if (!result) return;
    const text = `🍱 MyMBG Analysis\n\n` +
                 `🔥 Kalori: ${result.totals.kalori_kcal.toFixed(0)} kcal\n` +
                 `💪 Protein: ${result.totals.protein_g.toFixed(0)} g\n` +
                 `🌾 Karbo: ${result.totals.karbohidrat_g.toFixed(0)} g\n` +
                 `🧈 Lemak: ${result.totals.lemak_g.toFixed(0)} g\n\n${result.summary}`;
    
    if (navigator.share) {
      try { await navigator.share({ title: "MyMBG Analysis", text }); } catch {}
    } else {
      await navigator.clipboard.writeText(text);
      showToast("📋 Ringkasan gizi disalin ke clipboard!");
    }
  };

  const newAnalysis = () => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  // Ring Calculation
  const getRingOffset = (pct: number) => {
    const circumference = 2 * Math.PI * 42;
    return circumference - (Math.min(pct, 100) / 100) * circumference;
  };

  return (
    <>
      <header className="fixed top-0 w-full z-50 bg-slate-950/50 backdrop-blur-xl border-b border-white/5 flex justify-between items-center px-6 h-20 transition-all">
        <div className="flex items-center gap-3 group cursor-pointer" onClick={() => setActiveSection('analyze')}>
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-sky-400 to-indigo-500 flex items-center justify-center shadow-lg shadow-sky-500/20 group-hover:scale-105 transition-transform duration-300">
            <span className="material-symbols-outlined text-white" style={{ fontVariationSettings: "'FILL' 1" }}>restaurant_menu</span>
          </div>
          <h1 className="text-2xl font-black font-headline tracking-tight text-white">My<span className="text-sky-400">MBG</span></h1>
        </div>
        <div className="flex items-center gap-5">
          <button onClick={() => setActiveSection("settings")} className="text-slate-400 hover:text-white transition-colors">
            <span className="material-symbols-outlined hover:rotate-90 transition-transform duration-500">settings</span>
          </button>
          <div className="w-11 h-11 rounded-full p-[2px] bg-gradient-to-br from-sky-400 to-indigo-500 cursor-pointer hover:scale-105 transition-transform">
            <div className="w-full h-full rounded-full overflow-hidden border-2 border-slate-950">
              <img alt="User" className="w-full h-full object-cover" src="https://ui-avatars.com/api/?name=User&background=020617&color=38bdf8&bold=true" />
            </div>
          </div>
        </div>
      </header>

      <main className="pt-22 pb-36 px-4 sm:px-6 space-y-10 max-w-xl mx-auto relative z-10 w-full">
        {/* ANALYZE SECTION */}
        {activeSection === "analyze" && (
          <div className="animate-fade-in section-container">
            <section className="print:hidden text-center space-y-4 mb-10 pt-4">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-500/10 border border-sky-500/20 text-sky-400 text-xs font-bold font-headline uppercase tracking-widest mb-2 animate-float">
                <span className="w-2 h-2 rounded-full bg-sky-400 animate-pulse"></span> Vision AI Core
              </div>
              <h2 className="text-4xl md:text-5xl font-black font-headline leading-[1.1] tracking-tight text-white drop-shadow-lg">
                Kenali Gizi<br /><span className="text-gradient">Dalam Sekejap</span>
              </h2>
              <p className="text-slate-400 text-lg font-medium px-4">AI Cerdas pemindai makanan untuk pantauan asupan kalori Anda.</p>
            </section>

            <section className="print:hidden mb-10 w-full relative">
              <div className="absolute -inset-1 bg-gradient-to-r from-sky-500 to-indigo-500 rounded-3xl blur opacity-20 group-hover:opacity-40 transition duration-1000 group-hover:duration-200"></div>
              <div className="relative glass-card rounded-[2rem] p-6 lg:p-8 flex flex-col items-center justify-center overflow-hidden min-h-[360px]">
                {!previewUrl && (
                  <div className="flex flex-col items-center justify-center space-y-6 w-full py-8">
                    <div className="w-24 h-24 rounded-full bg-sky-500/10 flex items-center justify-center animate-pulse-glow mb-2">
                       <span className="material-symbols-outlined text-5xl text-sky-400" style={{ fontVariationSettings: "'FILL' 1" }}>view_in_ar</span>
                    </div>
                    <label className="relative group cursor-pointer w-full max-w-xs">
                      <input ref={fileInputRef} onChange={handleFile} capture="environment" accept="image/*" className="hidden" type="file" />
                      <div className="flex items-center justify-center gap-3 btn-gradient px-8 py-4 rounded-2xl text-white font-bold text-lg w-full">
                        <span className="material-symbols-outlined">photo_camera</span>
                        <span>Mulai Scan</span>
                      </div>
                    </label>
                  </div>
                )}

                {previewUrl && (
                  <div className="relative w-full aspect-[4/3] rounded-2xl overflow-hidden border border-white/10 bg-slate-900 shadow-inner">
                    <img className="w-full h-full object-cover opacity-70" src={previewUrl} alt="Preview" />
                    <div className="absolute inset-0 bg-sky-900/20 mix-blend-overlay pointer-events-none"></div>
                    
                    {!result && !loading && <div className="absolute w-full z-10 animate-scan scan-line"></div>}
                    {loading && <div className="absolute w-full z-10 animate-scan scan-line" style={{animationDuration: "1.5s"}}></div>}
                    
                    {/* Bounding Boxes */}
                    {result && result.detections.map((d: any, i: number) => {
                       const w = result.debug_info?.original_width || 800;
                       const h = result.debug_info?.original_height || 800;
                       const left = (d.bbox[0] / w) * 100;
                       const top = (d.bbox[1] / h) * 100;
                       const width = ((d.bbox[2] - d.bbox[0]) / w) * 100;
                       const height = ((d.bbox[3] - d.bbox[1]) / h) * 100;
                       const color = CLASS_COLORS[d.class_name] || "#38bdf8";

                       return (
                        <div key={i} className="absolute border-2 rounded-lg" style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%`, borderColor: color, boxShadow: `0 0 10px ${color}` }}>
                          <span className="absolute -top-6 left-0 text-[10px] font-bold px-2 py-0.5 rounded-full uppercase tracking-tighter text-white whitespace-nowrap" style={{ backgroundColor: color }}>
                            {CLASS_ICONS[d.class_name]} {d.food_name || d.class_name}
                          </span>
                        </div>
                       );
                    })}

                    <div className="absolute top-4 left-4 w-6 h-6 border-t-2 border-l-2 border-sky-400 rounded-tl-lg"></div>
                    <div className="absolute top-4 right-4 w-6 h-6 border-t-2 border-r-2 border-sky-400 rounded-tr-lg"></div>
                    <div className="absolute bottom-4 left-4 w-6 h-6 border-b-2 border-l-2 border-sky-400 rounded-bl-lg"></div>
                    <div className="absolute bottom-4 right-4 w-6 h-6 border-b-2 border-r-2 border-sky-400 rounded-br-lg"></div>
                  </div>
                )}

                <div className="mt-6 flex flex-col items-center gap-4 w-full px-4">
                  <p className="text-xs font-headline uppercase tracking-[0.2em] text-sky-400 font-bold bg-sky-950/50 px-4 py-1.5 rounded-full border border-sky-800/50">
                     {!file ? "Menunggu Gambar" : (loading ? "Menganalisis Makanan..." : (result ? "Analisis Selesai" : "Gambar Siap!"))}
                  </p>
                  
                  {file && !loading && !result && (
                    <button onClick={handleAnalyze} className="btn-gradient text-white font-bold px-8 py-4 w-full max-w-xs rounded-2xl shadow-lg shadow-sky-500/25 flex items-center justify-center gap-2 text-lg hover:scale-105 active:scale-95 transition-all">
                      <span className="material-symbols-outlined">psychology</span> Analisis AI
                    </button>
                  )}
                </div>
              </div>
            </section>

            {loading && (
              <div className="py-12 flex flex-col items-center justify-center space-y-6 glass-card rounded-[2rem] animate-fade-in">
                <div className="relative w-20 h-20">
                  <div className="absolute inset-0 border-4 border-white/10 rounded-full"></div>
                  <div className="absolute inset-0 border-4 border-sky-400 rounded-full border-t-transparent animate-spin"></div>
                  <div className="absolute inset-0 flex items-center justify-center">
                      <span className="material-symbols-outlined text-sky-400 animate-pulse">nutrition</span>
                  </div>
                </div>
                <div className="text-center space-y-1">
                  <p className="text-white font-bold font-headline text-lg">Memproses Neural Network</p>
                  <p className="text-sm text-slate-400 font-medium">Mengidentifikasi porsi & kalori...</p>
                </div>
              </div>
            )}

            {result && (
              <section className="space-y-6 mt-10 animate-fade-in">
                <div className="flex items-center gap-3 mb-2">
                    <div className="w-2 h-8 bg-sky-400 rounded-full"></div>
                    <h3 className="text-2xl font-headline font-black text-white">Ringkasan Gizi</h3>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div className="glass-card p-6 rounded-[2rem] flex flex-col items-center gap-4 relative overflow-hidden group">
                      <div className="absolute top-0 right-0 w-24 h-24 bg-rose-500/10 rounded-full blur-2xl group-hover:bg-rose-500/20 transition-all"></div>
                      <div className="relative w-24 h-24 flex items-center justify-center">
                          <svg className="w-full h-full -rotate-90 drop-shadow-[0_0_10px_rgba(244,63,94,0.3)]">
                              <circle className="text-white/5" cx="48" cy="48" fill="transparent" r="42" stroke="currentColor" strokeWidth="8"></circle>
                              <circle className="text-rose-500 transition-all duration-1500 ease-out" cx="48" cy="48" fill="transparent" r="42" stroke="currentColor" strokeDasharray="264" strokeDashoffset={getRingOffset(Math.min((result.totals.kalori_kcal / 700)*100, 100))} strokeLinecap="round" strokeWidth="8"></circle>
                          </svg>
                          <span className="absolute text-sm font-bold text-white">{Math.min((result.totals.kalori_kcal / 700)*100, 100).toFixed(0)}%</span>
                      </div>
                      <div className="text-center z-10">
                          <p className="text-[11px] font-headline uppercase tracking-widest text-slate-400 font-bold mb-1">Total Kalori</p>
                          <p className="text-2xl font-headline font-black text-white">{result.totals.kalori_kcal.toFixed(0)} <span className="text-sm font-medium text-slate-400">kcal</span></p>
                      </div>
                  </div>

                  <div className="glass-card p-6 rounded-[2rem] flex flex-col items-center gap-4 relative overflow-hidden group">
                      <div className="absolute top-0 right-0 w-24 h-24 bg-sky-500/10 rounded-full blur-2xl group-hover:bg-sky-500/20 transition-all"></div>
                      <div className="relative w-24 h-24 flex items-center justify-center">
                          <svg className="w-full h-full -rotate-90 drop-shadow-[0_0_10px_rgba(14,165,233,0.3)]">
                              <circle className="text-white/5" cx="48" cy="48" fill="transparent" r="42" stroke="currentColor" strokeWidth="8"></circle>
                              <circle className="text-sky-400 transition-all duration-1500 ease-out" cx="48" cy="48" fill="transparent" r="42" stroke="currentColor" strokeDasharray="264" strokeDashoffset={getRingOffset(Math.min((result.totals.protein_g / 30)*100, 100))} strokeLinecap="round" strokeWidth="8"></circle>
                          </svg>
                          <span className="absolute text-sm font-bold text-white">{Math.min((result.totals.protein_g / 30)*100, 100).toFixed(0)}%</span>
                      </div>
                      <div className="text-center z-10">
                          <p className="text-[11px] font-headline uppercase tracking-widest text-slate-400 font-bold mb-1">Protein</p>
                          <p className="text-2xl font-headline font-black text-white">{result.totals.protein_g.toFixed(0)} <span className="text-sm font-medium text-slate-400">g</span></p>
                      </div>
                  </div>
                </div>

                <div className="relative glass-card p-6 rounded-3xl flex flex-col gap-4 overflow-hidden border border-indigo-500/30 group mt-2">
                  <div className="absolute inset-0 bg-gradient-to-br from-indigo-500/10 via-sky-500/5 to-purple-500/10 opacity-50 group-hover:opacity-100 transition-opacity duration-700"></div>
                  <div className="relative z-10 flex items-center gap-3">
                      <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-500 flex items-center justify-center shrink-0 shadow-lg shadow-indigo-500/30">
                          <span className="material-symbols-outlined text-white animate-pulse" style={{ fontVariationSettings: "'FILL' 1" }}>auto_awesome</span>
                      </div>
                      <h4 className="text-lg font-headline font-black text-transparent bg-clip-text bg-gradient-to-r from-sky-400 to-purple-400">
                          AI Nutrition Insight
                      </h4>
                  </div>
                  <div className="relative z-10 text-sm leading-relaxed text-slate-200 pl-1 font-medium space-y-2">
                     {result.summary.split('\\n').map((line: string, i: number) => (
                         <p key={i}>{line.replace('•', '👉')}</p>
                     ))}
                  </div>
                </div>

                <div className="glass-card p-6 rounded-3xl overflow-hidden">
                  <p className="text-xs font-bold font-headline uppercase tracking-[0.2em] text-sky-400 mb-5 pl-2">Rincian Komponen</p>
                  <div className="overflow-x-auto">
                      <table className="w-full text-sm text-left border-collapse">
                          <thead>
                              <tr className="text-slate-400 font-headline border-b border-white/10 uppercase tracking-widest text-[10px]">
                                  <th className="pb-3 pl-2 font-bold">Item Makanan</th>
                                  <th className="pb-3 font-bold text-center">Gram</th>
                                  <th className="pb-3 pr-2 font-bold text-right">Kalori</th>
                              </tr>
                          </thead>
                          <tbody className="text-white align-middle">
                            {result.foods.map((f: any, i: number) => (
                              <tr key={i} className="border-b border-white/5 last:border-0">
                                <td className="py-4 pl-2 font-bold flex items-center gap-3">
                                  <div className="w-3 h-3 rounded-full shadow-lg" style={{backgroundColor: CLASS_COLORS[f.class_name] || "#ccc"}}></div>
                                  <span className="text-lg">{CLASS_ICONS[f.class_name]}</span>
                                  <div className="flex flex-col">
                                    <span className="capitalize font-bold">{f.food_name || f.class_name.replace("_", " ")}</span>
                                    {f.food_name && <span className="text-[10px] text-slate-500 capitalize font-normal">{f.class_name.replace("_", " ")}</span>}
                                  </div>
                                </td>
                                <td className="py-4 text-slate-300 text-center font-medium">{f.estimasi_gram}g</td>
                                <td className="py-4 pr-2 text-sky-400 font-bold text-right">{f.nutrition.kalori_kcal.toFixed(0)}</td>
                              </tr>
                            ))}
                          </tbody>
                      </table>
                  </div>
                </div>

                <div className="print:hidden grid gap-4 mt-6">
                  <button onClick={() => { showToast('⬇️ Mempersiapkan PDF Laporan Gizi...'); setTimeout(() => window.print(), 1500) }} className="btn-gradient w-full py-4 rounded-2xl font-black font-headline text-white flex items-center justify-center gap-3 text-lg hover:scale-[1.02] transition-transform">
                      <span className="material-symbols-outlined" style={{ fontVariationSettings: "'FILL' 1" }}>file_download</span>
                      Simpan Laporan PDF
                  </button>
                  <div className="grid grid-cols-2 gap-4">
                      <button onClick={newAnalysis} className="glass-card glass-card-hover py-4 rounded-2xl font-bold flex items-center justify-center gap-2 text-white transition-all cursor-pointer">
                          <span className="material-symbols-outlined text-sky-400">restart_alt</span> Scan Baru
                      </button>
                      <button onClick={handleShare} className="glass-card glass-card-hover py-4 rounded-2xl font-bold flex items-center justify-center gap-2 text-white transition-all cursor-pointer">
                          <span className="material-symbols-outlined text-indigo-400">share</span> Bagikan
                      </button>
                  </div>
                </div>
              </section>
            )}
          </div>
        )}

        {/* HISTORY SECTION */}
        {activeSection === "history" && (
          <div className="animate-fade-in section-container w-full">
            <div className="flex items-center gap-3 mb-8 pt-4">
              <div className="w-2 h-8 bg-indigo-500 rounded-full"></div>
              <h2 className="text-3xl md:text-4xl font-black font-headline text-white">Riwayat Menu</h2>
            </div>
            
            <div className="glass-card p-6 rounded-3xl flex items-center justify-between mb-8 overflow-hidden relative group">
                <div className="absolute inset-0 bg-gradient-to-r from-amber-500/10 to-orange-500/5 group-hover:opacity-100 transition duration-500"></div>
                <div className="space-y-1 relative z-10">
                    <p className="font-bold text-white font-headline text-lg">Perjalanan Nutrisi</p>
                    <p className="text-xs text-slate-400 font-medium">Terus pantau untuk gaya hidup sehat.</p>
                </div>
                <div className="relative z-10 w-12 h-12 rounded-full bg-amber-500/20 flex items-center justify-center shadow-[0_0_15px_rgba(245,158,11,0.3)]">
                    <span className="material-symbols-outlined text-amber-400 text-2xl" style={{ fontVariationSettings: "'FILL' 1" }}>emoji_events</span>
                </div>
            </div>

            <div className="space-y-4 pb-10 w-full">
              {historyList.length === 0 ? (
                 <div className="p-6 text-center text-slate-400">Belum ada riwayat. Mulai analisis pertama Anda!</div>
              ) : (
                historyList.map(h => (
                  <div key={h.id} className="glass-card p-4 rounded-2xl flex items-center gap-4 cursor-pointer hover:bg-slate-800/50 transition-all">
                      <div className="w-16 h-16 rounded-xl overflow-hidden bg-slate-900 shrink-0 relative flex items-center justify-center border border-white/5">
                          {h.thumb ? (
                             <img src={`data:image/jpeg;base64,${h.thumb}`} className="w-full h-full object-cover" alt="Thumb" loading="lazy" />
                          ) : (
                             <span className="material-symbols-outlined text-slate-700 text-3xl">image</span>
                          )}
                      </div>
                      <div className="flex-1">
                          <p className="text-xs text-slate-400 mb-1">{h.date}</p>
                          <div className="flex flex-wrap gap-1 mb-1">
                              {h.classes.map((c: string, j: number) => (
                                <span key={j} className="text-[9px] font-bold bg-sky-500/20 text-sky-400 px-2 py-0.5 rounded-full capitalize">{c.replace("_", " ")}</span>
                              ))}
                          </div>
                          <p className="text-sm font-bold"><span className="text-orange-500">🔥 {h.kcal?.toFixed(0) || 0} kcal</span> | ⚖️ {h.total_gram?.toFixed(0) || '?'} g</p>
                      </div>
                      <span className="material-symbols-outlined text-slate-500">chevron_right</span>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* INSIGHT SECTION */}
        {activeSection === "insight" && (
          <div className="animate-fade-in section-container w-full">
            <div className="flex items-center gap-3 mb-8 pt-4">
              <div className="w-2 h-8 bg-emerald-500 rounded-full"></div>
              <h2 className="text-3xl md:text-4xl font-black font-headline text-white">Insight Data</h2>
            </div>
            {(() => {
                const totalKcal = historyList.reduce((acc, h) => acc + (h.kcal || 0), 0);
                const avgKcal = historyList.length ? (totalKcal / historyList.length).toFixed(0) : 0;
                
                return (
                   <div className="space-y-6">
                        <div className="grid grid-cols-2 gap-4">
                           <div className="glass-card p-6 rounded-3xl text-center border-t border-emerald-500/10 group hover:border-emerald-500/30 transition-all">
                             <p className="text-[10px] uppercase tracking-widest text-slate-400 font-bold mb-2">Rata-rata Kalori</p>
                             <p className="text-3xl font-black font-headline text-white">{avgKcal}</p>
                           </div>
                           <div className="glass-card p-6 rounded-3xl text-center border-t border-emerald-500/10 group hover:border-emerald-500/30 transition-all">
                             <p className="text-[10px] uppercase tracking-widest text-slate-400 font-bold mb-2">Total Rekaman</p>
                             <p className="text-3xl font-black font-headline text-white">{historyList.length}</p>
                           </div>
                        </div>

                        <div className="glass-card p-6 rounded-3xl w-full">
                           <p className="text-xs font-bold font-headline uppercase tracking-widest text-emerald-400 mb-6 pl-1">Tren Asupan Terakhir</p>
                           <div className="flex items-end gap-2 justify-between h-40 pt-4">
                              {historyList.slice(0, 7).reverse().map((h, i, arr) => {
                                  const max = Math.max(...arr.map(a => a.kcal || 1));
                                  const pct = Math.max(10, ((h.kcal || 0) / max) * 100);
                                  return (
                                      <div key={i} className="flex flex-col items-center gap-2 flex-1 group">
                                          <div className="w-full bg-slate-800 rounded-t-lg relative overflow-hidden flex flex-col justify-end" style={{height: '100%'}}>
                                              <div className="w-full bg-gradient-to-t from-emerald-600 to-emerald-400 rounded-t-md group-hover:brightness-125 transition-all" style={{height: `${pct}%`}}></div>
                                          </div>
                                          <span className="text-[8px] text-slate-500 font-medium whitespace-nowrap overflow-hidden text-ellipsis w-full text-center">{h.date.split(' ')[0].substring(0, 5).replace('/', '-')}</span>
                                      </div>
                                  )
                              })}
                           </div>
                           {historyList.length === 0 && <p className="text-center text-sm text-slate-500 py-10">Belum ada data cukup untuk grafik.</p>}
                        </div>
                        
                        <div className="glass-card p-6 rounded-3xl bg-emerald-950/20 border-l-4 border-emerald-500">
                          <h4 className="font-bold text-emerald-400 mb-2">Rekomendasi Pintar</h4>
                          <p className="text-sm text-slate-300 leading-relaxed">
                             {historyList.length > 0 
                               ? (Number(avgKcal) > 700 ? "Rata-rata kalori per porsi Anda cukup tinggi. Pertimbangkan untuk memperbanyak porsi sayur dan buah pada makanan berikutnya." : "Asupan kalori Anda terpantau wajar. Pastikan keseimbangan gizi (Protein, Karbohidrat, Lemak) tetap terjaga dengan variasi lauk pauk.")
                               : "Mulai pindai makanan Anda secara rutin agar Coach nutrisi AI bisa memberikan rekomendasi akurat dikesempatan berikutnya!"}
                          </p>
                        </div>
                   </div>
                )
            })()}
          </div>
        )}

        {/* PROFILE SECTION */}
        {activeSection === "settings" && (
          <div className="animate-fade-in section-container w-full">
            <div className="flex items-center gap-3 mb-8 pt-4">
                <div className="w-2 h-8 bg-slate-400 rounded-full"></div>
                <h2 className="text-3xl md:text-4xl font-black font-headline text-white">Profil Akun</h2>
            </div>
            
            <div className="glass-card p-6 rounded-3xl flex items-center gap-5 border border-white/5 bg-slate-900/80 mb-6">
                <div className="w-16 h-16 rounded-full p-0.5 bg-gradient-to-tr from-sky-400 to-indigo-500 shrink-0 shadow-lg shadow-sky-500/20 hover:scale-105 transition-transform duration-300 cursor-pointer">
                    <div className="w-full h-full rounded-full overflow-hidden bg-slate-950">
                        <img alt="User avatar" src="https://ui-avatars.com/api/?name=User&background=020617&color=38bdf8&bold=true" className="w-full h-full object-cover" />
                    </div>
                </div>
                <div className="flex-1">
                    <h3 className="text-xl font-black font-headline text-white">Akun Tamu</h3>
                    <p className="text-[10px] font-bold font-headline text-emerald-400 mt-1 uppercase tracking-widest pl-0.5">Free Tier Plan</p>
                </div>
                <button onClick={() => showToast("Google Login segera hadir!")} className="w-10 h-10 rounded-full bg-white/5 flex items-center justify-center hover:bg-white/10 transition-colors">
                    <span className="material-symbols-outlined text-slate-400">login</span>
                </button>
            </div>
            
            <div className="glass-card p-6 lg:p-8 rounded-[2rem] space-y-6">
                <h4 className="text-sm font-bold font-headline uppercase tracking-widest text-slate-300 pb-2 border-b border-white/5">Konfigurasi AI Engine</h4>
                <div className="space-y-2">
                    <label className="block text-xs font-bold font-headline uppercase tracking-widest text-sky-400 pl-1">Engine Deteksi AI</label>
                    <select value={settings.aiMode} onChange={e => setSettings({...settings, aiMode: e.target.value})} className="w-full bg-slate-900/50 border border-white/10 rounded-xl p-4 text-white font-medium focus:outline-none focus:border-sky-500 transition-colors appearance-none">
                        <option value="llm_primary">✨ Ultra (YOLO + LLM Reclassify) — Rekomendasi</option>
                        <option value="llm_verify">⚡ Standard (YOLO + LLM Verify)</option>
                        <option value="yolo_only">🔩 Cepat (YOLO Only)</option>
                    </select>
                </div>
                <div className="space-y-2">
                    <label className="block text-xs font-bold font-headline uppercase tracking-widest text-sky-400 pl-1">Model Gemini</label>
                    <select value={settings.llmModel} onChange={e => setSettings({...settings, llmModel: e.target.value})} className="w-full bg-slate-900/50 border border-white/10 rounded-xl p-4 text-white font-medium focus:outline-none focus:border-sky-500 transition-colors appearance-none">
                        <option value="gemini-2.5-flash">Gemini 2.5 Flash — Cepat & Akurat (Rekomendasi)</option>
                        <option value="gemini-2.5-pro">Gemini 2.5 Pro — Terbaik (Limit 2x/Menit)</option>
                        <option value="gemini-2.0-flash">Gemini 2.0 Flash — Ekstra Cepat</option>
                        <option value="gemini-2.0-flash-lite">Gemini 2.0 Flash Lite — Paling Ringan</option>
                    </select>
                </div>
                <div className="space-y-2">
                    <label className="block text-xs font-bold font-headline uppercase tracking-widest text-slate-400 pl-1">Gemini API Key</label>
                    <input type="password" value={settings.apiKey} onChange={e => setSettings({...settings, apiKey: e.target.value})} className="w-full bg-slate-900/50 border border-white/10 rounded-xl p-4 text-white font-medium focus:outline-none focus:border-sky-500 transition-colors placeholder:text-slate-600" placeholder="AIza..." />
                    <p className="text-[10px] text-slate-500 pl-1">Dapatkan gratis di <a href="https://aistudio.google.com/app/apikey" target="_blank" className="text-sky-400 hover:underline">aistudio.google.com</a></p>
                </div>
                
                <button onClick={saveSettings} className="btn-gradient text-white font-bold font-headline text-lg px-6 py-4 rounded-xl w-full mt-6 shadow-xl shadow-indigo-500/20 hover:scale-[1.02] transition-transform">
                    Simpan Konfigurasi
                </button>
            </div>
          </div>
        )}
      </main>

      {/* BOTTOM NAV BAR */}
      <div className="fixed bottom-6 left-0 w-full z-50 flex justify-center px-4 pointer-events-none">
        <nav className="bg-slate-900/80 backdrop-blur-2xl w-full max-w-sm rounded-[2rem] px-2 py-3 flex justify-between items-center border border-white/10 shadow-[0_20px_40px_rgba(0,0,0,0.5)] pointer-events-auto">
            <div className={`flex-1 flex flex-col items-center justify-center transition-all duration-300 group cursor-pointer ${activeSection === 'analyze' ? 'text-sky-400' : 'text-slate-400 hover:text-white'}`} onClick={() => setActiveSection('analyze')}>
                <span className="material-symbols-outlined text-2xl group-hover:-translate-y-1 transition-transform" style={{ fontVariationSettings: activeSection==='analyze' ? "'FILL' 1" : "'FILL' 0" }}>dashboard</span>
                <span className="font-headline text-[9px] font-bold uppercase tracking-widest mt-1">Beranda</span>
            </div>
            
            <div className={`flex-1 flex flex-col items-center justify-center transition-all duration-300 cursor-pointer group ${activeSection === 'history' ? 'text-sky-400' : 'text-slate-400 hover:text-white'}`} onClick={() => setActiveSection('history')}>
                <span className="material-symbols-outlined text-2xl group-hover:-translate-y-1 transition-transform" style={{ fontVariationSettings: activeSection==='history' ? "'FILL' 1" : "'FILL' 0" }}>history</span>
                <span className="font-headline text-[9px] font-bold uppercase tracking-widest mt-1">Riwayat</span>
            </div>
            
            <div className="flex-1 flex justify-center -mt-10">
                <button onClick={() => { setActiveSection('analyze'); fileInputRef.current?.click(); }} className="w-16 h-16 rounded-full bg-gradient-to-br from-sky-400 to-indigo-500 flex items-center justify-center text-white shadow-[0_8px_30px_rgba(56,189,248,0.5)] border-[6px] border-[#060c21] hover:scale-110 active:scale-95 transition-all duration-300 relative group">
                    <div className="absolute inset-0 rounded-full bg-white/20 blur-md opacity-0 group-hover:opacity-100 transition-opacity"></div>
                    <span className="material-symbols-outlined text-3xl">add_a_photo</span>
                </button>
            </div>
            
            <div className={`flex-1 flex flex-col items-center justify-center transition-all duration-300 cursor-pointer group ${activeSection === 'insight' ? 'text-emerald-400' : 'text-slate-400 hover:text-white'}`} onClick={() => setActiveSection('insight')}>
                <span className="material-symbols-outlined text-2xl group-hover:-translate-y-1 transition-transform" style={{ fontVariationSettings: activeSection==='insight' ? "'FILL' 1" : "'FILL' 0" }}>monitoring</span>
                <span className="font-headline text-[9px] font-bold uppercase tracking-widest mt-1">Insight</span>
            </div>
            
            <div className={`flex-1 flex flex-col items-center justify-center transition-all duration-300 cursor-pointer group ${activeSection === 'settings' ? 'text-sky-400' : 'text-slate-400 hover:text-white'}`} onClick={() => setActiveSection('settings')}>
                <span className="material-symbols-outlined text-2xl group-hover:-translate-y-1 transition-transform" style={{ fontVariationSettings: activeSection==='settings' ? "'FILL' 1" : "'FILL' 0" }}>person</span>
                <span className="font-headline text-[9px] font-bold uppercase tracking-widest mt-1">Profil</span>
            </div>
        </nav>
      </div>

      {/* TOAST */}
      <div className={`fixed top-24 left-1/2 -translate-x-1/2 bg-slate-900/90 backdrop-blur-xl border border-white/10 text-white px-6 py-4 rounded-2xl font-body font-medium shadow-[0_10px_40px_rgba(0,0,0,0.5)] transition-all duration-300 z-[100] pointer-events-none flex items-center gap-3 ${toastMsg.show ? "opacity-100 translate-y-0" : "opacity-0 translate-y-[-20px]"}`}>
          <div className="w-2 h-2 rounded-full bg-sky-400 animate-pulse"></div>
          <span>{toastMsg.msg}</span>
      </div>

      <style dangerouslySetInnerHTML={{__html: `
        .animate-fade-in { animation: fadeIn 0.5s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
      `}} />
    </>
  );
}
