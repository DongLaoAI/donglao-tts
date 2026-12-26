"use strict";
// DongLao-TTS web UI. Talks to the local server only: /api/info, /api/library, /api/voices, /api/tts, /api/phonemize, /api/system.
const I = {
  vi: {
    rename: "Đổi tên", renameVoice: "Đổi tên giọng đã lưu", newName: "Tên giọng mới",
    nameRule: "Dùng tối đa 64 ký tự gồm chữ, số, khoảng trắng, dấu chấm, gạch ngang hoặc gạch dưới.",
    nameTaken: "Tên này đã có trong thư viện. Hãy chọn tên khác.",
    voiceGone: "Giọng này không còn trong thư viện.", renamed: "Đã đổi tên giọng",
    general: "Chung",
    system: "Hệ thống",
    r_trung: "Miền Trung",
    lexScope: "Từ điển được dùng chung trên máy chủ này.",
    systemHint: "Theo dõi mô hình và tài nguyên máy chủ.",
    histSearch: "Tìm nội dung, giọng đọc hoặc mô hình…",
    lexSearch: "Tìm từ hoặc cách đọc…",
    sort: "Sắp xếp",
    newest: "Mới nhất",
    oldest: "Cũ nhất",
    loadMore: "Xem thêm bản ghi",
    reading: "Cách đọc",
    importFile: "Nhập JSON",
    previous: "Trang trước",
    next: "Trang sau",
    discard: "Hoàn tác",
    discardAsk: "Bỏ toàn bộ thay đổi chưa lưu?",
    mergeTitle: "Nhập lexicon.json",
    replaceWords: "Dùng cách đọc trong tệp cho các từ trùng",
    cancel: "Hủy",
    merge: "Gộp vào bản nháp",
    draft: "Có thay đổi chưa lưu.",
    retry: "Thử lại",
    emptyLex: "Chưa có từ nào. Thêm từ hoặc nhập lexicon.json.",
    noResults: "Không tìm thấy kết quả.",
    tooMany: "Từ điển chỉ chứa tối đa 5.000 từ.",
    badFile: "Cần tệp JSON dạng {\"zalo\": \"da lô\"} với từ và cách đọc là chuỗi văn bản.",
    duplicate: "Từ bị trùng",
    unchanged: "Đã giữ nguyên từ điển.",
    removeAudio: "Xóa bản ghi này?",
    localHist: "Âm thanh chỉ phát lại được trong phiên này.",
    mergeInfo: (file, added, conflicts) => `${file} · ${added} từ mới, ${conflicts} từ trùng. Từ cũ được giữ nguyên nếu bạn không chọn ghi đè.`,
    merged: n => `Đã gộp ${n} từ. Bấm “Lưu từ điển” để áp dụng.`,
    tone: "Giọng đọc", pauses: "Khoảng nghỉ", reset: "Đặt lại thông số của nhóm này",
    online: "Đã kết nối", offline: "Mất kết nối", checking: "Đang kết nối…", unknown: "Chưa rõ thiết bị",
    not_downloaded: "Lần đầu tạo giọng sẽ tải mô hình về máy chủ.",
    unloaded: "Lần đầu tạo giọng sẽ nạp mô hình vào bộ nhớ.",
    preparing: "Đang chuẩn bị mô hình…", downloading: "Đang tải mô hình về máy chủ…",
    loading: "Đang nạp mô hình vào bộ nhớ…", readyModel: "Mô hình sẵn sàng",
    error: "Không nạp được mô hình. Bấm tạo giọng để thử lại.",
    generating: "Đang tạo giọng nói…", unavailable: "Không lấy được trạng thái mô hình.",
    planned: "Thiết bị dự kiến",
    speakPh: "Đọc phoneme", done: "Xong", preview: "Nghe thử", theme: "Đổi giao diện", play: "Phát / Tạm dừng", mute: "Bật / Tắt tiếng", actions: "Thao tác khác", chars: "ký tự", local: "Máy cục bộ", nav_tts: "Tạo giọng nói", nav_clone: "Nhân bản giọng", nav_manage: "Quản lý giọng", nav_history: "Lịch sử", nav_settings: "Cài đặt",
    sub: "Chuyển văn bản tiếng Việt và tiếng Anh thành giọng nói tự nhiên, chạy trên máy của bạn", key: "API key",
    t_text: "Nội dung", open: "Mở tệp", paste: "Dán", clear: "Xoá", examples: "Ví dụ",
    ex_vi: "Tiếng Việt", ex_en: "Tiếng Anh", ex_mix: "Trộn Việt - Anh", ex_num: "Số, ngày, đơn vị",
    textph: "Nhập nội dung cần đọc…",
    setup: "Thiết lập giọng", m_library: "Thư viện", m_upload: "Tải lên", m_mic: "Ghi âm", adv_hint: "nhiệt độ, seed, sửa phoneme", rempty: "Chưa có âm thanh", save_hint: "Lưu lại để dùng lần sau:", filters: "Bộ lọc", fullscreen: "Toàn màn hình", upload_go: "giọng tải lên", mic_go: "giọng ghi âm",
    voice_label: "Giọng đang chọn:", drop: "Kéo thả tệp âm thanh vào đây", or: "hoặc", browse: "chọn tệp",
    uphint: "wav / flac / ogg, giọng nói sạch 3–10 giây, ít tạp âm. Chỉ 5 giây đầu được dùng.",
    rec: "Bắt đầu ghi", stop: "Dừng", recording: "Đang ghi… ", michint: "Đọc tự nhiên 5–10 giây ở nơi yên tĩnh. Trình duyệt cần quyền micro (localhost hoặc HTTPS).",
    vnameph: "Tên giọng", save: "Lưu",
    language: "Ngôn ngữ", lang_auto: "Tự động", lang_vi: "Tiếng Việt", lang_en: "English",
    gender: "Giới tính", region: "Vùng miền", age: "Ngôn ngữ", model: "Mô hình", all: "Tất cả", female: "Nữ", male: "Nam",
    r_: "Chưa gán", r_bac: "Miền Bắc", r_nam: "Miền Nam",
    lex_title: "Từ điển phát âm", lex_help: "Sửa cách đọc một từ: thay bằng chữ khác (zalo → da lô) hoặc đặt phoneme giữa hai dấu / (OTP → /ˈoʊ tˈiː pˈiː/). Áp dụng cho mọi lần tạo tiếp theo, không phân biệt hoa thường.", lex_add: "+ Thêm từ", lex_save: "Lưu từ điển", lex_word: "Từ", lex_read: "Đọc là (chữ hoặc /phoneme/)", lex_saved: "Đã lưu từ điển", lex_file: "File", lex_incomplete: "Mỗi dòng cần cả từ và cách đọc", adv: "Nâng cao", pause_s: "Nghỉ sau câu", pause_p: "Nghỉ sau đoạn", delhist: "Xoá", confirmclear: "Xoá toàn bộ lịch sử và các audio đã lưu trên máy chủ?", speed: "Tốc độ", pitch: "Cao độ", volume: "Âm lượng", format: "Định dạng", samplerate: "Tần số lấy mẫu", srnote: "24 kHz là đầu ra gốc của mô hình. 48 kHz: mở rộng băng thông bằng DongLao-AudioSR (cần cài donglaotts[sr]; lần đầu tải mô hình ~53 MB).", srmissing: "Chưa cài gói cho 48 kHz: pip install \"donglaotts[sr]\"",
    fxnote: "Tốc độ, cao độ và âm lượng được xử lý trên âm thanh sau khi mô hình tạo xong; thay đổi lớn sẽ nghe kém tự nhiên.",
    temp: "Nhiệt độ", maxs: "Tối đa (giây)", showph: "Xem phoneme",
    phhint: "Nếu một từ đọc sai: xem phoneme, sửa trực tiếp, rồi bật “Đọc nguyên chuỗi phoneme”.", usephon: "Đọc nguyên chuỗi phoneme này thay cho văn bản",
    go: "Tạo giọng nói", working: "Đang tạo…", result: "Kết quả", done_in: s => `Hoàn thành trong ${s}s`, download: "Tải xuống",
    copytext: "Sao chép văn bản", again: "Tạo lại (seed khác)", openhist: "Mở lịch sử", copied: "Đã sao chép",
    recommended: "Đề xuất",
    student: "Student — Nhanh", teacher: "Teacher — Chất lượng cao",
    needvoice: "Chọn giọng trong thư viện, hoặc tải lên / ghi âm một giọng.", needclip: "Tải lên hoặc ghi âm một đoạn giọng trước.", needtext: "Nhập văn bản.", needname: "Nhập tên cho giọng.",
    noeos: "Lưu ý: mô hình không tự kết thúc câu (đã chạm giới hạn thời gian). Thử rút ngắn hoặc sửa văn bản.",
    saved: "Đã lưu giọng vào thư viện", delconfirm: "Xoá giọng này?",
    choose: "Chọn giọng nói", searchph: "Tìm giọng theo tên…", fav: "Yêu thích", recentv: "Gần dùng", only_cloned: "Chỉ giọng đã lưu (clone)",
    more: n => `Xem thêm (${n})`, less: "Thu gọn", nomatch: "Không có giọng phù hợp.", nofav: "Bấm ☆ để thêm giọng yêu thích.", norecentv: "Chưa dùng giọng nào.",
    default: "Mặc định", clone: "Clone", cloned_meta: "Giọng đã lưu", setdefault: "Đặt mặc định", use: "Dùng", delete: "Xoá",
    manage_sub: "Nghe thử, đặt giọng mặc định và gán vùng miền cho giọng có sẵn.", my_voices: "Giọng đã lưu", tab_presets: "Giọng có sẵn",
    region_hint: "Nghe rồi gán vùng miền; nhãn được lưu trên máy chủ này.",
    novoice: "Chưa có giọng nào được lưu. Dùng “Clone giọng” để tải lên hoặc ghi âm 3–10 giây, rồi lưu lại.",
    hist_sub: "Mỗi lần tạo được lưu trên máy chủ (cả âm thanh), nghe lại hoặc tải về bất cứ lúc nào.", clearhist: "Xoá lịch sử", nohist: "Chưa có lần tạo nào.", regen: "Dùng văn bản", noaudio: "chỉ còn văn bản",
    set_sub: "Lưu trong trình duyệt này.", keyhint: "Chỉ cần khi server chạy với --api-key.", defvoice: "Giọng mặc định", savesettings: "Lưu cấu hình", ready: "Đã lưu cấu hình",
    sysinfo: "Thông tin hệ thống", s_status: "Trạng thái", s_run: "Đang chạy", s_busy: "Đang tạo", s_model: "Mô hình đã nạp", s_device: "Thiết bị",
    s_vram: "Bộ nhớ GPU", s_cpu: "CPU", s_ram: "RAM", s_notloaded: "chưa nạp (nạp ở lần tạo đầu)", s_version: "Phiên bản", s_max: "Giới hạn ký tự", s_auth: "API key", yes: "Bật", no: "Tắt",
  },
  en: {
    rename: "Rename", renameVoice: "Rename saved voice", newName: "New voice name",
    nameRule: "Use up to 64 letters, numbers, spaces, periods, hyphens or underscores.",
    nameTaken: "A saved voice already uses that name. Choose another.",
    voiceGone: "This voice is no longer in your library.", renamed: "Voice renamed",
    general: "General",
    system: "System",
    r_trung: "Central",
    lexScope: "This dictionary applies to everyone on this server.",
    systemHint: "Monitor models and server resources.",
    histSearch: "Search text, voice or model…",
    lexSearch: "Search words or pronunciations…",
    sort: "Sort",
    newest: "Newest first",
    oldest: "Oldest first",
    loadMore: "Load more recordings",
    reading: "Pronunciation",
    importFile: "Import JSON",
    previous: "Previous page",
    next: "Next page",
    discard: "Discard changes",
    discardAsk: "Discard all unsaved changes?",
    mergeTitle: "Import lexicon.json",
    replaceWords: "Use the file’s pronunciation for matching words",
    cancel: "Cancel",
    merge: "Merge into draft",
    draft: "Unsaved changes.",
    retry: "Retry",
    emptyLex: "Add a word or import lexicon.json to get started.",
    noResults: "No matches found.",
    tooMany: "The dictionary supports up to 5,000 words.",
    badFile: "Use a JSON object such as {\"zalo\": \"da lô\"} with text keys and values.",
    duplicate: "Duplicate word",
    unchanged: "Dictionary unchanged.",
    removeAudio: "Delete this recording?",
    localHist: "Audio is available for this session only.",
    mergeInfo: (file, added, conflicts) => `${file} · ${added} new, ${conflicts} matching. Existing words are kept unless you choose to overwrite them.`,
    merged: n => `Merged ${n} entries. Save the dictionary to apply changes.`,
    tone: "Voice", pauses: "Pauses", reset: "Reset this group",
    online: "Connected", offline: "Disconnected", checking: "Connecting…", unknown: "Device unknown",
    not_downloaded: "The server will download the model on first use.",
    unloaded: "The model will load into memory on first use.",
    preparing: "Preparing model…", downloading: "Downloading model to server…",
    loading: "Loading model into memory…", readyModel: "Model ready",
    error: "Model failed to load. Generate again to retry.",
    generating: "Generating speech…", unavailable: "Model status unavailable.",
    planned: "Expected device",
    speakPh: "Speak phonemes", done: "Done", preview: "Preview", theme: "Toggle theme", play: "Play / Pause", mute: "Mute / Unmute", actions: "More actions", chars: "characters", local: "Local server", nav_tts: "Text to Speech", nav_clone: "Voice cloning", nav_manage: "Manage voices", nav_history: "History", nav_settings: "Settings",
    sub: "Natural Vietnamese and English speech, running on your own machine", key: "API key",
    t_text: "Script", open: "Open file", paste: "Paste", clear: "Clear", examples: "Examples",
    ex_vi: "Vietnamese", ex_en: "English", ex_mix: "Vietnamese + English", ex_num: "Numbers, dates, units",
    textph: "Type what to say…",
    setup: "Voice settings", m_library: "Library", m_upload: "Upload", m_mic: "Record", adv_hint: "temperature, seed, fix phonemes", rempty: "No audio yet", save_hint: "Save it for next time:", filters: "Filters", fullscreen: "Fullscreen", upload_go: "uploaded voice", mic_go: "recorded voice",
    voice_label: "Selected voice:", drop: "Drop an audio file here", or: "or", browse: "browse",
    uphint: "wav / flac / ogg, clean speech of 3–10 s, little noise. Only the first 5 s are used.",
    rec: "Start recording", stop: "Stop", recording: "Recording… ", michint: "Speak naturally for 5–10 s somewhere quiet. Needs microphone permission (localhost or HTTPS).",
    vnameph: "Voice name", save: "Save",
    language: "Language", lang_auto: "Auto", lang_vi: "Vietnamese", lang_en: "English",
    gender: "Gender", region: "Region", age: "Language", model: "Model", all: "All", female: "Female", male: "Male",
    r_: "Not set", r_bac: "Northern", r_nam: "Southern",
    lex_title: "Pronunciation dictionary", lex_help: "Fix how a word is read: replace it with other text (zalo → da lô) or give phonemes between slashes (OTP → /ˈoʊ tˈiː pˈiː/). Applies to every following generation, case-insensitive.", lex_add: "+ Add word", lex_save: "Save dictionary", lex_word: "Word", lex_read: "Read as (text or /phonemes/)", lex_saved: "Dictionary saved", lex_file: "File", lex_incomplete: "Every row needs both the word and how to read it", adv: "Advanced", pause_s: "Pause after sentence", pause_p: "Pause after paragraph", delhist: "Delete", confirmclear: "Delete the whole history and the audio saved on the server?", speed: "Speed", pitch: "Pitch", volume: "Volume", format: "Format", samplerate: "Sample rate", srnote: "24 kHz is the model's own output. 48 kHz: bandwidth extension with DongLao-AudioSR (needs donglaotts[sr]; the model, about 53 MB, is downloaded on first use).", srmissing: "The 48 kHz extra is not installed: pip install \"donglaotts[sr]\"",
    fxnote: "Speed, pitch and volume are applied to the audio after the model has generated it; large changes sound less natural.",
    temp: "Temperature", maxs: "Max seconds", showph: "Show phonemes",
    phhint: "If a word is read wrongly: show the phonemes, edit them, then switch on “Speak these phonemes”.", usephon: "Speak these phonemes as they are, instead of the text",
    go: "Generate speech", working: "Generating…", result: "Result", done_in: s => `Done in ${s}s`, download: "Download",
    copytext: "Copy text", again: "Generate again (new seed)", openhist: "Open history", copied: "Copied",
    recommended: "Recommended",
    student: "Student — fast (6 layers)", teacher: "Teacher — best (24 layers)",
    needvoice: "Pick a voice from the library, or upload / record one.", needclip: "Upload or record a voice clip first.", needtext: "Enter some text.", needname: "Enter a name for the voice.",
    noeos: "Note: the model did not end the sentence by itself (hit the time limit). Try shorter or corrected text.",
    saved: "Voice saved to the library", delconfirm: "Delete this voice?",
    choose: "Choose a voice", searchph: "Search voices by name…", fav: "Favourites", recentv: "Recent", only_cloned: "Saved voices only",
    more: n => `Show more (${n})`, less: "Show less", nomatch: "No voice matches.", nofav: "Press ☆ to add a favourite.", norecentv: "No voice used yet.",
    default: "Default", clone: "Clone", cloned_meta: "Saved voice", setdefault: "Make default", use: "Use", delete: "Delete",
    manage_sub: "Saved voices, the default voice and the region labels of the built-in voices.", my_voices: "Saved voices", tab_presets: "Built-in voices",
    region_hint: "Listen, then set the region; labels are stored on this server.",
    novoice: "No saved voices yet. In Text to Speech, upload or record 3–10 s, then save it.",
    hist_sub: "Every generation is kept on the server (audio included): replay or download it any time.", clearhist: "Clear history", nohist: "Nothing generated yet.", regen: "Use text", noaudio: "text only",
    set_sub: "Stored in this browser.", keyhint: "Only needed when the server runs with --api-key.", defvoice: "Default voice", savesettings: "Save settings", ready: "Settings saved",
    sysinfo: "System", s_status: "Status", s_run: "Running", s_busy: "Generating", s_model: "Loaded models", s_device: "Device",
    s_vram: "GPU memory", s_cpu: "CPU", s_ram: "RAM", s_notloaded: "not loaded (loads on first use)", s_version: "Version", s_max: "Character limit", s_auth: "API key", yes: "On", no: "Off",
  },
};
const EXAMPLES = {
  ex_vi: "Xin chào các bạn, hôm nay trời đẹp quá, chúng ta cùng đi dạo công viên nhé.",
  ex_en: "Good morning everyone. Let's start the meeting at nine.",
  ex_mix: "Xin chào các bạn, đây là giọng đọc có sẵn. Let's start the meeting at nine.",
  ex_num: "Cuộc hẹn lúc 9 giờ 30 ngày 15/8/2025, quãng đường khoảng 12,5 km.",
};
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const svg = n => `<svg><use href="#i-${n}"/></svg>`;
const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem("dtts_" + k)) ?? d; } catch { return d; } }, set: (k, v) => localStorage.setItem("dtts_" + k, JSON.stringify(v)) };
let lang = store.get("ui_lang", (navigator.language || "vi").startsWith("vi") ? "vi" : "en");
const t = k => I[lang][k] ?? k;
function setupFormats() {
  for (const id of ["fmt", "setfmt"]) for (const o of $("#" + id).options) o.disabled = !(info.formats || ["wav", "flac"]).includes(o.value);
  if ($("#fmt").selectedOptions[0]?.disabled) $("#fmt").value = "wav";
}
function setupSr() {
  for (const id of ["sr", "setsr"]) {
    const sel = $("#" + id); sel.title = t("srnote");
    sel.options[1].disabled = !info.sr48; sel.options[1].title = info.sr48 ? "" : t("srmissing");
  }
  if (!info.sr48) { $("#sr").value = "24000"; $("#setsr").value = "24000"; }
}

let info = null, libDefault = "", presets = [], saved = [], mode = "library", ptab = "all", pending = null, busy = false, lastSys = null, current = null;
let sel = store.get("sel", null), favs = store.get("favs", []), recentV = store.get("recentv", []), defVoice = store.get("defvoice", null);
let history = store.get("hist", []).map(h => ({ ...h, url: null }));  // replaced by the server's saved outputs when it keeps them

// ---------------------------------------------------------------- theme, language, fullscreen
function setTheme(th) { document.documentElement.dataset.theme = th; store.set("theme", th); }
setTheme(store.get("theme", matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("#theme").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$("#fullscreen").onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.().catch(() => {});

function markChoice(button, active) {
  button.classList.toggle("on", active);
  button.setAttribute("aria-pressed", String(active));
}
function applyLang() {
  document.documentElement.lang = lang;
  $$("[data-i]").forEach(e => { const v = t(e.dataset.i); if (typeof v === "string") e.textContent = v; });
  $$("[data-ph]").forEach(e => e.placeholder = t(e.dataset.ph));
  $$("[data-t]").forEach(e => {
    e.title = t(e.dataset.t);
    e.setAttribute("aria-label", e.title);
  });
  for (const r of $$(".sl input[type=range]")) {
    $("#" + r.id + "n").setAttribute("aria-label", t(r.dataset.t));
  }
  $("#go").title = t("go") + " (Ctrl / ⌘ + Enter)";
  syncPhonemes();
  count();
  $$(".lang button").forEach(b => markChoice(b, b.dataset.l === lang));
  $("#text").placeholder = t("textph");
  for (const s of [$("#lang"), $("#setlang")]) [...s.options].forEach(o => o.textContent = t("lang_" + o.value));
  $("#rectxt").textContent = recorder ? t("stop") : t("rec");
  fillExamples(); fillFilters(); if (info) fillVariants();
  renderVoices(); renderPicked(); renderResultMeta(); renderView(); renderRuntime();
}
$$(".lang button").forEach(b => b.onclick = () => { lang = b.dataset.l; store.set("ui_lang", lang); applyLang(); });

// ---------------------------------------------------------------- views
let view = "tts";
let activeModel = null, startedAt = 0, elapsedTimer, pollTimer, pollId = 0, disconnected = false;
function showView(v) {
  if (view !== v) {
    if (recorder?.state === "recording") recorder.stop();
    for (const player of players) player.pause();
  }
  view = v;
  $(".app").classList.toggle("secondary", v !== "tts");
  $("main").scrollTop = 0;
  for (const n of ["tts", "manage", "history", "settings"]) $("#v-" + n).classList.toggle("hidden", n !== view);
  markNav();
  renderView();
}
function markNav() {
  $$(".nav").forEach(b => {
    b.classList.toggle("on", b.dataset.view === view);
    b.setAttribute("aria-current", b.dataset.view === view ? "page" : "false");
  });
}

const sheet = $("#sheet"), picker = $(".picker"), controls = $("#controls");
function openSheet(panel, title) {
  sheet.prepend(panel);
  sheet.setAttribute("aria-label", t(title));
  sheet.showModal();
}
sheet.onclose = () => {
  if (recorder?.state === "recording") recorder.stop();
  prev.pause();
  $("#upprev").pause();
  $("#recprev").pause();
  if (sheet.contains(picker)) $(".dock").before(picker);
  if (sheet.contains(controls)) $("#runtime").before(controls);
};
$("#picked").onclick = () => {
  if (!picker.offsetWidth) openSheet(picker, "choose");
  if (mode === "library") {
    if (!$("#vlist .vc.on") && sel) {
      for (const id of ["#fsearch", "#fgender", "#fregion", "#fage"]) $(id).value = "";
      ptab = "all";
      renderVoices();
    }
    scrollToSel();
  }
  if (mode === "library") $("#fsearch").focus();
  else $(mode === "mic" ? "#rec" : "#drop").focus();
};
$("#adjust").onclick = () => openSheet(controls, "setup");
const dictionary = $("#dictionary"), lexicon = $("#lexsec");
const lexiconHome = lexicon.parentElement;
$("#dict").onclick = () => {
  lexicon.classList.remove("hidden");
  dictionary.prepend(lexicon);
  dictionary.showModal();
  loadLexicon();
};
dictionary.onclose = () => {
  lexiconHome.insertBefore(lexicon, $("#system"));
  lexicon.classList.toggle("hidden", settingsTab !== "lexsec");
};
$(".brand").onclick = e => { e.preventDefault(); showView("tts"); };
const panels = { tone: $("#tone"), pauses: $("#pausesPanel") };
for (const button of $$("[data-panel]")) {
  button.onclick = () => {
    for (const tab of $$("[data-panel]")) {
      const active = tab === button;
      markChoice(tab, active);
      panels[tab.dataset.panel].classList.toggle("hidden", !active);
    }
  };
}
$("#reset").onclick = () => {
  for (const slider of $$(".sliders:not(.hidden) input[type=range]")) {
    slider.value = slider.dataset.def ?? slider.defaultValue;
    slider.oninput();
  }
};
$("#advanced").onclick = () => $("#options").showModal();
for (const dialog of $$("dialog")) {
  dialog.querySelector("[data-close]").onclick = () => dialog.close();
  dialog.addEventListener("close", () => { if (dialog.contains($("#status"))) status(""); });
}
document.addEventListener("keydown", e => {
  if (e.key === "Escape") $$(".menu").forEach(m => m.classList.add("hidden"));
});
function renderView() { if (view === "manage") renderManage(); if (view === "history") renderHistory(); if (view === "settings") renderSettings(); }
$$(".nav").forEach(b => b.onclick = () => showView(b.dataset.view));

// ---------------------------------------------------------------- api
const hdr = () => { const k = $("#key").value || store.get("key", ""); return k ? { Authorization: "Bearer " + k } : {}; };
async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), ...hdr() } });
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = j.detail || j.error || m; } catch {} throw Object.assign(new Error(typeof m === "string" ? m : JSON.stringify(m)), { status: r.status }); }
  return r;
}
let statusTimer;
function status(msg, err = false) {
  const s = $("#status");
  ($("#options:modal") || $("#sheet:modal") || $("#dictionary:modal") || document.body).append(s);
  s.textContent = msg;
  s.className = err ? "err" : "";
  clearTimeout(statusTimer);
  if (msg) statusTimer = setTimeout(() => status(""), err ? 6500 : 3000);
}
const blobUrl = async path => URL.createObjectURL(await (await api(path)).blob());

// ---------------------------------------------------------------- menus
function toggleMenu(btn, menu) { btn.onclick = e => { e.stopPropagation(); const open = menu.classList.contains("hidden"); $$(".menu").forEach(m => m.classList.add("hidden")); menu.classList.toggle("hidden", !open); }; menu.addEventListener("click", e => e.stopPropagation()); }
document.addEventListener("click", () => $$(".menu").forEach(m => m.classList.add("hidden")));
toggleMenu($("#exbtn"), $("#exmenu")); toggleMenu($("#rmore"), $("#rmenu"));
$("#filterbtn").onclick = () => {
  $("#filterbtn").setAttribute("aria-expanded", String(!$("#filters").classList.toggle("hidden")));
};

// ---------------------------------------------------------------- text
const text = $("#text");
function count() { const n = text.value.length, max = info?.max_chars; $("#count").textContent = n.toLocaleString() + (max ? " / " + max.toLocaleString() : "") + " " + t("chars"); $("#count").classList.toggle("over", !!max && n > max); }
function syncPhonemes() {
  const active = $("#usephon").checked && !!$("#phon").value.trim();
  for (const el of [$("#advanced"), $("#adjust")]) el.classList.toggle("active", active);
  $("#gotxt").textContent = t(busy ? "working" : active ? "speakPh" : "go");
}
function resetPhonemes() {
  $("#usephon").checked = false;
  $("#phbox").classList.add("hidden");
  syncPhonemes();
}
$("#usephon").onchange = $("#phon").oninput = syncPhonemes;
text.oninput = () => { count(); resetPhonemes(); store.set("text", text.value); };
$("#clear").onclick = () => { text.value = ""; text.oninput(); text.focus(); };
$("#paste").onclick = async () => { try { text.value = await navigator.clipboard.readText(); text.oninput(); } catch (e) { status(e.message, true); } };
$("#loadfile").onclick = () => $("#txtfile").click();
$("#txtfile").onchange = async e => { const f = e.target.files[0]; if (f) { text.value = await f.text(); text.oninput(); } e.target.value = ""; };
function fillExamples() {
  const m = $("#exmenu"); m.innerHTML = "";
  for (const k of Object.keys(EXAMPLES)) { const b = document.createElement("button"); b.textContent = t(k); b.onclick = () => { text.value = EXAMPLES[k]; text.oninput(); m.classList.add("hidden"); }; m.append(b); }
}

// ---------------------------------------------------------------- models, sliders
const modelLabel = id => info?.models[id]?.label || id;
function fillVariants() {
  for (const s of [$("#variant"), $("#setvariant")]) {
    const cur = s.value || store.get("variant", info.default_variant); s.innerHTML = "";
    for (const [v, m] of Object.entries(info.models)) if (m.enabled) s.add(new Option((m.label || t(v)) + (m.recommended ? " ★ " + t("recommended") : ""), v));
    s.value = [...s.options].some(o => o.value === cur) ? cur : info.default_variant;
    s.title = modelLabel(s.value);
  }
  syncDefaults();
}
function syncDefaults() { $("#variant").title = modelLabel($("#variant").value); renderRuntime(); const m = info?.models[$("#variant").value]; if (m) { $("#temp").placeholder = m.temperature; $("#cfg").placeholder = m.cfg ?? "—"; } }
$("#variant").onchange = () => { syncDefaults(); store.set("variant", $("#variant").value); prepareModel($("#variant").value); };
$("#lang").onchange = () => { resetPhonemes(); store.set("lang", $("#lang").value); };
$("#fmt").onchange = () => store.set("fmt", $("#fmt").value);
$("#sr").onchange = () => store.set("sr", $("#sr").value);
// slider + number box: drag the slider or type a value (the box accepts any value the API accepts, the slider shows the nearest step)
const SL = { speed: ["×", 2, 0.5, 2], pitch: ["st", 1, -12, 12], volume: ["%", 0, 0, 200], pauses: ["ms", 0, 0, 5000], pausep: ["ms", 0, 0, 5000] };
const sval = id => { const v = parseFloat($("#" + id + "n").value); return Number.isFinite(v) ? v : +$("#" + id).value; };
for (const [id, [unit, dec, lo, hi]] of Object.entries(SL)) {
  const r = $("#" + id), n = $("#" + id + "n");
  if (!r || !n) continue; // an old cached page: do not let one missing box stop the whole script
  const fill = () => r.style.setProperty("--p", Math.min(100, Math.max(0, ((r.value - r.min) / (r.max - r.min)) * 100)) + "%");
  n.min = lo; n.max = hi; n.step = r.step; $("#" + id + "u").textContent = unit;
  const upd = () => { n.value = (+r.value).toFixed(dec); fill(); };
  r.oninput = upd;
  n.oninput = () => { const v = parseFloat(n.value); if (Number.isFinite(v)) { r.value = Math.min(+r.max, Math.max(+r.min, v)); fill(); } };
  n.onchange = () => { let v = parseFloat(n.value); if (!Number.isFinite(v)) v = +r.value; v = Math.min(hi, Math.max(lo, v)); n.value = v.toFixed(dec); r.value = Math.min(+r.max, Math.max(+r.min, v)); fill(); };
  n.onkeydown = e => { if (e.key === "Enter") n.blur(); };
  r.ondblclick = () => { r.value = r.dataset.def ?? r.defaultValue; upd(); };
  upd();
}

// ---------------------------------------------------------------- mode (library / upload / mic)
const clips = {};
function setMode(m) {
  if (mode === "mic" && m !== mode && recorder?.state === "recording") recorder.stop();
  if (mode !== m) {
    prev.pause();
    $("#upprev").pause();
    $("#recprev").pause();
  }
  if (pending) pending.label = $("#vname").value;
  mode = m;
  pending = clips[m] || null;
  $("#vname").value = pending?.label ?? "";
  $$(".modes button").forEach(b => markChoice(b, b.dataset.mode === m));
  for (const n of ["library", "upload", "mic"]) $("#p-" + n).classList.toggle("hidden", n !== m);
  $("#saverow").classList.toggle("hidden", m === "library" || !pending);
  if (view === "tts") markNav();
  renderPicked();
}
$$(".modes button").forEach(b => b.onclick = () => setMode(b.dataset.mode));

// ---------------------------------------------------------------- voice library (built-in + saved)
const regionOf = p => p.region ? t("r_" + p.region) : "";
function voiceItems() {
  const a = saved.map(n => ({ key: "saved:" + n, name: n, kind: "saved", meta: t("cloned_meta") }));
  const b = presets.map(p => ({ key: "preset:" + p.id, id: p.id, name: p.name, kind: "preset", gender: p.gender, lang: p.lang, region: p.region || "",
    meta: [p.gender === "female" ? t("female") : t("male"), t("lang_" + p.lang), regionOf(p)].filter(Boolean).join(" · ") }));
  b.sort((x, y) => (y.id === libDefault) - (x.id === libDefault));  // the default voice first, the rest in the order of the library
  return [...a, ...b];  // the user's own voices first
}
const findVoice = key => voiceItems().find(v => v.key === key);
function fillFilters() {
  const g = $("#fgender"), r = $("#fregion"), a = $("#fage"), keep = [g.value, r.value, a.value];
  g.innerHTML = ""; [["", t("gender")], ["female", t("female")], ["male", t("male")]].forEach(([v, l]) => g.add(new Option(l, v)));
  r.innerHTML = ""; [["", t("region")], ["bac", t("r_bac")], ["trung", t("r_trung")], ["nam", t("r_nam")], ["none", t("r_")]].forEach(([v, l]) => r.add(new Option(l, v)));
  a.innerHTML = ""; [["", t("age")], ["vi", t("lang_vi")], ["en", t("lang_en")]].forEach(([v, l]) => a.add(new Option(l, v)));
  g.value = keep[0] || ""; r.value = keep[1] || ""; a.value = keep[2] || "";
}
function filtered() {
  const g = $("#fgender").value, r = $("#fregion").value, a = $("#fage").value, q = $("#fsearch").value.trim().toLowerCase();
  $("#fdot").classList.toggle("hidden", !(g || r || a));
  let list = voiceItems();
  if (ptab === "fav") list = list.filter(v => favs.includes(v.key));
  if (ptab === "recent") list = recentV.map(findVoice).filter(Boolean);
  return list.filter(v => (!g || v.gender === g) && (!a || v.lang === a) && (!r || (r === "none" ? v.kind === "preset" && v.lang === "vi" && !v.region : v.region === r))
    && (!q || v.name.toLowerCase().includes(q) || (v.id || "").includes(q)));
}
// preview of a voice's reference clip
const prev = new Audio(); let prevKey = null;
prev.onended = prev.onpause = () => { prevKey = null; renderVoices(); renderManage(); };
const clipPath = key => key.startsWith("preset:") ? `/api/library/${encodeURIComponent(key.slice(7))}/audio` : `/api/voices/${encodeURIComponent(key.slice(6))}/audio`;
async function preview(key) {
  if (prevKey === key) { prev.pause(); return; }
  try { prev.src = await blobUrl(clipPath(key)); await prev.play(); prevKey = key; renderVoices(); renderManage(); } catch (e) { status(e.message, true); }
}
function renderVoices() {
  const all = voiceItems(), list = filtered(), box = $("#vlist");
  $("#nall").textContent = all.length; $("#nfav").textContent = favs.filter(k => all.some(v => v.key === k)).length;
  $$(".ptabs button").forEach(b => markChoice(b, b.dataset.pt === ptab));
  box.innerHTML = "";
  if (!list.length) box.innerHTML = `<div class="empty">${t(ptab === "fav" ? "nofav" : ptab === "recent" ? "norecentv" : "nomatch")}</div>`;
  for (const v of list) {
    const d = document.createElement("div"); d.className = "vc" + (v.key === sel ? " on" : ""); d.tabIndex = 0; d.setAttribute("role", "option"); d.dataset.key = v.key;
    const badge = v.key === defaultKey() ? `<span class="badge">${svg("crown")}${t("default")}</span>` : v.kind === "saved" ? `<span class="badge clone">${t("clone")}</span>` : "";
    d.innerHTML = `<button class="pl" type="button" title="${t("preview")}" aria-label="${t("preview")}">${svg(prevKey === v.key ? "pause" : "play")}</button>
      <div class="nm"><b></b>${badge}<span class="mt"></span></div>
      <button class="st${favs.includes(v.key) ? " on" : ""}" type="button" title="${t("fav")}" aria-label="${t("fav")}" aria-pressed="${favs.includes(v.key)}">${svg(favs.includes(v.key) ? "starf" : "star")}</button>
      <span class="eq${prevKey === v.key ? " play" : ""}"><i></i><i></i><i></i><i></i><i></i></span>`;
    const hue = [...v.name].reduce((h, c) => (h * 31 + c.codePointAt(0)) % 360, 0);
    d.style.setProperty("--hue", String((hue * 137) % 360));
    d.querySelector(".pl").setAttribute("aria-label", t("preview") + " " + v.name);
    d.querySelector(".st").setAttribute("aria-label", t("fav") + " · " + v.name);
    d.querySelector("b").textContent = v.name; d.querySelector(".mt").textContent = v.meta;
    d.querySelector(".pl").onclick = e => { e.stopPropagation(); preview(v.key); };
    d.querySelector(".st").onclick = e => { e.stopPropagation(); favs = favs.includes(v.key) ? favs.filter(k => k !== v.key) : [...favs, v.key]; store.set("favs", favs); renderVoices(); };
    d.setAttribute("aria-selected", String(v.key === sel));
    d.onclick = () => selectVoice(v.key);
    d.onkeydown = e => {
      if (e.target !== d) return;
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        (e.key === "ArrowDown" ? d.nextElementSibling : d.previousElementSibling)?.focus();
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectVoice(v.key);
        if (!sheet.open && picker.offsetWidth) $("#vlist .vc.on")?.focus();
      }
    };
    box.append(d);
  }
}
$$(".ptabs button").forEach(b => b.onclick = () => { ptab = b.dataset.pt; renderVoices(); });
["#fgender", "#fregion", "#fage"].forEach(i => $(i).onchange = renderVoices);
$("#fsearch").oninput = renderVoices;
function defaultKey() { return defVoice && findVoice(defVoice) ? defVoice : (libDefault && presets.some(p => p.id === libDefault) ? "preset:" + libDefault : presets[0] ? "preset:" + presets[0].id : null); }
function selectVoice(key) { if (sheet.open) sheet.close(); sel = key; store.set("sel", key); setMode("library"); renderVoices(); }
function scrollToSel() { $("#vlist .vc.on")?.scrollIntoView({ block: "nearest" }); }
function renderPicked() {
  const v = sel && findVoice(sel);
  $("#govoice").textContent = mode === "library" ? (v ? v.name : t("choose")) : pending ? pending.name : t(mode + "_go");
}

async function loadPresets() { const j = await (await api("/api/library")).json(); presets = j.voices; libDefault = j.default || ""; }
async function loadSaved() { saved = (await (await api("/api/voices")).json()).voices; }
async function refreshVoices() {
  await Promise.all([loadPresets(), loadSaved()]);
  if (!sel || !findVoice(sel)) sel = defaultKey();
  renderVoices(); renderPicked(); renderView(); scrollToSel();
}

// ---------------------------------------------------------------- clone: upload / record / save
function setPending(blob, name, audioEl) {
  const source = audioEl.id === "upprev" ? "upload" : "mic";
  clips[source] = { blob, name, label: name.slice(0, 64) };
  if (audioEl.src) URL.revokeObjectURL(audioEl.src);
  audioEl.src = URL.createObjectURL(blob); audioEl.classList.remove("hidden");
  if (mode === source) {
    pending = clips[source];
    $("#vname").value = pending.label;
    $("#saverow").classList.remove("hidden");
    renderPicked();
  }
}
$("#file").onchange = e => { const f = e.target.files[0]; if (f) setPending(f, f.name.replace(/\.[^.]+$/, ""), $("#upprev")); };
const drop = $("#drop");
drop.onkeydown = e => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("#file").click();
  }
};
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) setPending(f, f.name.replace(/\.[^.]+$/, ""), $("#upprev")); });

let recorder = null, chunks = [], recTimer = null;
$("#rec").onclick = async () => {
  if (recorder) { if (recorder.state === "recording") recorder.stop(); return; }
  const inSheet = sheet.open;
  $("#rec").disabled = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true } });
    if (mode !== "mic" || view !== "tts" || (inSheet && !sheet.open)) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    for (const player of players) player.pause();
    recorder = new MediaRecorder(stream); chunks = []; let sec = 0;
    const ac = new AudioContext(), an = ac.createAnalyser(); ac.createMediaStreamSource(stream).connect(an); const buf = new Uint8Array(an.fftSize);
    const lv = setInterval(() => { an.getByteTimeDomainData(buf); let m = 0; for (const v of buf) m = Math.max(m, Math.abs(v - 128)); $("#level").style.width = Math.min(100, m * 1.6) + "%"; }, 80);
    recorder.ondataavailable = e => chunks.push(e.data);
    recorder.onstop = async () => {
      clearInterval(recTimer); clearInterval(lv); ac.close(); stream.getTracks().forEach(x => x.stop()); recorder = null;
      $("#level").style.width = "0"; $("#rec").classList.remove("on"); $("#rectxt").textContent = t("rec"); $("#recinfo").textContent = "";
      try { setPending(await toWav(new Blob(chunks)), "mic-" + new Date().toISOString().slice(0, 16).replace(/[-:T]/g, ""), $("#recprev")); } catch (e) { status(e.message, true); }
    };
    recorder.start(); $("#rec").classList.add("on"); $("#rectxt").textContent = t("stop");
    recTimer = setInterval(() => { sec++; $("#recinfo").textContent = t("recording") + sec + " s"; if (sec >= 15) recorder.stop(); }, 1000);
  } catch (e) { status(e.message, true); }
  finally { $("#rec").disabled = false; }
};
// the server reads wav / flac / ogg: convert the browser recording (webm/opus) to 16-bit PCM WAV
async function toWav(blob) {
  const ctx = new AudioContext(), buf = await ctx.decodeAudioData(await blob.arrayBuffer());
  const ch = buf.getChannelData(0), n = ch.length, out = new DataView(new ArrayBuffer(44 + n * 2));
  const w = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); out.setUint32(4, 36 + n * 2, true); w(8, "WAVEfmt "); out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, buf.sampleRate, true); out.setUint32(28, buf.sampleRate * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true); w(36, "data"); out.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, ch[i])) * 32767, true);
  ctx.close(); return new Blob([out], { type: "audio/wav" });
}
$("#savevoice").onclick = async () => {
  const name = $("#vname").value.trim();
  if (!pending) return status(t("needclip"), true); if (!name) return status(t("needname"), true);
  const fd = new FormData(); fd.append("name", name); fd.append("file", pending.blob, "voice.wav");
  try { await api("/api/voices", { method: "POST", body: fd }); await loadSaved(); status(t("saved")); selectVoice("saved:" + name); } catch (e) { status(e.message, true); }
};
const renameDialog = $("#renameDialog"), renameInput = $("#renameInput");
function renameNote(error = "") {
  $("#renameNote").textContent = error || t("nameRule");
  renameInput.setAttribute("aria-invalid", String(!!error));
  $("#renameSave").disabled = renameInput.value.trim() === renameDialog.dataset.original;
}
function openRename(name) {
  renameDialog.dataset.original = name;
  renameInput.value = name;
  renameNote();
  renameDialog.showModal();
  renameInput.select();
}
renameInput.oninput = () => renameNote();
renameDialog.oncancel = e => { if (renameInput.disabled) e.preventDefault(); };

function updateVoiceName(oldName, name) {
  const oldKey = "saved:" + oldName, key = "saved:" + name;
  const replace = value => value === oldKey ? key : value;
  if (prevKey === oldKey) prev.pause();
  saved = saved.map(n => n === oldName ? name : n).sort();
  sel = replace(sel);
  defVoice = replace(defVoice);
  favs = [...new Set(favs.map(replace))];
  recentV = [...new Set(recentV.map(replace))];
  store.set("sel", sel);
  store.set("defvoice", defVoice);
  store.set("favs", favs);
  store.set("recentv", recentV);
  for (const field of [$("#adminSearch"), $("#fsearch")]) {
    const query = field.value.trim().toLowerCase();
    if (oldName.toLowerCase().includes(query) && !name.toLowerCase().includes(query)) field.value = "";
  }
  renderVoices();
  renderPicked();
  renderManage();
}

$("#renameForm").onsubmit = async event => {
  event.preventDefault();
  const original = renameDialog.dataset.original;
  const name = renameInput.value.trim().normalize("NFC");
  if (renameInput.disabled || name === original) return;
  if (!name) return renameNote(t("needname"));
  if (!/^[\p{L}\p{N}_. -]{1,64}$/u.test(name) || name === "." || name === "..")
    return renameNote(t("nameRule"));
  const data = new FormData();
  data.append("new_name", name);
  const buttons = renameDialog.querySelectorAll("button");
  renameInput.disabled = true;
  buttons.forEach(b => b.disabled = true);
  try {
    const response = await api(`/api/voices/${encodeURIComponent(original)}/rename`, { method: "POST", body: data });
    const result = await response.json();
    updateVoiceName(original, result.name);
    renameDialog.close();
    status(t("renamed") + " · " + result.name);
  } catch (err) {
    renameNote(err.status === 409 ? t("nameTaken") : err.status === 404 ? t("voiceGone") : err.message);
  } finally {
    renameInput.disabled = false;
    buttons.forEach(b => b.disabled = false);
    if (renameDialog.open) renameInput.focus();
  }
};
async function deleteVoice(name) {
  if (!confirm(t("delconfirm"))) return;
  try { await api(`/api/voices/${encodeURIComponent(name)}`, { method: "DELETE" }); const k = "saved:" + name; favs = favs.filter(x => x !== k); store.set("favs", favs); await refreshVoices(); } catch (e) { status(e.message, true); }
}

// ---------------------------------------------------------------- phonemes
$("#showph").onclick = async () => {
  if (!text.value.trim()) return status(t("needtext"), true);
  const fd = new FormData(); fd.append("text", text.value); fd.append("lang", $("#lang").value);
  try { $("#phon").value = (await (await api("/api/phonemize", { method: "POST", body: fd })).json()).phonemes; $("#phbox").classList.remove("hidden"); } catch (e) { status(e.message, true); }
};

// ---------------------------------------------------------------- generate
const guessLang = s => /[ăâđêôơưàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵ]/i.test(s) ? "VI" : "EN";
async function generate(opts = {}) {
  if (busy || !info || !$("#variant").value) return;
  const usePh = $("#usephon").checked && $("#phon").value.trim() && !$("#phbox").classList.contains("hidden");
  const body = usePh ? $("#phon").value : text.value;
  if (!body.trim()) { text.focus(); return status(t("needtext"), true); }
  if (info?.max_chars && body.length > info.max_chars)
    return status(t("s_max") + " · " + info.max_chars, true);
  const inputText = text.value, voiceKey = mode === "library" ? sel : null;
  const fd = new FormData();
  fd.append("text", body); fd.append("variant", $("#variant").value); fd.append("format", $("#fmt").value); fd.append("sample_rate", $("#sr").value); fd.append("lang", $("#lang").value);
  if (usePh) fd.append("phonemes", "true");
  let voiceName;
  if (mode === "library") {
    if (!sel || !findVoice(sel)) return status(t("needvoice"), true);
    fd.append("voice", sel.startsWith("preset:") ? sel : sel.slice(6)); voiceName = findVoice(sel).name;
  } else {
    if (!pending) return status(t("needclip"), true);
    fd.append("reference", pending.blob, "ref.wav"); voiceName = pending.name;
  }
  fd.append("pause_sentence_ms", sval("pauses")); fd.append("pause_paragraph_ms", sval("pausep")); fd.append("speed", sval("speed")); fd.append("pitch", sval("pitch")); fd.append("volume", String(sval("volume") / 100));
  for (const [id, k] of [["temp", "temperature"], ["cfg", "cfg"], ["seed", "seed"], ["maxs", "max_seconds"]]) if ($("#" + id).value !== "" && !(opts.newSeed && id === "seed")) fd.append(k, $("#" + id).value);
  busy = true;
  activeModel = fd.get("variant");
  const t0 = startedAt = performance.now();
  $("#go").disabled = true;
  $("#go").classList.add("busy");
  $("#go").setAttribute("aria-busy", "true");
  $("#gotxt").textContent = t("working");
  status("");
  renderSystem();
  updateElapsed();
  elapsedTimer = setInterval(updateElapsed, 1000);
  schedulePoll(200);
  try {
    const r = await api("/api/tts", { method: "POST", body: fd });
    const blob = await r.blob(), secs = parseFloat(r.headers.get("X-Audio-Seconds")), took = (performance.now() - t0) / 1000, noeos = r.headers.get("X-EOS-Fired") === "false";
    if (lastSys?.models?.[activeModel]) lastSys.models[activeModel].state = "ready";
    if (noeos) status(t("noeos"), true);
    if (voiceKey && findVoice(voiceKey)) { recentV = [voiceKey, ...recentV.filter(k => k !== voiceKey)].slice(0, 12); store.set("recentv", recentV); }
    const sid = r.headers.get("X-Output-Id");
    const item = { created: new Date().toISOString(), label: modelLabel(fd.get("variant")), id: sid || Date.now(), server: !!sid, text: inputText, voice: voiceName, secs, took, model: fd.get("variant"), lang: guessLang(inputText), ext: fd.get("format"), sr: parseInt(r.headers.get("X-Sample-Rate")) || 24000, url: URL.createObjectURL(blob) };
    if (sid) { historyOffset++; historyTotal++; }
    history.unshift(item); if (!sid) store.set("hist", history.slice(0, 50).map(({ url, ...h }) => h));
    await showResult(item, blob); if (ptab === "recent") renderVoices();
  } catch (e) { status(e.message, true); }
  finally {
    busy = false;
    activeModel = null;
    clearInterval(elapsedTimer);
    $("#elapsed").textContent = "";
    $("#go").disabled = false;
    $("#go").classList.remove("busy");
    $("#go").removeAttribute("aria-busy");
    syncPhonemes();
    renderSystem();
    pollSystem();
  }
}
$("#go").onclick = () => generate();
text.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") generate(); });

// ---------------------------------------------------------------- result player
const audio = $("#raudio"), canvas = $("#wave"); let peaks = [];
function renderResultMeta() {
  if (!current) return; const m = $("#rmeta"); m.innerHTML = "";
  for (const s of [t("done_in")(current.took.toFixed(2)), current.secs.toFixed(1) + "s", (current.sr || 24000) / 1000 + " kHz", modelLabel(current.model), current.voice]) { const e = document.createElement("span"); e.textContent = s; m.append(e); }
}
async function showResult(item, blob) {
  current = item; $("#result").classList.remove("empty"); ["#rplay", "#rmute", "#rmore"].forEach(i => $(i).disabled = false); $("#rdl").classList.remove("disabled"); renderResultMeta();
  audio.src = item.url; $("#rdl").href = item.url; $("#rdl").download = `donglaotts-${item.id}.${item.ext}`;
  try {
    const ctx = new AudioContext(), buf = await ctx.decodeAudioData(await blob.arrayBuffer()), d = buf.getChannelData(0), n = 140, step = Math.max(1, Math.floor(d.length / n));
    peaks = []; for (let i = 0; i < n; i++) { let m = 0; for (let j = i * step; j < Math.min(d.length, (i + 1) * step); j += 4) m = Math.max(m, Math.abs(d[j])); peaks.push(m); }
    const top = Math.max(...peaks, 1e-3); peaks = peaks.map(p => p / top); ctx.close();
  } catch { peaks = []; }
  sizeCanvas(); drawWave(0); audio.play().catch(() => {});
}
function sizeCanvas() { const r = canvas.getBoundingClientRect(); if (r.width) { canvas.width = Math.round(r.width * devicePixelRatio); canvas.height = Math.round(r.height * devicePixelRatio); } }
function drawWave(frac) {
  const g = canvas.getContext("2d"), W = canvas.width, H = canvas.height, st = getComputedStyle(document.documentElement);
  const red = st.getPropertyValue("--accent").trim(), dim = st.getPropertyValue("--line").trim(); g.clearRect(0, 0, W, H);
  const n = peaks.length || 1, bw = W / n, w = Math.max(1, bw * 0.55);
  for (let i = 0; i < n; i++) {
    const h = Math.max(2 * devicePixelRatio, (peaks[i] || 0.03) * H * 0.92); g.fillStyle = i / n <= frac ? red : dim;
    g.beginPath(); if (g.roundRect) g.roundRect(i * bw, (H - h) / 2, w, h, w / 2); else g.rect(i * bw, (H - h) / 2, w, h); g.fill();
  }
}
addEventListener("resize", () => { if (current) { sizeCanvas(); drawWave(audio.currentTime / (audio.duration || 1)); } });
const fmtT = s => isFinite(s) ? Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0") : "0:00";
const setPlay = p => $("#rplay").innerHTML = svg(p ? "pause" : "play");
audio.onplay = () => setPlay(true); audio.onpause = () => setPlay(false); audio.onended = () => { setPlay(false); drawWave(0); };
audio.ontimeupdate = () => { drawWave(audio.currentTime / (audio.duration || 1)); $("#rtime").textContent = fmtT(audio.currentTime) + " / " + fmtT(audio.duration); };
audio.onloadedmetadata = () => $("#rtime").textContent = "0:00 / " + fmtT(audio.duration);
new ResizeObserver(() => {
  if (current) { sizeCanvas(); drawWave(audio.currentTime / (audio.duration || 1)); }
}).observe(canvas);
$("#rplay").onclick = () => audio.paused ? audio.play() : audio.pause();
$("#rmute").onclick = () => { audio.muted = !audio.muted; $("#rmute").innerHTML = svg(audio.muted ? "mute" : "vol"); };
canvas.onclick = e => { const r = canvas.getBoundingClientRect(); if (audio.duration) { audio.currentTime = ((e.clientX - r.left) / r.width) * audio.duration; if (audio.paused) audio.play(); } };
$("#rmenu").addEventListener("click", async e => {
  const a = e.target.dataset.act; if (!a) return; $("#rmenu").classList.add("hidden");
  if (a === "copy") { try { await navigator.clipboard.writeText(current?.text || ""); status(t("copied")); } catch (err) { status(err.message, true); } }
  if (a === "again") generate({ newSeed: true });
  if (a === "history") showView("history");
});

// ---------------------------------------------------------------- manage voices
function rowPlay(key) { const b = document.createElement("button"); b.className = "pl"; b.title = t("preview"); b.innerHTML = svg(prevKey === key ? "pause" : "play"); b.onclick = () => preview(key); return b; }
function rowButtons(row, actions) {
  for (const [label, handler] of actions) {
    const button = document.createElement("button");
    button.className = "btn sm";
    button.classList.toggle("danger", ["delete", "delhist"].includes(label));
    button.textContent = t(label);
    button.onclick = handler;
    row.append(button);
  }
}
function voiceActions(row, key, name) {
  const actions = [
    ["use", () => { selectVoice(key); showView("tts"); }],
    ["setdefault", () => setDefault(key)]
  ];
  if (name) actions.push(["rename", () => openRename(name)], ["delete", () => deleteVoice(name)]);
  rowButtons(row, actions);
  const pin = row.querySelectorAll(".btn")[1];
  pin.classList.add("pin");
  if (key === defaultKey()) {
    pin.disabled = true;
    pin.textContent = t("default");
  }
}
let catalog = "preset";
for (const button of $$("[data-catalog]")) button.onclick = () => {
  catalog = button.dataset.catalog;
  $("#adminSearch").value = "";
  $("#v-manage .scrollList").scrollTop = 0;
  renderManage();
};
$("#adminSearch").oninput = renderManage;
function renderManage() {
  if (view !== "manage") return;
  const q = $("#adminSearch").value.trim().toLowerCase();
  const matches = name => name.toLowerCase().includes(q);
  for (const button of $$("[data-catalog]")) markChoice(button, button.dataset.catalog === catalog);
  $("#presetCount").textContent = presets.length;
  $("#savedCount").textContent = saved.length;
  $("#presetadmin").classList.toggle("hidden", catalog !== "preset");
  $("#savedlist").classList.toggle("hidden", catalog !== "saved");
  const sb = $("#savedlist"); sb.innerHTML = saved.length ? "" : `<div class="empty">${t("novoice")}</div>`;
  for (const n of saved.filter(matches)) {
    const k = "saved:" + n, d = document.createElement("div"); d.className = "it";
    d.append(rowPlay(k)); d.insertAdjacentHTML("beforeend", `<div class="tx"><b></b>${k === defaultKey() ? ` <span class="badge">${t("default")}</span>` : ""}</div>`); d.querySelector("b").textContent = n;
    voiceActions(d, k, n);
    sb.append(d);
  }
  const pb = $("#presetadmin"); pb.innerHTML = "";
  for (const p of presets.filter(p => matches(p.name))) {
    const k = "preset:" + p.id, d = document.createElement("div"); d.className = "it";
    d.append(rowPlay(k));
    d.insertAdjacentHTML("beforeend", `<div class="tx"><b></b>${k === defaultKey() ? ` <span class="badge">${t("default")}</span>` : ""} <span class="hint"></span></div>`);
    d.querySelector("b").textContent = p.name; d.querySelector(".hint").textContent = `${p.gender === "female" ? t("female") : t("male")} · ${t("lang_" + p.lang)}`;
    const s = document.createElement("select"); s.dataset.preset = p.id;
    s.setAttribute("aria-label", t("region") + " · " + p.name);
    [["", t("r_")], ["bac", t("r_bac")], ["trung", t("r_trung")], ["nam", t("r_nam")]].forEach(([v, l]) => s.add(new Option(l, v))); s.value = p.region || "";
    s.onchange = async () => { s.disabled = true; const fd = new FormData(); fd.append("region", s.value); try { await api(`/api/library/${encodeURIComponent(p.id)}/region`, { method: "POST", body: fd }); p.region = s.value; renderVoices(); renderPicked(); } catch (e) { s.value = p.region || ""; status(e.message, true); } finally { s.disabled = false; } };
    if (p.lang === "vi") d.append(s);  // the regional label is for Vietnamese voices
    voiceActions(d, k);
    pb.append(d);
  }
  for (const box of [sb, pb]) {
    if (!box.children.length) box.innerHTML = `<div class="empty">${t("noResults")}</div>`;

  }
}
function setDefault(k) { defVoice = k; store.set("defvoice", k); renderVoices(); renderManage(); }

// ---------------------------------------------------------------- history
const hp = new Audio(); let hpId = null; hp.onended = hp.onpause = () => { hpId = null; renderHistory(); };
const players = [audio, prev, hp, $("#upprev"), $("#recprev")];
for (const player of players) {
  player.addEventListener("play", () => {
    for (const other of players) if (player !== other) other.pause();
  });
}
let historyOffset = 0, historyTotal = 0;
async function loadHistory() {
  if (!info?.outputs || $("#moreHistory").disabled) return;
  $("#moreHistory").disabled = true;
  try {
    const j = await (await api(`/api/outputs?limit=200&offset=${historyOffset}`)).json();
    historyTotal = j.total;
    historyOffset += j.items.length;
    const known = new Set(history.map(h => h.id));
    const loaded = j.items.filter(o => !known.has(o.id)).map(o => ({
      id: o.id, created: o.created, label: o.model_label, server: true, text: o.text,
      voice: o.voice, secs: o.seconds, took: o.took, model: o.model, lang: guessLang(o.text), ext: o.ext, sr: o.sample_rate || 24000, url: null
    }));
    history.push(...loaded);
    if (!j.items.length) historyTotal = historyOffset;
    renderHistory();
  } catch (e) { status(e.message, true); return; }
  finally { $("#moreHistory").disabled = false; }
  if (historyOffset < historyTotal && ($("#histSearch").value.trim() || $("#histOrder").value === "old")) loadHistory();
}
$("#moreHistory").onclick = loadHistory;
$("#histSearch").oninput = $("#histOrder").onchange = () => {
  $("#v-history .scrollList").scrollTop = 0;
  if (historyOffset < historyTotal) loadHistory();
  renderHistory();
};
async function histUrl(h) {
  if (!h.url) h.url = URL.createObjectURL(await (await api(`/api/outputs/${h.id}/audio`)).blob());
  return h.url;
}
function renderHistory() {
  if (view !== "history") return;
  const q = $("#histSearch").value.trim().toLowerCase();
  const box = $("#histlist");
  const rows = history.map(h => ({
    h, label: h.label || modelLabel(h.model),
    voice: presets.find(p => "preset:" + p.id === h.voice)?.name || h.voice
  })).filter(({h, label, voice}) => [h.text, label, voice, h.ext].join(" ").toLowerCase().includes(q));
  if ($("#histOrder").value === "old") rows.reverse();
  $("#histCount").textContent = `${rows.length} / ${Math.max(historyTotal, history.length)}`;
  $("#moreHistory").classList.toggle("hidden", historyOffset >= historyTotal);
  $("#clearhist").disabled = !history.length;
  $("#v-history .head p").textContent = t(info?.outputs ? "hist_sub" : "localHist");
  box.innerHTML = rows.length ? "" : `<div class="empty">${t(q ? "noResults" : "nohist")}</div>`;
  const dateFormat = new Intl.DateTimeFormat(lang, {dateStyle:"short", timeStyle:"short"});
  for (const {h, label, voice} of rows) {
    const d = document.createElement("div"); d.className = "it";
    const pl = document.createElement("button"); pl.className = "pl"; pl.title = t("play"); pl.innerHTML = svg(hpId === h.id ? "pause" : "play"); pl.disabled = !h.url && !h.server;
    pl.onclick = async () => { if (hpId === h.id) return hp.pause(); try { hp.src = await histUrl(h); } catch (e) { return status(e.message, true); } hp.play(); hpId = h.id; renderHistory(); }; d.append(pl);
    d.insertAdjacentHTML("beforeend", `<div class="tx"><p><span class="chip ${h.lang === "EN" ? "en" : ""}">${h.lang}</span></p><span class="hint"></span></div>`);
    d.querySelector("p").append(h.text);
    d.querySelector("p").title = h.text;
    const when = new Date(h.created?.replace?.(/([+-]\d{2})(\d{2})$/, "$1:$2") ?? h.created ?? h.id);
    const stamp = Number.isNaN(when.getTime()) ? "" : dateFormat.format(when);
    d.querySelector(".hint").textContent = [voice, label, h.secs.toFixed(1) + "s", (h.sr || 24000) / 1000 + " kHz", h.ext?.toUpperCase(), stamp, !h.url && !h.server && t("noaudio")].filter(Boolean).join(" · ");
    if (h.url || h.server) { const a = document.createElement("a"); a.className = "btn sm"; a.title = t("download"); a.href = h.url || "#"; a.download = `donglaotts-${h.id}.${h.ext}`; a.innerHTML = svg("down"); if (!h.url) a.onclick = async e => { e.preventDefault(); try { a.href = await histUrl(h); a.onclick = null; a.click(); } catch (err) { status(err.message, true); } }; d.append(a); }
    rowButtons(d, [["regen", () => { text.value = h.text; text.oninput(); showView("tts"); text.focus(); }]]);
    if (h.server) rowButtons(d, [["delhist", async () => { if (!confirm(t("removeAudio"))) return; try { await api(`/api/outputs/${h.id}`, { method: "DELETE" }); } catch (e) { return status(e.message, true); } if (hpId === h.id) hp.pause(); history = history.filter(x => x !== h); historyOffset--; historyTotal--; renderHistory(); }]]);
    box.append(d);
  }
}
$("#clearhist").onclick = async () => {
  if (info?.outputs) { if (!confirm(t("confirmclear"))) return; try { await api("/api/outputs", { method: "DELETE" }); } catch (e) { return status(e.message, true); } }
  hp.pause(); historyOffset = historyTotal = 0; history = []; store.set("hist", []); renderHistory();
};

// ---------------------------------------------------------------- settings + system
// Settings and studio share one draft. Only an explicit Save updates the server.
let settingsTab = "general", lexRows = [], lexPage = 0, lexDirty = false, lexBusy = false;
let lexStatus = "", pendingMerge = null;
const pageSize = 30, maxWords = 5000;
const cleanWord = word => word.trim().replace(/\s+/gu, " ");
const wordKey = word => cleanWord(word).normalize("NFC").toLowerCase();
function selectSettings(tab) {
  settingsTab = tab;
  for (const button of $$("[data-settings]")) {
    const active = button.dataset.settings === tab;
    markChoice(button, active);
    $("#" + button.dataset.settings).classList.toggle("hidden", !active);
  }
  if (tab === "lexsec") loadLexicon();
  $("#v-settings .head p").textContent = t(tab === "general" ? "set_sub" : tab === "system" ? "systemHint" : "lexScope");
}
for (const button of $$("[data-settings]")) button.onclick = () => selectSettings(button.dataset.settings);
function lexNotice(message = "", error = false) {
  const el = $("#lexpath");
  el.textContent = message || (lexDirty ? t("draft") : lexStatus);
  el.classList.toggle("err", error);
  $("#lexUndo").disabled = !lexDirty || lexBusy;
  $("#lexsave").disabled = !lexDirty || lexBusy;
}
function markDraft() {
  lexDirty = true;
  lexNotice();
}
function lockDictionary(busy) {
  lexBusy = busy;
  $("#lexrows").inert = busy;
  for (const el of $$("#lexsec button, #lexSearch")) el.disabled = busy;
  if (!busy) renderLexicon();
}
async function loadLexicon(force = false) {
  if (lexBusy) return;
  if (lexDirty && !force) { renderLexicon(); return; }
  lockDictionary(true);
  lexNotice(t("checking"));
  try {
    const j = await (await api("/api/lexicon")).json();
    lexRows = Object.entries(j.entries);
    lexDirty = false;
    lexStatus = j.path ? t("lex_file") + " · " + j.path : "";
    $("#lexSearch").value = "";
    lexPage = 0;
    lockDictionary(false);
  } catch (e) {
    lockDictionary(false);
    if (!lexDirty) {
      $("#lexrows").replaceChildren();
      $("#lexadd").disabled = $("#leximport").disabled = true;
      $("#lexUndo").textContent = t("retry");
    }
    lexNotice(e.message, true);
    $("#lexUndo").disabled = false;
  }
}
function renderLexicon() {
  const q = wordKey($("#lexSearch").value);
  const rows = q ? lexRows.filter(row => row.some(value => wordKey(value).includes(q))) : lexRows;
  lexPage = Math.max(0, Math.min(lexPage, Math.ceil(rows.length / pageSize) - 1));
  const start = lexPage * pageSize, end = Math.min(rows.length, start + pageSize);
  const box = $("#lexrows");
  box.replaceChildren();
  box.scrollTop = 0;
  if (!rows.length) box.innerHTML = `<div class="empty">${t(q ? "noResults" : "emptyLex")}</div>`;
  for (const row of rows.slice(start, end)) {
    const line = document.createElement("div");
    line.className = "lexrow";
    for (const [i, label] of ["lex_word", "lex_read"].entries()) {
      const field = document.createElement("input");
      field.spellcheck = false;
      field.placeholder = t(label);
      field.setAttribute("aria-label", t(label));
      field.value = row[i];
      field.oninput = () => { row[i] = field.value; markDraft(); };
      line.append(field);
    }
    const remove = document.createElement("button");
    remove.className = "iconbtn danger";
    remove.title = t("delete");
    remove.setAttribute("aria-label", t("delete") + " " + row[0]);
    remove.innerHTML = svg("trash");
    remove.onclick = () => {
      const offset = box.scrollTop;
      lexRows.splice(lexRows.indexOf(row), 1);
      markDraft();
      renderLexicon();
      box.scrollTop = offset;
    };
    line.append(remove);
    box.append(line);
  }
  $("#lexCount").textContent = rows.length ? `${start + 1}–${end} / ${rows.length}` : "0";
  $("#lexPrev").disabled = !start;
  $("#lexNext").disabled = end >= rows.length;
  $("#lexUndo").textContent = t("discard");
  lexNotice();
}
$("#lexPrev").onclick = () => { lexPage--; renderLexicon(); };
$("#lexNext").onclick = () => { lexPage++; renderLexicon(); };
$("#lexSearch").oninput = () => { lexPage = 0; renderLexicon(); };
$("#lexUndo").onclick = () => { if (!lexDirty || confirm(t("discardAsk"))) loadLexicon(true); };
$("#lexadd").onclick = () => {
  if (lexRows.length >= maxWords) return lexNotice(t("tooMany"), true);
  $("#lexSearch").value = "";
  lexPage = Math.floor(lexRows.length / pageSize);
  lexRows.push(["", ""]);
  markDraft();
  renderLexicon();
  $("#lexrows .lexrow:last-child input").focus();
};

function checkedWords(rows, importing = false) {
  const words = new Map();
  for (const [index, [raw, value]] of rows.entries()) {
    if (typeof value !== "string") throw new Error(t("badFile"));
    const key = wordKey(raw);
    if (!importing && !key && !value.trim()) continue;
    const error = !key || !value.trim() ? "lex_incomplete" : words.has(key) ? "duplicate" : "";
    if (error) {
      if (!importing) {
        $("#lexSearch").value = "";
        lexPage = Math.floor(index / pageSize);
        renderLexicon();
        $("#lexrows").children[index % pageSize].children[key && !value.trim() ? 1 : 0].focus();
      }
      throw new Error(t(error) + " · " + (raw.trim() || "#" + (index + 1)));
    }
    words.set(key, [cleanWord(raw), value.trim()]);
  }
  if (words.size > maxWords) throw new Error(t("tooMany"));
  return words;
}
$("#leximport").onclick = () => $("#lexfile").click();
$("#lexfile").onchange = async e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    const data = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
    if (lexBusy || !lexicon.offsetWidth) return;
    if (!data || Array.isArray(data) || typeof data !== "object") throw new Error(t("badFile"));
    const incoming = checkedWords(Object.entries(data), true);
    if (!incoming.size) throw new Error(t("badFile"));
    const existing = checkedWords(lexRows);
    const conflicts = [...incoming.keys()].filter(key => existing.has(key));
    const added = incoming.size - conflicts.length;
    if (existing.size + added > maxWords) throw new Error(t("tooMany"));
    pendingMerge = { existing, incoming };
    $("#mergeInfo").textContent = t("mergeInfo")(file.name, added, conflicts.length);
    $("#mergeSamples").textContent = conflicts.slice(0, 5).map(k => {
      const [word, value] = existing.get(k);
      return word + " · " + value + " → " + incoming.get(k)[1];
    }).join("\n");
    $("#mergeChoice").classList.toggle("hidden", !conflicts.length);
    $("#replaceWords").checked = false;
    $("#mergeDialog").showModal();
  } catch (err) {
    lexNotice(err instanceof SyntaxError ? t("badFile") : err.message, true);
  }
};
$("#confirmMerge").onclick = () => {
  const { existing, incoming } = pendingMerge;
  let changed = 0;
  for (const [key, row] of incoming) {
    if (!existing.has(key) || $("#replaceWords").checked) {
      existing.set(key, row);
      changed++;
    }
  }
  $("#mergeDialog").close();
  if (!changed) return lexNotice(t("unchanged"));
  lexRows = [...existing.values()];
  $("#lexSearch").value = "";
  lexPage = Math.floor((lexRows.length - 1) / pageSize);
  markDraft();
  renderLexicon();
  lexNotice(t("merged")(changed));
};
$("#mergeDialog").addEventListener("close", () => { pendingMerge = null; });
$("#lexsave").onclick = async () => {
  try {
    const entries = Object.fromEntries(checkedWords(lexRows).values());
    lockDictionary(true);
    const r = await api("/api/lexicon", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ entries }) });
    lexRows = Object.entries((await r.json()).entries);
    lexDirty = false;
    lockDictionary(false);
    lexNotice(t("lex_saved"));
  } catch (e) {
    if (lexBusy) lockDictionary(false);
    lexNotice(e.message, true);
  }
};

function renderSettings() {
  if (view !== "settings") return;
  selectSettings(settingsTab);
  $("#key2").value = store.get("key", "");
  const sv = $("#setvoice"); sv.innerHTML = ""; voiceItems().forEach(v => sv.add(new Option(v.name + (v.kind === "saved" ? " (" + t("clone") + ")" : " — " + v.meta), v.key))); sv.value = defaultKey() || "";
  $("#setvariant").value = $("#variant").value; $("#setvariant").title = modelLabel($("#setvariant").value); $("#setlang").value = $("#lang").value; $("#setfmt").value = $("#fmt").value; $("#setsr").value = $("#sr").value;
  renderSystem();
}
$("#savesettings").onclick = () => {
  store.set("key", $("#key2").value); $("#key").value = $("#key2").value;
  if ($("#setvoice").value) setDefault($("#setvoice").value);
  if ($("#lang").value !== $("#setlang").value) resetPhonemes();
  $("#variant").value = $("#setvariant").value; $("#lang").value = $("#setlang").value; $("#fmt").value = $("#setfmt").value; $("#sr").value = $("#setsr").value;
  store.set("sr", $("#sr").value); store.set("variant", $("#variant").value); store.set("lang", $("#lang").value); store.set("fmt", $("#fmt").value); syncDefaults();
  showView("tts"); status(t("ready"));
};
$("#key").placeholder = "API key";
$("#key").onchange = () => { store.set("key", $("#key").value); location.reload(); };
const GB = b => (b / 2 ** 30).toFixed(1);
const bar = f => `<div class="bar"><i style="width:${Math.max(2, Math.min(100, f * 100))}%"></i></div>`;
function deviceLabel(device) {
  if (!device) return "—";
  const [kind, index] = device.split(":");
  if (kind === "cpu") return "CPU";
  if (["cuda", "mps", "xpu", "hip"].includes(kind))
    return "GPU · " + kind.toUpperCase() + (index ? " " + index : "");
  return device.toUpperCase();
}

function updateElapsed() {
  $("#elapsed").textContent = fmtT((performance.now() - startedAt) / 1000);
}

function renderRuntime() {
  const key = activeModel || $("#variant").value;
  const model = lastSys?.models?.[key];
  const ready = model?.state === "ready" || lastSys?.loaded?.includes(key);
  let phase = model?.state || (lastSys ? "unavailable" : "checking");
  if (disconnected) phase = "unavailable";
  else if (ready) phase = busy ? "generating" : "readyModel";
  else if (busy && ["unloaded", "not_downloaded"].includes(phase)) phase = "preparing";

  const device = disconnected ? null : model?.device;
  const label = deviceLabel(device);
  const hardware = $("#hardware");
  hardware.textContent = label;
  const detail = device?.startsWith("cuda") ? lastSys?.gpu?.name : "";
  hardware.parentElement.title = device
    ? [t(ready ? "s_device" : "planned"), label, detail].filter(Boolean).join(" · ")
    : t("unknown");
  $("#runtime").dataset.phase = phase;
  $("#runtime").classList.toggle("pending", ["preparing", "loading", "downloading", "generating"].includes(phase));
  const modelName = modelLabel(key);
  const message = (modelName ? modelName + " · " : "") + t(phase);
  if ($("#phaseText").textContent !== message) $("#phaseText").textContent = message;
  $("#connection").textContent = t(disconnected ? "offline" : lastSys ? "online" : "checking");
  $("#dot").classList.toggle("off", disconnected);
}

function renderSystem() {
  renderRuntime();
  if (view !== "settings") return;
  const s = lastSys;
  const connection = disconnected ? "offline" : !s ? "checking" : busy ? "s_busy" : "s_run";
  const rows = [[t("s_status"), `<span class="pill ${busy || disconnected ? "busy" : ""}">${t(connection)}</span>`]];
  if (info) rows.push([t("s_version"), "v" + info.version], [t("s_max"), info.max_chars.toLocaleString()], [t("s_auth"), info.auth ? t("yes") : t("no")]);
  if (s) {
    rows.push([t("s_model"), s.loaded.length ? s.loaded.map(modelLabel).join(", ") : t("s_notloaded")]);
    const selected = s.models?.[$("#setvariant").value];
    const device = selected?.device;
    rows.push([t(selected?.state === "ready" ? "s_device" : "planned"),
      deviceLabel(device) + (device?.startsWith("cuda") && s.gpu ? " · " + s.gpu.name : "")]);
    if (device?.startsWith("cuda") && s.gpu) rows.push([t("s_vram"), `${bar(s.gpu.used / s.gpu.total)}<span class="hint">${GB(s.gpu.used)} / ${GB(s.gpu.total)} GB</span>`]);
    if (s.cpu_load_pct != null) rows.push([t("s_cpu"), `${bar(s.cpu_load_pct / 100)}<span class="hint">${s.cpu_load_pct}%</span>`]);
    if (s.ram) rows.push([t("s_ram"), `${bar(s.ram.used / s.ram.total)}<span class="hint">${GB(s.ram.used)} / ${GB(s.ram.total)} GB</span>`]);
  }
  $("#syskv").innerHTML = rows.map(([k, v]) => `<b>${k}</b><div>${v}</div>`).join("");
}
$("#setvariant").onchange = () => { $("#setvariant").title = modelLabel($("#setvariant").value); renderSystem(); };
// picking a model downloads (if missing) and loads it right away, in the background; the status line shows the progress
async function prepareModel(v) {
  if (!v) return;
  try { await api(`/api/models/${encodeURIComponent(v)}/load`, { method: "POST" }); } catch (e) { status(e.message, true); return; }
  pollSystem();
}
function schedulePoll(delay) {
  clearTimeout(pollTimer);
  if (document.hidden && !busy) return; // hidden tab: stop polling, resumed by visibilitychange
  pollTimer = setTimeout(pollSystem, delay);
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && info) pollSystem(); });
async function pollSystem() {
  clearTimeout(pollTimer);
  const id = ++pollId;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const data = await (await api("/api/system", { signal: controller.signal })).json();
    if (id !== pollId) return;
    lastSys = data;
    disconnected = false;
  } catch {
    if (id !== pollId) return;
    disconnected = true;
    lastSys = null;
  } finally {
    clearTimeout(timeout);
  }
  renderSystem();
  const preparing = Object.values(lastSys?.models || {}).some(m => ["downloading", "loading"].includes(m.state));
  schedulePoll((busy || preparing) && !disconnected ? 650 : 5000);
}

// ---------------------------------------------------------------- start
(async () => {
  text.value = store.get("text", EXAMPLES.ex_vi);
  $("#lang").value = store.get("lang", "auto"); $("#fmt").value = store.get("fmt", "wav"); $("#sr").value = store.get("sr", "24000") === "48000" ? "48000" : "24000";
  applyLang(); setMode("library"); markNav();
  try {
    const r = await fetch("/api/info", { headers: hdr() });
    if (r.status === 401) { $("#authbox").classList.remove("hidden"); $("#key").value = store.get("key", ""); throw new Error("API key"); }
    info = await r.json(); $("#authbox").classList.toggle("hidden", !info.auth); $("#key").value = store.get("key", "");
    fillVariants(); count(); setupSr(); setupFormats();
    for (const [id, k] of [["pauses", "sentence"], ["pausep", "paragraph"]]) { const r = $("#" + id); if (!r || !info.pauses_ms) continue; r.dataset.def = info.pauses_ms[k]; r.max = info.max_pause_ms > 3000 ? 3000 : info.max_pause_ms; r.value = info.pauses_ms[k]; r.oninput(); }
    pollSystem();
    if (info.outputs) history = [];
    loadHistory();
    await refreshVoices();
    $("#go").disabled = !$("#variant").value;
  } catch (e) { status(e.message, true); disconnected = true; renderRuntime(); }
})();
