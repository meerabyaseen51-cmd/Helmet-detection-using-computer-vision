/* SafeRide AI — Helmet Detection Frontend (Complete) */

let currentData       = null;
let allEvents         = [];
let objectURL         = null;
let currentFramesList = [];
let currentSlideIndex = 0;
let isGalleryMode     = false;
let autoPlayInterval  = null;
let isAutoPlaying     = true;
let isFolderMode      = false;
let folderResults     = [];

const uploadArea     = document.getElementById('uploadArea');
const fileInput      = document.getElementById('fileInput');
const folderInput    = document.getElementById('folderInput');
const previewSec     = document.getElementById('previewSection');
const previewImg     = document.getElementById('previewImg');
const previewVideo   = document.getElementById('previewVideo');
const loadingDiv     = document.getElementById('loading');
const resultsSec     = document.getElementById('resultsSection');
const gallerySection = document.getElementById('gallerySection');

// Confidence slider
const confSlider = document.getElementById('conf');
const confVal    = document.getElementById('confVal');
if (confSlider) {
    confSlider.oninput = () => { confVal.innerText = confSlider.value; };
}

// Upload zone click
uploadArea.addEventListener('click', () => { fileInput.click(); });

// Drag & drop
['dragover','dragenter'].forEach(e => uploadArea.addEventListener(e, ev => {
    ev.preventDefault();
    uploadArea.classList.add('drag');
}));
['dragleave','dragend'].forEach(e => uploadArea.addEventListener(e, () => {
    uploadArea.classList.remove('drag');
}));
uploadArea.addEventListener('drop', ev => {
    ev.preventDefault();
    uploadArea.classList.remove('drag');
    if (ev.dataTransfer.files[0]) handleFile(ev.dataTransfer.files[0]);
});

// File input change
fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) {
        isFolderMode = false;
        handleFile(fileInput.files[0]);
    }
});

// Folder input change
folderInput.addEventListener('change', () => {
    const files = Array.from(folderInput.files).filter(f => f.type.startsWith('image/'));
    if (files.length) handleFolderSelect(files);
});

function handleFile(file) {
    isFolderMode = false;
    if (objectURL) { URL.revokeObjectURL(objectURL); objectURL = null; }
    previewImg.style.display = 'none';
    previewVideo.style.display = 'none';
    document.getElementById('folderPreviewGrid').style.display = 'none';
    previewImg.src = '';
    previewVideo.src = '';

    const sizeMB = (file.size / 1024 / 1024).toFixed(2);
    document.getElementById('fileBadge').textContent = `📄 ${file.name} (${sizeMB} MB)`;

    if (file.type.startsWith('image/')) {
        const reader = new FileReader();
        reader.onload = ev => {
            previewImg.src = ev.target.result;
            previewImg.style.display = 'block';
        };
        reader.readAsDataURL(file);
    } else if (file.type.startsWith('video/')) {
        objectURL = URL.createObjectURL(file);
        previewVideo.src = objectURL;
        previewVideo.load();
        previewVideo.style.display = 'block';
    } else {
        alert('Unsupported file type!');
        return;
    }

    // FIX: Hide upload area, show preview
    uploadArea.style.display = 'none';
    previewSec.style.display = 'block';
    resultsSec.style.display = 'none';
    if (gallerySection) gallerySection.style.display = 'none';
    
    // Show settings panel if exists
    const settingsPanel = document.getElementById('settingsPanel');
    if (settingsPanel) settingsPanel.style.display = 'block';
}

function handleFolderSelect(files) {
    isFolderMode = true;
    folderResults = [];

    if (objectURL) { URL.revokeObjectURL(objectURL); objectURL = null; }
    previewImg.style.display = 'none';
    previewVideo.style.display = 'none';

    document.getElementById('fileBadge').textContent = `📁 ${files.length} image${files.length > 1 ? 's' : ''} selected`;

    const grid = document.getElementById('folderPreviewGrid');
    grid.innerHTML = '';
    const preview = files.slice(0, 8);
    preview.forEach(f => {
        const img = document.createElement('img');
        img.className = 'folder-preview-thumb';
        const reader = new FileReader();
        reader.onload = ev => { img.src = ev.target.result; };
        reader.readAsDataURL(f);
        grid.appendChild(img);
    });
    if (files.length > 8) {
        const more = document.createElement('div');
        more.className = 'folder-preview-more';
        more.textContent = `+${files.length - 8} more`;
        grid.appendChild(more);
    }
    grid.style.display = 'grid';

    // FIX: Hide upload area, show preview
    uploadArea.style.display = 'none';
    previewSec.style.display = 'block';
    resultsSec.style.display = 'none';
    if (gallerySection) gallerySection.style.display = 'none';
    
    // Show settings panel if exists
    const settingsPanel = document.getElementById('settingsPanel');
    if (settingsPanel) settingsPanel.style.display = 'block';
}

function runAnalysis() {
    if (isFolderMode) detectFolder();
    else detectHelmet();
}

function detectHelmet() {
    const file = fileInput.files[0];
    if (!file) { alert('Please select a file first!'); return; }

    // FIX: Hide preview, show loading
    previewSec.style.display = 'none';
    loadingDiv.style.display = 'block';
    resultsSec.style.display = 'none';
    
    document.getElementById('loadingTitle').textContent = 'ANALYZING WITH AI';
    document.getElementById('loadingMsg').textContent = 'Processing — please wait';
    if (gallerySection) gallerySection.style.display = 'none';

    const fd = new FormData();
    fd.append('file', file);
    fd.append('conf', document.getElementById('conf')?.value || '0.45');
    fd.append('perf_mode', document.getElementById('perfMode')?.value || '2');

    fetch('/detect', { method: 'POST', body: fd })
        .then(r => r.json())
        .then(data => {
            loadingDiv.style.display = 'none';
            if (data.success) {
                currentData = data;
                renderResults(data);
            } else {
                alert('Error: ' + (data.error || 'Unknown error'));
                resetPage();
            }
        })
        .catch(err => {
            loadingDiv.style.display = 'none';
            console.error(err);
            alert('Connection failed. Is Flask running?');
            resetPage();
        });
}

function detectFolder() {
    const files = Array.from(folderInput.files).filter(f => f.type.startsWith('image/'));
    
    console.log(`Selected ${files.length} images`);
    
    if (!files.length) { 
        alert('Please select a folder containing images (.jpg, .png, etc.)'); 
        return; 
    }

    // FIX: Hide preview, show loading
    previewSec.style.display = 'none';
    loadingDiv.style.display = 'block';
    resultsSec.style.display = 'none';
    
    document.getElementById('loadingTitle').textContent = 'BATCH PROCESSING';
    document.getElementById('loadingMsg').innerHTML = `Processing ${files.length} images<br>Please wait...`;
    if (gallerySection) gallerySection.style.display = 'none';

    const fd = new FormData();
    
    files.forEach((file, idx) => {
        fd.append('files[]', file);
        console.log(`Appending: ${file.name}`);
    });
    
    fd.append('conf', document.getElementById('conf')?.value || '0.45');
    fd.append('perf_mode', document.getElementById('perfMode')?.value || '2');

    fetch('/detect_folder', { 
        method: 'POST', 
        body: fd,
        signal: AbortSignal.timeout(300000)
    })
    .then(async response => {
        if (!response.ok) {
            const errorText = await response.text();
            throw new Error(`Server error ${response.status}: ${errorText}`);
        }
        return response.json();
    })
    .then(data => {
        loadingDiv.style.display = 'none';
        if (data.success) {
            currentData = data;
            folderResults = data.images || [];
            console.log('Folder results:', folderResults);
            renderResults(data);
        } else {
            alert('Error: ' + (data.error || 'Unknown error occurred'));
            resetPage();
        }
    })
    .catch(err => {
        loadingDiv.style.display = 'none';
        console.error('Fetch error:', err);
        alert('Connection failed: ' + err.message + '\nMake sure Flask server is running on port 5000');
        resetPage();
    });
}

function renderResults(data) {
    const total = data.total || 0;
    const helmet = data.with_helmet || 0;
    const viol = data.without_helmet || 0;
    const rate = total > 0 ? Math.round((helmet / total) * 100) : 0;

    animateNum('totalCount', total);
    animateNum('withHelmet', helmet);
    animateNum('withoutHelmet', viol);
    document.getElementById('complianceRate').textContent = rate + '%';
    setTimeout(() => document.getElementById('complianceFill').style.width = rate + '%', 200);

    document.getElementById('miniTotal').textContent = total;
    document.getElementById('miniHelmet').textContent = helmet;
    document.getElementById('miniViol').textContent = viol;
    document.getElementById('miniRate').textContent = rate + '%';

    if (data.file_type === 'video_frames') {
        setupVideoFramesPanel(data);
    } else if (data.file_type === 'folder') {
        setupFolderPanel(data);
    } else {
        setupImagePanel(data);
    }

    buildEventLog(data);
    
    // FIX: Hide loading, show results only
    loadingDiv.style.display = 'none';
    resultsSec.style.display = 'block';
    uploadArea.style.display = 'none';
    previewSec.style.display = 'none';
    
    // FIX: Hide settings panel if exists
    const settingsPanel = document.getElementById('settingsPanel');
    if (settingsPanel) settingsPanel.style.display = 'none';
    
    // Scroll to results
    setTimeout(() => {
        resultsSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
}

function setupImagePanel(data) {
    document.getElementById('resultPanelTitle').textContent = '📸 IMAGE ANALYSIS';
    document.getElementById('imageWrap').style.display = 'block';
    document.getElementById('frameAnalysisPanel').style.display = 'none';
    document.getElementById('folderFirstPanel').style.display = 'none';
    document.getElementById('toggleRow').style.display = 'flex';

    const rImg = document.getElementById('resultImg');
    rImg.src = data.result_image + '?t=' + Date.now();
    rImg.style.display = 'block';

    document.getElementById('dlImgBtn').style.display = 'flex';
    document.getElementById('dlFramesBtn').style.display = 'none';
    document.getElementById('dlFolderBtn').style.display = 'none';
    if (gallerySection) gallerySection.style.display = 'none';
}

function setupVideoFramesPanel(data) {
    document.getElementById('resultPanelTitle').textContent = '🎞️ FRAME ANALYSIS';
    document.getElementById('imageWrap').style.display = 'none';
    document.getElementById('frameAnalysisPanel').style.display = 'block';
    document.getElementById('folderFirstPanel').style.display = 'none';
    document.getElementById('toggleRow').style.display = 'none';

    document.getElementById('dlImgBtn').style.display = 'none';
    document.getElementById('dlFramesBtn').style.display = 'flex';
    document.getElementById('dlFolderBtn').style.display = 'none';

    currentFramesList = data.annotated_frames || [];
    currentSlideIndex = 0;
    isGalleryMode = false;
    isAutoPlaying = true;

    if (gallerySection)
        document.getElementById('galleryCountBadge').textContent = currentFramesList.length + ' frames';

    updateSlide(0);
    startAutoPlay();

    if (gallerySection && currentFramesList.length > 0) {
        document.getElementById('galleryTitle').textContent = '🎞️ ALL DETECTION FRAMES';
        renderFramesGallery(currentFramesList);
        gallerySection.style.display = 'block';
    }
}

function setupFolderPanel(data) {
    const images = data.images || [];
    document.getElementById('resultPanelTitle').textContent = '📁 FOLDER ANALYSIS';
    document.getElementById('imageWrap').style.display = 'none';
    document.getElementById('frameAnalysisPanel').style.display = 'none';
    document.getElementById('folderFirstPanel').style.display = 'block';
    document.getElementById('toggleRow').style.display = 'none';

    document.getElementById('dlImgBtn').style.display = 'none';
    document.getElementById('dlFramesBtn').style.display = 'none';
    document.getElementById('dlFolderBtn').style.display = 'flex';

    if (images.length > 0) {
        const first = images[0];
        const fImg = document.getElementById('folderFirstImg');
        fImg.src = first.result_image + '?t=' + Date.now();
        fImg.style.display = 'block';
        document.getElementById('folderFirstInfo').innerHTML =
            `<span class="fi-name">🖼️ ${first.original_name}</span>
             <span class="fi-stat helmet-count">🪖 ${first.with_helmet} Helmet</span>
             <span class="fi-stat no-helmet-count">❌ ${first.without_helmet} Violations</span>`;
    }

    if (gallerySection) {
        document.getElementById('galleryTitle').textContent = '📁 ALL PROCESSED IMAGES';
        document.getElementById('galleryCountBadge').textContent = images.length + ' images';
        renderFolderGallery(images);
        gallerySection.style.display = 'block';
    }
}

function updateSlide(index) {
    if (!currentFramesList.length) return;
    currentSlideIndex = ((index % currentFramesList.length) + currentFramesList.length) % currentFramesList.length;
    const frame = currentFramesList[currentSlideIndex];

    const img = document.getElementById('slideshowImg');
    const info = document.getElementById('slideshowInfo');

    if (img) {
        img.style.opacity = '0';
        setTimeout(() => { img.src = frame.url; img.style.opacity = '1'; }, 150);
    }
    if (info) {
        const autoLabel = isAutoPlaying
            ? '<span class="auto-play-indicator">⏵ Auto</span>'
            : '<span class="auto-play-indicator paused">⏸ Paused</span>';
        info.innerHTML = `
            <strong>⏱️ ${frame.time}</strong> &nbsp;|&nbsp;
            🪖 ${frame.with_helmet} Helmet &nbsp;|&nbsp;
            ❌ ${frame.without_helmet} Violations &nbsp;|&nbsp;
            📍 ${currentSlideIndex + 1} / ${currentFramesList.length}
            ${autoLabel}
        `;
    }

    const curr = document.getElementById('scCurrent');
    const tot = document.getElementById('scTotal');
    if (curr) curr.textContent = currentSlideIndex + 1;
    if (tot) tot.textContent = currentFramesList.length;
}

function nextSlide() { updateSlide(currentSlideIndex + 1); }
function prevSlide() { updateSlide(currentSlideIndex - 1); }

function startAutoPlay() {
    stopAutoPlay();
    isAutoPlaying = true;
    autoPlayInterval = setInterval(() => {
        if (currentFramesList.length > 0) nextSlide();
    }, 3000);
    _updateAutoBtn();
}

function stopAutoPlay() {
    if (autoPlayInterval) { clearInterval(autoPlayInterval); autoPlayInterval = null; }
    isAutoPlaying = false;
    _updateAutoBtn();
}

function toggleAutoPlay() {
    if (isAutoPlaying) stopAutoPlay();
    else startAutoPlay();
    updateSlide(currentSlideIndex);
}

function _updateAutoBtn() {
    const btn = document.getElementById('autoPlayBtn');
    if (!btn) return;
    btn.textContent = isAutoPlaying ? '⏸ Pause' : '▶ Play';
}

function toggleViewMode() {
    isGalleryMode = !isGalleryMode;
    const btn = document.getElementById('toggleViewBtn');
    if (isGalleryMode) {
        stopAutoPlay();
        if (btn) btn.textContent = '🎬 Slideshow View';
        if (gallerySection) gallerySection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else {
        if (btn) btn.textContent = '🖼️ Gallery View';
        startAutoPlay();
        document.getElementById('mainPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function renderFramesGallery(frames) {
    const galleryView = document.getElementById('galleryView');
    if (!galleryView) return;
    if (!frames || !frames.length) {
        galleryView.innerHTML = '<div class="event-empty">No frames with detections found</div>';
        return;
    }
    galleryView.innerHTML = '';
    frames.forEach(frame => {
        const card = document.createElement('div');
        card.className = 'frame-card';
        card.innerHTML = `
            <img src="${frame.url}" alt="Frame at ${frame.time}" class="frame-img" loading="lazy">
            <div class="frame-info">
                <span class="frame-time">⏱️ ${frame.time}</span>
                <div class="frame-stats">
                    <span class="helmet-count">🪖 ${frame.with_helmet}</span>
                    <span class="no-helmet-count">❌ ${frame.without_helmet}</span>
                </div>
            </div>
        `;
        card.addEventListener('click', () =>
            openLightbox(frame.url, frame.time, frame.with_helmet, frame.without_helmet));
        galleryView.appendChild(card);
    });
}

function renderFolderGallery(images) {
    const galleryView = document.getElementById('galleryView');
    if (!galleryView) return;
    if (!images || !images.length) {
        galleryView.innerHTML = '<div class="event-empty">No images processed</div>';
        return;
    }
    galleryView.innerHTML = '';
    images.forEach(img => {
        const viol = img.without_helmet > 0;
        const card = document.createElement('div');
        card.className = 'frame-card' + (viol ? ' card-violation' : '');
        card.innerHTML = `
            <img src="${img.result_image}" alt="${img.original_name}" class="frame-img" loading="lazy">
            <div class="frame-info">
                <span class="frame-time folder-img-name" title="${img.original_name}">
                    🖼️ ${img.original_name}
                </span>
                <div class="frame-stats">
                    <span class="helmet-count">🪖 ${img.with_helmet}</span>
                    <span class="no-helmet-count">❌ ${img.without_helmet}</span>
                </div>
            </div>
            ${viol ? '<div class="violation-ribbon">VIOLATION</div>' : ''}
        `;
        card.addEventListener('click', () =>
            openLightbox(img.result_image, img.original_name, img.with_helmet, img.without_helmet));
        galleryView.appendChild(card);
    });
}

function openLightbox(url, time, withHelmet, withoutHelmet) {
    const wasPlaying = isAutoPlaying;
    stopAutoPlay();

    const lb = document.getElementById('lightbox');
    const img = document.getElementById('lightboxImg');
    const cap = document.getElementById('lightboxCaption');

    img.src = url;
    cap.innerHTML = `🖼️ ${time} &nbsp;|&nbsp; 🪖 ${withHelmet} Helmet &nbsp;|&nbsp; ❌ ${withoutHelmet} Violations`;
    lb.style.display = 'flex';

    lb._wasPlaying = wasPlaying;
    document.body.style.overflow = 'hidden';
}

function closeLightbox(e) {
    if (e && e.target !== e.currentTarget && !e.target.classList.contains('close-lightbox')) return;
    const lb = document.getElementById('lightbox');
    lb.style.display = 'none';
    document.body.style.overflow = '';
    if (lb._wasPlaying) startAutoPlay();
}

document.addEventListener('keydown', e => {
    const lb = document.getElementById('lightbox');
    if (lb && lb.style.display === 'flex') {
        if (e.key === 'Escape') closeLightbox({ target: lb, currentTarget: lb });
        return;
    }
    if (document.getElementById('frameAnalysisPanel')?.style.display === 'block') {
        if (e.key === 'ArrowLeft') { e.preventDefault(); prevSlide(); }
        if (e.key === 'ArrowRight') { e.preventDefault(); nextSlide(); }
        if (e.key === ' ') { e.preventDefault(); toggleAutoPlay(); }
    }
});

function buildEventLog(data) {
    allEvents = [];

    if (data.file_type === 'video_frames' && data.annotated_frames?.length) {
        data.annotated_frames.forEach(frame => {
            if (frame.with_helmet > 0)
                allEvents.push({ type:'h', time: frame.time,
                    msg:`${frame.with_helmet} person(s) with helmet`, count: frame.with_helmet });
            if (frame.without_helmet > 0)
                allEvents.push({ type:'v', time: frame.time,
                    msg:`${frame.without_helmet} violation(s) — No helmet`, count: frame.without_helmet });
        });
    } else if (data.file_type === 'folder' && data.images?.length) {
        data.images.forEach(img => {
            if (img.with_helmet > 0)
                allEvents.push({ type:'h', time: img.original_name,
                    msg:`${img.with_helmet} person(s) with helmet`, count: img.with_helmet });
            if (img.without_helmet > 0)
                allEvents.push({ type:'v', time: img.original_name,
                    msg:`${img.without_helmet} violation(s) — No helmet`, count: img.without_helmet });
        });
    } else if (data.file_type === 'image') {
        for (let i = 0; i < data.with_helmet; i++)
            allEvents.push({ type:'h', time:'--', msg:'Helmet Detected', count: i + 1 });
        for (let i = 0; i < data.without_helmet; i++)
            allEvents.push({ type:'v', time:'--', msg:'No Helmet — Violation', count: i + 1 });
    }

    renderEventList(allEvents);
}

function renderEventList(events) {
    const el = document.getElementById('eventList');
    if (!events.length) {
        el.innerHTML = '<div class="event-empty">No events recorded</div>';
        return;
    }
    el.innerHTML = events.map(ev => `
        <div class="event-item ${ev.type}">
            <div class="event-dot"></div>
            <span class="event-time">${ev.time}</span>
            <span class="event-msg">${ev.msg}</span>
            <span class="event-cnt">${ev.count}</span>
        </div>
    `).join('');
}

function filterEvents(q) {
    const lq = q.toLowerCase();
    renderEventList(allEvents.filter(ev =>
        ev.msg.toLowerCase().includes(lq) || ev.time.toLowerCase().includes(lq)
    ));
}

function filterByType(t) {
    renderEventList(t === 'all' ? allEvents : allEvents.filter(ev => ev.type === t));
}

function downloadResult() {
    if (!currentData?.result_image) return;
    const a = document.createElement('a');
    a.href = currentData.result_image;
    a.download = 'saferide_result.jpg';
    a.click();
}

function downloadAllFrames() {
    if (!currentFramesList.length) { alert('No frames to download!'); return; }
    let idx = 0;
    function downloadNext() {
        if (idx >= currentFramesList.length) {
            alert(`✅ Downloaded ${currentFramesList.length} frames!`);
            return;
        }
        const frame = currentFramesList[idx];
        const a = document.createElement('a');
        a.href = frame.url;
        a.download = `frame_${String(idx + 1).padStart(4, '0')}_${frame.time.replace(':', '-')}.jpg`;
        a.click();
        idx++;
        setTimeout(downloadNext, 300);
    }
    downloadNext();
}

function downloadFolderResults() {
    if (!folderResults.length) { alert('No results to download!'); return; }
    let idx = 0;
    function downloadNext() {
        if (idx >= folderResults.length) {
            alert(`✅ Downloaded ${folderResults.length} result images!`);
            return;
        }
        const img = folderResults[idx];
        const a = document.createElement('a');
        a.href = img.result_image;
        a.download = `result_${String(idx + 1).padStart(4, '0')}_${img.original_name}`;
        a.click();
        idx++;
        setTimeout(downloadNext, 350);
    }
    downloadNext();
}

function downloadCSV() {
    if (!currentData) { alert('No results to export yet!'); return; }
    const total = currentData.total || 0;
    const helmet = currentData.with_helmet || 0;
    const viol = currentData.without_helmet || 0;
    const rate = total > 0 ? Math.round((helmet / total) * 100) : 0;

    let csv = 'SafeRide AI — Detection Report\n';
    csv += `Generated,${new Date().toLocaleString()}\n`;
    csv += `File Type,${currentData.file_type}\n`;
    csv += `Total Detected,${total}\n`;
    csv += `With Helmet,${helmet}\n`;
    csv += `Without Helmet (Violations),${viol}\n`;
    csv += `Compliance Rate,${rate}%\n\n`;

    if (currentData.file_type === 'folder' && folderResults.length) {
        csv += 'Per-Image Results\nFilename,With Helmet,Violations\n';
        folderResults.forEach(img => {
            csv += `"${img.original_name}",${img.with_helmet},${img.without_helmet}\n`;
        });
        csv += '\n';
    }

    if (allEvents.length) {
        csv += 'Event Log\nSource,Type,Message,Count\n';
        allEvents.forEach(ev => {
            csv += `"${ev.time}",${ev.type === 'h' ? 'Helmet' : 'Violation'},"${ev.msg}",${ev.count}\n`;
        });
    }

    const blob = new Blob([csv], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `saferide_report_${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
}

function toggleDetections(cb) {
    const rImg = document.getElementById('resultImg');
    rImg.style.opacity = cb.checked ? '1' : '0.3';
}

function animateNum(id, target) {
    const el = document.getElementById(id);
    let cur = 0;
    const step = Math.max(1, Math.floor(target / 30));
    const t = setInterval(() => {
        cur = Math.min(cur + step, target);
        el.textContent = cur;
        if (cur >= target) clearInterval(t);
    }, 30);
}

function resetPage() {
    stopAutoPlay();
    fileInput.value = '';
    folderInput.value = '';
    isFolderMode = false;
    folderResults = [];

    if (objectURL) { URL.revokeObjectURL(objectURL); objectURL = null; }

    previewImg.src = '';
    previewVideo.src = '';
    previewImg.style.display = 'none';
    previewVideo.style.display = 'none';
    document.getElementById('folderPreviewGrid').style.display = 'none';

    const rImg = document.getElementById('resultImg');
    if (rImg) { rImg.src = ''; rImg.style.display = 'none'; rImg.style.opacity = '1'; }

    const fImg = document.getElementById('folderFirstImg');
    if (fImg) { fImg.src = ''; }

    if (gallerySection) gallerySection.style.display = 'none';
    const gv = document.getElementById('galleryView');
    if (gv) gv.innerHTML = '';

    currentData = null;
    allEvents = [];
    currentFramesList = [];
    currentSlideIndex = 0;

    // FIX: Show only upload area, hide everything else
    uploadArea.style.display = 'block';
    previewSec.style.display = 'none';
    loadingDiv.style.display = 'none';
    resultsSec.style.display = 'none';
    
    // Show settings panel if exists
    const settingsPanel = document.getElementById('settingsPanel');
    if (settingsPanel) settingsPanel.style.display = 'block';
    
    // Scroll to top
    window.scrollTo(0, 0);
}