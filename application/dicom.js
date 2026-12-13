/* DICOM intake, background task progress, series selection and authenticated previews. */
let dicomTaskId = null;
let dicomTimer = null;
let dicomViewGeneration = 0;
let dicomPreviewKey = '';
let dicomPreviewUrls = [];
const dicomStateLabels = {queued: '排队中', running: '处理中', awaiting_series: '等待选择序列',
    completed: '已完成', failed: '未完成', review_required: '待复核'};

function resetDicomView() {
    dicomViewGeneration++;
    clearTimeout(dicomTimer);
    dicomTimer = null;
    dicomTaskId = null;
    dicomPreviewKey = '';
    dicomPreviewUrls.forEach(url => URL.revokeObjectURL(url));
    dicomPreviewUrls = [];
    for (const id of ['dicomTaskPanel', 'dicomPreviewPanel', 'dicomSeriesPanel', 'dicomRetryButton']) {
        document.getElementById(id).classList.add('hidden');
    }
    document.getElementById('dicomPreviews').replaceChildren();
    for (const id of ['dicomFolderInput', 'dicomZipInput']) document.getElementById(id).value = '';
}

function dicomMessage(message) {
    document.getElementById('dicomTaskPanel').classList.remove('hidden');
    document.getElementById('dicomMessage').textContent = message;
}

async function handleDicomUpload(event) {
    const files = Array.from(event.target.files);
    if (!files.length) return;
    resetScanner();
    const generation = dicomViewGeneration;
    const form = new FormData();
    for (const file of files) form.append('files', file, file.webkitRelativePath || file.name);
    for (const [field, id] of Object.entries({name: 'iptName', record_no: 'iptRecordNo',
        age: 'iptAge', gender: 'iptGender', history: 'iptHistory', dxa_t_score: 'iptDxaT'})) {
        form.append(field, document.getElementById(id).value.trim());
    }
    dicomMessage('正在接收影像，请等待上传完成。');
    document.getElementById('dicomProgressText').textContent = '上传中';
    document.getElementById('dicomProgressBar').style.width = '0%';
    try {
        const response = await apiFetch('/api/dicom/tasks', {method: 'POST', body: form});
        const task = await response.json();
        if (generation !== dicomViewGeneration) return;
        if (!response.ok) throw new Error(task.error || '影像接收失败。');
        dicomTaskId = task.id;
        renderDicomTask(task, generation);
        refreshDicomTasks();
        pollDicomTask(task.id, generation);
    } catch (error) {
        if (generation === dicomViewGeneration && error.name !== 'AbortError') dicomMessage(error.message);
    }
}

async function refreshDicomTasks() {
    const session = sessionGeneration;
    try {
        const response = await apiFetch('/api/dicom/tasks');
        if (!response.ok) return;
        const tasks = await response.json();
        if (session !== sessionGeneration) return;
        const select = document.getElementById('dicomRecentSelect');
        const selected = dicomTaskId || select.value;
        select.replaceChildren();
        for (const task of tasks) {
            const option = document.createElement('option');
            option.value = task.id;
            option.textContent = `${task.patient_info?.name || '匿名患者'} · ${dicomStateLabels[task.state] || task.state} · ${task.id.slice(0, 6)}`;
            select.append(option);
        }
        if (tasks.some(task => task.id === selected)) select.value = selected;
        document.getElementById('dicomRecent').classList.toggle('hidden', !tasks.length);
    } catch (error) {
        if (error.name !== 'AbortError') console.info('处理记录暂不可用。');
    }
}

function openSelectedDicomTask() {
    const id = document.getElementById('dicomRecentSelect').value;
    if (!/^[a-f0-9]{32}$/.test(id)) return;
    resetScanner();
    dicomTaskId = id;
    pollDicomTask(id, dicomViewGeneration);
}

async function pollDicomTask(id, generation) {
    clearTimeout(dicomTimer);
    try {
        const response = await apiFetch(`/api/dicom/tasks/${encodeURIComponent(id)}`);
        const task = await response.json();
        if (generation !== dicomViewGeneration || id !== dicomTaskId) return;
        if (!response.ok) throw new Error(task.error || '任务读取失败。');
        renderDicomTask(task, generation);
        if (task.state === 'queued' || task.state === 'running') {
            dicomTimer = setTimeout(() => pollDicomTask(id, generation), 2000);
        } else refreshDicomTasks();
    } catch (error) {
        if (generation === dicomViewGeneration && error.name !== 'AbortError') {
            dicomMessage(error.message + ' 可从 CT 处理记录重新查看任务。');
        }
    }
}

function renderDicomTask(task, generation) {
    dicomMessage(task.message);
    const percent = Math.max(0, Math.min(100, Number(task.progress) || 0));
    document.getElementById('dicomProgressText').textContent = `${dicomStateLabels[task.state] || task.state} ${percent}%`;
    document.getElementById('dicomProgressBar').style.width = `${percent}%`;
    document.getElementById('dicomRetryButton').classList.toggle('hidden', task.state !== 'failed');
    const choices = document.getElementById('dicomSeriesSelect');
    choices.replaceChildren();
    for (const series of task.series_options || []) {
        const option = document.createElement('option');
        option.value = series.series_id;
        const kernel = {soft_tissue: '软组织重建', sharp: '锐利重建', unknown: '重建核未标注'}[series.kernel_type];
        option.textContent = `${series.slice_count} 层 · 层间距 ${series.slice_spacing_mm} mm · ${kernel} · ${series.series_id.slice(-6)}`;
        choices.append(option);
    }
    document.getElementById('dicomSeriesPanel').classList.toggle('hidden', task.state !== 'awaiting_series');
    if (task.previews?.length) renderDicomPreviews(task, generation);
    if (task.state === 'completed' && task.result) {
        const values = task.patient_info;
        for (const [field, id] of Object.entries({name: 'iptName', record_no: 'iptRecordNo', age: 'iptAge',
            gender: 'iptGender', fracture_history: 'iptHistory', dxa_t_score: 'iptDxaT'})) {
            document.getElementById(id).value = values[field] ?? '';
        }
        const result = task.result;
        currentResults = {bmd: result.bmd, t_score: result.t_score ?? null, z_score: null};
        setAIResults(result);
        document.getElementById('resBMD').textContent = result.bmd;
        document.getElementById('resT').textContent = result.t_score ?? '--';
        document.getElementById('resZ').textContent = '--';
        document.getElementById('resInputKind').textContent = '原始 DICOM';
        document.getElementById('resQuality').textContent = 'T10–T12 已通过自动质控';
        document.getElementById('viewport').style.display = 'none';
        document.getElementById('dataDisplayPanel').style.display = 'flex';
        document.getElementById('panelPatientName').textContent = '受检者：' + values.name;
    }
}

async function renderDicomPreviews(task, generation) {
    const key = task.id + ':' + task.previews.map(item => item.name).join(',');
    if (key === dicomPreviewKey) return;
    dicomPreviewKey = key;
    const container = document.getElementById('dicomPreviews');
    container.replaceChildren();
    document.getElementById('dicomPreviewPanel').classList.remove('hidden');
    for (const item of task.previews) {
        try {
            const response = await apiFetch(`/api/dicom/tasks/${task.id}/previews/${encodeURIComponent(item.name)}`);
            if (!response.ok) continue;
            const blob = await response.blob();
            if (generation !== dicomViewGeneration) return;
            const url = URL.createObjectURL(blob);
            dicomPreviewUrls.push(url);
            const figure = document.createElement('figure');
            const caption = document.createElement('figcaption');
            caption.textContent = item.label;
            caption.className = 'text-sm font-bold text-slate-600 mb-2';
            const image = document.createElement('img');
            image.src = url;
            image.alt = item.label;
            image.loading = 'lazy';
            image.className = 'w-full rounded border';
            figure.append(caption, image);
            container.append(figure);
        } catch (error) {
            if (error.name === 'AbortError') return;
        }
    }
}

async function retryDicomTask(selectSeries) {
    if (!dicomTaskId) return;
    const generation = dicomViewGeneration;
    try {
        const body = selectSeries ? {series_id: document.getElementById('dicomSeriesSelect').value} : {};
        const response = await apiFetch(`/api/dicom/tasks/${dicomTaskId}/retry`, {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
        const task = await response.json();
        if (generation !== dicomViewGeneration) return;
        if (!response.ok) throw new Error(task.error || '任务重试失败。');
        renderDicomTask(task, generation);
        pollDicomTask(task.id, generation);
    } catch (error) {
        if (generation === dicomViewGeneration && error.name !== 'AbortError') dicomMessage(error.message);
    }
}
