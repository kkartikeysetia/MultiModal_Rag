document.addEventListener('DOMContentLoaded', () => {
    const apiUrlInput = document.getElementById('api-url-input');
    const checkApiBtn = document.getElementById('check-api-btn');
    const apiStatusBadge = document.getElementById('api-status-badge');
    const API_STORAGE_KEY = 'multimodal_rag_api_url';
    const DEFAULT_API_URL = 'http://127.0.0.1:8080';

    // Prefer localhost. Existing saved EC2 endpoints are intentionally not reused.
    let savedApiUrl = localStorage.getItem(API_STORAGE_KEY);
    if (!savedApiUrl || savedApiUrl.includes('16.192.213.58') || savedApiUrl.includes('13.61.154.83')) {
        savedApiUrl = DEFAULT_API_URL;
        localStorage.setItem(API_STORAGE_KEY, savedApiUrl);
    }
    if (apiUrlInput) apiUrlInput.value = savedApiUrl;

    function getBaseUrl() {
        const value = apiUrlInput?.value.trim() || DEFAULT_API_URL;
        return value.replace(/\/+$/, '');
    }

    async function checkApiHealth() {
        const url = getBaseUrl();
        localStorage.setItem(API_STORAGE_KEY, url);
        apiStatusBadge.className = 'badge badge-connecting';
        apiStatusBadge.textContent = 'Checking...';
        try {
            const response = await fetch(`${url}/health`);
            const data = await response.json();
            if (response.ok && data.status === 'healthy') {
                apiStatusBadge.className = 'badge badge-success';
                apiStatusBadge.textContent = `● Connected · ${data.points ?? 0} indexed pages`;
            } else {
                apiStatusBadge.className = 'badge badge-error';
                apiStatusBadge.textContent = `● ${data.status || `HTTP ${response.status}`}`;
            }
        } catch (error) {
            apiStatusBadge.className = 'badge badge-error';
            apiStatusBadge.textContent = '● API unreachable';
        }
    }
    checkApiBtn?.addEventListener('click', checkApiHealth);
    apiUrlInput?.addEventListener('change', checkApiHealth);
    checkApiHealth();

    const tabBtnQa = document.getElementById('tab-btn-qa');
    const tabBtnUpload = document.getElementById('tab-btn-upload');
    const viewQa = document.getElementById('view-qa');
    const viewUpload = document.getElementById('view-upload');
    const loadingOverlay = document.getElementById('loading');
    const loadingText = document.getElementById('loading-text');
    const queryForm = document.getElementById('query-form');
    const questionInput = document.getElementById('question');
    const limitInput = document.getElementById('limit');
    const resultsLayout = document.getElementById('results');
    const imagesContainer = document.getElementById('images-container');
    const answerContainer = document.getElementById('answer-container');

    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('pdf-file-input');
    const fileInfoBox = document.getElementById('file-info-box');
    const selectedFileName = document.getElementById('selected-file-name');
    const selectedFileSize = document.getElementById('selected-file-size');
    const removeFileBtn = document.getElementById('remove-file-btn');
    const uploadBtn = document.getElementById('upload-btn');
    const uploadStatus = document.getElementById('upload-status');
    let currentFile = null;

    tabBtnQa?.addEventListener('click', () => {
        tabBtnQa.classList.add('active'); tabBtnUpload.classList.remove('active');
        viewQa.classList.remove('hidden'); viewUpload.classList.add('hidden');
    });
    tabBtnUpload?.addEventListener('click', () => {
        tabBtnUpload.classList.add('active'); tabBtnQa.classList.remove('active');
        viewUpload.classList.remove('hidden'); viewQa.classList.add('hidden');
    });

    queryForm?.addEventListener('submit', async (event) => {
        event.preventDefault();
        const question = questionInput.value.trim();
        const limit = Math.min(10, Math.max(1, Number.parseInt(limitInput.value, 10) || 3));
        if (!question) return;
        loadingText.textContent = 'Embedding the question, retrieving PDF pages, and generating an answer...';
        loadingOverlay.classList.remove('hidden');
        resultsLayout.classList.add('hidden');
        imagesContainer.replaceChildren();
        answerContainer.replaceChildren();
        try {
            const response = await fetch(`${getBaseUrl()}/query`, {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, limit })
            });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `API returned ${response.status}`);

            const references = data.references || [];
            (data.images || []).forEach((imageB64, index) => {
                const card = document.createElement('div');
                card.className = 'image-card';
                const header = document.createElement('div');
                header.className = 'image-header';
                const ref = references[index];
                header.textContent = ref
                    ? `${ref.source_filename} · page ${ref.page_number ?? 'unknown'}`
                    : `Retrieved page ${index + 1}`;
                const image = document.createElement('img');
                image.src = `data:image/jpeg;base64,${imageB64}`;
                image.alt = header.textContent;
                card.append(header, image);
                imagesContainer.appendChild(card);
            });
            answerContainer.innerHTML = data.answer ? marked.parse(data.answer) : '<p>No answer generated.</p>';
            resultsLayout.classList.remove('hidden');
        } catch (error) {
            alert(`Query failed: ${error.message}`);
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    });

    function formatFileSize(bytes) {
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / 1048576).toFixed(1)} MB`;
    }
    function showUploadStatus(message, type = 'success') {
        uploadStatus.textContent = message;
        uploadStatus.className = `status-alert ${type}`;
        uploadStatus.classList.remove('hidden');
    }
    function clearSelectedFile() {
        currentFile = null; fileInput.value = ''; fileInfoBox.classList.add('hidden'); uploadBtn.disabled = true;
    }
    function setSelectedFile(file) {
        if (!file) return;
        if (!file.name.toLowerCase().endsWith('.pdf')) {
            showUploadStatus('Please select a PDF file.', 'error'); return;
        }
        if (file.size > 25 * 1024 * 1024) {
            showUploadStatus('PDF must be 25 MB or smaller for this local demo.', 'error'); return;
        }
        currentFile = file;
        selectedFileName.textContent = file.name;
        selectedFileSize.textContent = formatFileSize(file.size);
        fileInfoBox.classList.remove('hidden'); uploadBtn.disabled = false;
        uploadStatus.classList.add('hidden');
    }
    dropZone?.addEventListener('dragover', (event) => { event.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone?.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone?.addEventListener('drop', (event) => {
        event.preventDefault(); dropZone.classList.remove('dragover');
        if (event.dataTransfer.files.length) setSelectedFile(event.dataTransfer.files[0]);
    });
    fileInput?.addEventListener('change', (event) => setSelectedFile(event.target.files[0]));
    removeFileBtn?.addEventListener('click', () => { clearSelectedFile(); uploadStatus.classList.add('hidden'); });

    uploadBtn?.addEventListener('click', async () => {
        if (!currentFile) return;
        uploadBtn.disabled = true;
        loadingText.textContent = `Saving ${currentFile.name} into the local data folder...`;
        loadingOverlay.classList.remove('hidden'); uploadStatus.classList.add('hidden');
        const formData = new FormData(); formData.append('file', currentFile);
        try {
            const response = await fetch(`${getBaseUrl()}/upload`, { method: 'POST', body: formData });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Upload failed (${response.status})`);
            showUploadStatus(`${data.message} Keep the PDF watcher terminal open to ingest it.`, 'success');
            clearSelectedFile();
        } catch (error) {
            showUploadStatus(`Upload failed: ${error.message}`, 'error');
            uploadBtn.disabled = false;
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    });
});
