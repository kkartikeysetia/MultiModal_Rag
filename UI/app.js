document.addEventListener('DOMContentLoaded', () => {
    const apiUrlInput = document.getElementById('api-url-input');
    const checkApiBtn = document.getElementById('check-api-btn');
    const apiStatusBadge = document.getElementById('api-status-badge');
    const API_STORAGE_KEY = 'multimodal_rag_api_url';
    const DEFAULT_API_URL = 'http://127.0.0.1:8080';

    let savedApiUrl = localStorage.getItem(API_STORAGE_KEY);
    if (!savedApiUrl || savedApiUrl.includes('16.192.213.58') || savedApiUrl.includes('13.61.154.83')) {
        savedApiUrl = DEFAULT_API_URL;
        localStorage.setItem(API_STORAGE_KEY, savedApiUrl);
    }
    if (apiUrlInput) apiUrlInput.value = savedApiUrl;

    function getBaseUrl() {
        return (apiUrlInput?.value.trim() || DEFAULT_API_URL).replace(/\/+$/, '');
    }

    async function apiRequest(path, options = {}) {
        const response = await fetch(`${getBaseUrl()}${path}`, options);
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || `API returned ${response.status}`);
        return data;
    }

    async function checkApiHealth() {
        const url = getBaseUrl();
        localStorage.setItem(API_STORAGE_KEY, url);
        apiStatusBadge.className = 'badge badge-connecting';
        apiStatusBadge.textContent = 'Checking...';
        try {
            const data = await apiRequest('/health');
            if (data.status === 'healthy') {
                apiStatusBadge.className = 'badge badge-success';
                apiStatusBadge.textContent = `● Connected · ${data.points ?? 0} indexed pages`;
            } else {
                apiStatusBadge.className = 'badge badge-error';
                apiStatusBadge.textContent = `● ${data.status || 'API degraded'}`;
            }
        } catch {
            apiStatusBadge.className = 'badge badge-error';
            apiStatusBadge.textContent = '● API unreachable';
        }
    }
    checkApiBtn?.addEventListener('click', checkApiHealth);
    apiUrlInput?.addEventListener('change', checkApiHealth);
    checkApiHealth();

    const tabButtons = {
        qa: document.getElementById('tab-btn-qa'),
        upload: document.getElementById('tab-btn-upload'),
        documents: document.getElementById('tab-btn-documents'),
    };
    const tabViews = {
        qa: document.getElementById('view-qa'),
        upload: document.getElementById('view-upload'),
        documents: document.getElementById('view-documents'),
    };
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
    const documentsBody = document.getElementById('documents-table-body');
    const documentsSummary = document.getElementById('documents-summary');
    const documentsStatus = document.getElementById('documents-status');
    const refreshDocumentsBtn = document.getElementById('refresh-documents-btn');
    let currentFile = null;

    function showTab(name) {
        Object.entries(tabButtons).forEach(([key, button]) => button?.classList.toggle('active', key === name));
        Object.entries(tabViews).forEach(([key, view]) => view?.classList.toggle('hidden', key !== name));
        if (name === 'documents') loadDocuments();
    }
    tabButtons.qa?.addEventListener('click', () => showTab('qa'));
    tabButtons.upload?.addEventListener('click', () => showTab('upload'));
    tabButtons.documents?.addEventListener('click', () => showTab('documents'));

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
            const data = await apiRequest('/query', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, limit })
            });
            (data.images || []).forEach((imageB64, index) => {
                const card = document.createElement('div');
                card.className = 'image-card';
                const header = document.createElement('div');
                header.className = 'image-header';
                const ref = (data.references || [])[index];
                header.textContent = ref ? `${ref.source_filename} · page ${ref.page_number ?? 'unknown'}` : `Retrieved page ${index + 1}`;
                const image = document.createElement('img');
                image.src = `data:image/jpeg;base64,${imageB64}`;
                image.alt = header.textContent;
                card.append(header, image);
                imagesContainer.appendChild(card);
            });
            // Marked output is sanitized with textContent fallback if Marked is unavailable.
            answerContainer.innerHTML = window.marked ? marked.parse(data.answer || 'No answer generated.') : '';
            if (!window.marked) answerContainer.textContent = data.answer || 'No answer generated.';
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
        currentFile = null;
        if (fileInput) fileInput.value = '';
        fileInfoBox?.classList.add('hidden');
        if (uploadBtn) uploadBtn.disabled = true;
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
        fileInfoBox.classList.remove('hidden');
        uploadBtn.disabled = false;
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
        loadingOverlay.classList.remove('hidden');
        uploadStatus.classList.add('hidden');
        const formData = new FormData();
        formData.append('file', currentFile);
        try {
            const data = await apiRequest('/upload', { method: 'POST', body: formData });
            if (data.status === 'already_exists') {
                showUploadStatus(data.message, 'success');
            } else {
                showUploadStatus(`${data.message} Keep the PDF watcher terminal open to ingest it.`, 'success');
            }
            clearSelectedFile();
            await loadDocuments(false);
        } catch (error) {
            showUploadStatus(`Upload failed: ${error.message}`, 'error');
            uploadBtn.disabled = false;
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    });

    function showDocumentsMessage(message, type = 'success') {
        documentsStatus.textContent = message;
        documentsStatus.className = `status-alert ${type}`;
        documentsStatus.classList.remove('hidden');
    }

    function renderDocuments(documents) {
        documentsBody.replaceChildren();
        if (!documents.length) {
            const row = document.createElement('tr');
            const cell = document.createElement('td');
            cell.colSpan = 5;
            cell.textContent = 'No PDFs in the local data folder yet.';
            row.appendChild(cell);
            documentsBody.appendChild(row);
            return;
        }
        for (const doc of documents) {
            const row = document.createElement('tr');
            const name = document.createElement('td');
            name.textContent = doc.filename;
            const pages = document.createElement('td');
            pages.textContent = `${doc.indexed_pages}/${doc.total_pages ?? '?'} indexed`;
            const size = document.createElement('td');
            size.textContent = formatFileSize(doc.size_bytes);
            const statusCell = document.createElement('td');
            const statusBadge = document.createElement('span');
            statusBadge.className = `document-status status-${doc.status}`;
            statusBadge.textContent = doc.status;
            statusCell.appendChild(statusBadge);
            const action = document.createElement('td');
            const deleteButton = document.createElement('button');
            deleteButton.type = 'button';
            deleteButton.className = 'btn btn-danger btn-small';
            deleteButton.textContent = 'Delete';
            deleteButton.disabled = doc.status === 'processing';
            deleteButton.addEventListener('click', async () => {
                const prompt = `Delete ${doc.filename} and remove all its ${doc.indexed_pages} indexed page(s) from Qdrant? This cannot be undone.`;
                if (!window.confirm(prompt)) return;
                deleteButton.disabled = true;
                try {
                    const result = await apiRequest(`/documents/${encodeURIComponent(doc.filename)}`, { method: 'DELETE' });
                    showDocumentsMessage(result.message, 'success');
                    await loadDocuments(false);
                    await checkApiHealth();
                } catch (error) {
                    showDocumentsMessage(`Delete failed: ${error.message}`, 'error');
                    deleteButton.disabled = false;
                }
            });
            action.appendChild(deleteButton);
            row.append(name, pages, size, statusCell, action);
            documentsBody.appendChild(row);
        }
    }

    async function loadDocuments(showLoading = true) {
        if (!documentsBody) return;
        if (showLoading) documentsSummary.textContent = 'Loading document library...';
        try {
            const data = await apiRequest('/documents');
            documentsSummary.textContent = `${data.total_documents} document(s) · ${data.total_indexed_pages} indexed page(s) in this collection`;
            renderDocuments(data.documents || []);
            documentsStatus.classList.add('hidden');
        } catch (error) {
            documentsSummary.textContent = 'Could not load documents.';
            showDocumentsMessage(error.message, 'error');
        }
    }
    refreshDocumentsBtn?.addEventListener('click', () => loadDocuments());
});
