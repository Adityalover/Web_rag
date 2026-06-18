const form = document.querySelector("#ragForm");
const questionInput = document.querySelector("#question");
const urlsInput = document.querySelector("#urls");
const resultCountInput = document.querySelector("#resultCount");
const topKInput = document.querySelector("#topK");
const rerankerInput = document.querySelector("#useReranker");
const submitButton = document.querySelector("#submitButton");
const runtimeStatus = document.querySelector("#runtimeStatus");
const requestState = document.querySelector("#requestState");
const answerTitle = document.querySelector("#answerTitle");
const answerBody = document.querySelector("#answerBody");
const sourcesList = document.querySelector("#sourcesList");
const contextList = document.querySelector("#contextList");
const sourceCount = document.querySelector("#sourceCount");
const chunkCount = document.querySelector("#chunkCount");

const sampleQuestions = [
  "What is retrieval augmented generation?",
  "How does a reranker improve RAG retrieval?",
  "What is pgvector used for in RAG systems?"
];

questionInput.placeholder = sampleQuestions[Math.floor(Math.random() * sampleQuestions.length)];

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setLoading(true);
  clearError();

  const payload = {
    question: questionInput.value.trim(),
    urls: urlsInput.value
      .split(/\r?\n/)
      .map((url) => url.trim())
      .filter(Boolean),
    result_count: Number(resultCountInput.value || 5),
    top_k: Number(topKInput.value || 5),
    use_reranker: rerankerInput.checked
  };

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Request failed.");
    }
    renderResult(data);
    requestState.textContent = "Complete";
  } catch (error) {
    renderError(error.message);
  } finally {
    setLoading(false);
  }
});

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    runtimeStatus.textContent = data.llm_enabled ? "LLM answers enabled" : "Local fallback mode";
  } catch {
    runtimeStatus.textContent = "Runtime unavailable";
  }
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  requestState.textContent = isLoading ? "Running" : requestState.textContent;
  requestState.classList.toggle("loading", isLoading);
  requestState.classList.remove("error");
}

function clearError() {
  answerBody.classList.remove("empty-state");
}

function renderResult(data) {
  answerTitle.textContent = data.question || "Answer";
  answerBody.textContent = data.answer || "No answer returned.";
  answerBody.classList.toggle("empty-state", !data.answer);
  renderSources(data.sources || []);
  renderContext(data.retrieved || []);
}

function renderSources(sources) {
  sourceCount.textContent = String(sources.length);
  sourcesList.classList.toggle("empty-list", sources.length === 0);
  sourcesList.innerHTML = "";

  if (!sources.length) {
    sourcesList.textContent = "No sources returned.";
    return;
  }

  const fragment = document.createDocumentFragment();
  sources.forEach((source, index) => {
    const item = document.createElement("article");
    item.className = "source-item";

    const link = document.createElement("a");
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.textContent = `[${index + 1}] ${source.title || source.url}`;
    item.appendChild(link);

    if (source.snippet) {
      const snippet = document.createElement("p");
      snippet.textContent = source.snippet;
      item.appendChild(snippet);
    }

    fragment.appendChild(item);
  });
  sourcesList.appendChild(fragment);
}

function renderContext(chunks) {
  chunkCount.textContent = String(chunks.length);
  contextList.classList.toggle("empty-list", chunks.length === 0);
  contextList.innerHTML = "";

  if (!chunks.length) {
    contextList.textContent = "No chunks returned.";
    return;
  }

  const fragment = document.createDocumentFragment();
  chunks.forEach((chunk, index) => {
    const item = document.createElement("article");
    item.className = "chunk-item";

    const meta = document.createElement("div");
    meta.className = "chunk-meta";
    meta.appendChild(pill(`#${index + 1}`));
    meta.appendChild(pill(`score ${Number(chunk.score || 0).toFixed(3)}`));
    meta.appendChild(pill(`source ${chunk.source_rank}`));
    item.appendChild(meta);

    const heading = document.createElement("h4");
    heading.textContent = chunk.title || chunk.url;
    item.appendChild(heading);

    const text = document.createElement("p");
    text.textContent = truncate(chunk.text || "", 620);
    item.appendChild(text);

    fragment.appendChild(item);
  });
  contextList.appendChild(fragment);
}

function renderError(message) {
  requestState.textContent = "Error";
  requestState.classList.add("error");
  answerTitle.textContent = "Request failed";
  answerBody.textContent = message;
  answerBody.classList.remove("empty-state");
}

function pill(text) {
  const node = document.createElement("span");
  node.textContent = text;
  return node;
}

function truncate(text, maxLength) {
  if (text.length <= maxLength) {
    return text;
  }
  return `${text.slice(0, maxLength - 1).trim()}...`;
}

loadHealth();
