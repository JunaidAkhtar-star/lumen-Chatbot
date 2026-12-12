(() => {
  const $ = (selector) => document.querySelector(selector);
  const state = {
    session: null,
    sessions: [],
    files: [],
    busy: false,
    controller: null,
    hasGeminiKey: false,
  };

  const providerSelect = $("#providerSelect");
  const modelSelect = $("#modelSelect");
  const modeSelect = $("#modeSelect");
  const promptInput = $("#promptInput");
  const conversation = $("#conversation");
  const messageList = $("#messageList");
  const welcome = $("#welcome");
  const fileInput = $("#fileInput");
  const sendButton = $("#sendButton");
  const webToggle = $("#webToggle");
  const webDot = $("#webDot");

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[char]);
  }

  function inlineMarkdown(value) {
    let text = escapeHtml(value);
    text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    return text;
  }

  function renderMarkdown(markdown) {
    const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
    const output = [];
    let paragraph = [];
    let list = [];
    let code = null;

    const flushParagraph = () => {
      if (paragraph.length) {
        output.push(`<p>${paragraph.map(inlineMarkdown).join("<br>")}</p>`);
        paragraph = [];
      }
    };
    const flushList = () => {
      if (list.length) {
        output.push(`<ul>${list.map((item) => `<li>${inlineMarkdown(item)}</li>`).join("")}</ul>`);
        list = [];
      }
    };

    for (const line of lines) {
      if (line.startsWith("```")) {
        flushParagraph();
        flushList();
        if (code === null) {
          code = [];
        } else {
          output.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
          code = null;
        }
        continue;
      }
      if (code !== null) {
        code.push(line);
        continue;
      }
      const heading = line.match(/^(#{1,3})\s+(.+)$/);
      const bullet = line.match(/^\s*[-*]\s+(.+)$/);
      const quote = line.match(/^\s*&gt;\s?(.*)$/);
      if (heading) {
        flushParagraph();
        flushList();
        const level = heading[1].length;
        output.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
      } else if (bullet) {
        flushParagraph();
        list.push(bullet[1]);
      } else if (quote) {
        flushParagraph();
        flushList();
        output.push(`<blockquote>${inlineMarkdown(quote[1])}</blockquote>`);
      } else if (!line.trim()) {
        flushParagraph();
        flushList();
      } else {
        flushList();
        paragraph.push(line);
      }
    }
    if (code !== null) output.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
    flushParagraph();
    flushList();
    return output.join("");
  }

  function toast(message, error = false) {
    const item = document.createElement("div");
    item.className = `toast${error ? " error" : ""}`;
    item.textContent = message;
    $("#toastRegion").append(item);
    window.setTimeout(() => item.remove(), 4800);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let message = `Request failed (${response.status}).`;
      try {
        const body = await response.json();
        message = body.detail || message;
      } catch {
        // Keep the HTTP status message when the response is not JSON.
      }
      throw new Error(message);
    }
    if (response.status === 204) return null;
    return response.json();
  }

  function setConnection(ok, message) {
    const dot = $(".local-status .status-pulse");
    dot.classList.toggle("offline", !ok);
    $("#connectionLabel").textContent = message;
    $(".topbar-local .status-pulse").classList.toggle("offline", !ok);
  }

  function addOption(select, value, label) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    select.append(option);
  }

  async function loadModels(preferred) {
    const provider = providerSelect.value;
    const fallbacks = provider === "ollama"
      ? ["llama3.2"]
      : ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"];
    modelSelect.replaceChildren();
    modelSelect.disabled = true;
    const loadingModel = preferred || fallbacks[0];
    addOption(modelSelect, loadingModel, `${loadingModel} · loading`);
    modelSelect.value = loadingModel;
    try {
      const result = await api(`/api/models?provider=${encodeURIComponent(provider)}`);
      const models = result.models || [];
      modelSelect.replaceChildren();
      if (provider === "ollama" && !models.length) {
        addOption(modelSelect, "llama3.2", "No model found · llama3.2");
        modelSelect.value = "llama3.2";
        modelSelect.disabled = false;
        toast("Ollama is running, but no model is installed. Run: ollama pull llama3.2", true);
        return false;
      }
      const choices = models.map((model) => ({
        value: model.name,
        label: model.display_name && model.display_name !== model.name
          ? `${model.display_name} · ${model.name}` : model.name,
      }));
      if (!choices.length) {
        fallbacks.forEach((value) => choices.push({ value, label: value }));
      }
      choices.forEach((choice) => addOption(modelSelect, choice.value, choice.label));
      const selected = choices.find((choice) => choice.value === preferred)
        || choices[0];
      if (selected) modelSelect.value = selected.value;
      modelSelect.disabled = false;
      if (result.error) toast(result.error, true);
      return true;
    } catch (error) {
      modelSelect.replaceChildren();
      fallbacks.forEach((value) => addOption(modelSelect, value, value));
      modelSelect.value = preferred && fallbacks.includes(preferred) ? preferred : fallbacks[0];
      modelSelect.disabled = false;
      if (provider === "ollama") {
        setConnection(false, "Ollama not connected");
        toast(error.message, true);
      } else if (state.hasGeminiKey) {
        toast(error.message, true);
      }
      return provider !== "ollama";
    }
  }

  function renderSessions() {
    const list = $("#sessionList");
    list.replaceChildren();
    $("#emptySessions").hidden = state.sessions.length > 0;
    for (const session of state.sessions) {
      const row = document.createElement("div");
      row.className = `session-item${session.name === state.session ? " active" : ""}`;
      row.title = session.preview || session.name;
      const open = document.createElement("button");
      open.className = "session-open";
      open.type = "button";
      open.innerHTML = `<span class="session-glyph">◌</span><span class="session-name">${escapeHtml(session.preview || session.name)}</span>`;
      open.addEventListener("click", () => loadSession(session.name));
      row.append(open);
      const remove = document.createElement("button");
      remove.className = "session-delete";
      remove.type = "button";
      remove.textContent = "×";
      remove.title = "Delete conversation";
      remove.setAttribute("aria-label", `Delete ${session.name}`);
      remove.addEventListener("click", async (event) => {
        event.stopPropagation();
        if (!window.confirm("Delete this conversation? This cannot be undone.")) return;
        try {
          await api(`/api/sessions/${encodeURIComponent(session.name)}`, { method: "DELETE" });
          if (state.session === session.name) startNewChat(false);
          await refreshSessions();
        } catch (error) {
          toast(error.message, true);
        }
      });
      row.append(remove);
      list.append(row);
    }
  }

  async function refreshSessions() {
    try {
      state.sessions = await api("/api/sessions");
      renderSessions();
    } catch (error) {
      toast(error.message, true);
    }
  }

  function updateTitle(title) {
    $("#chatTitle").textContent = title || "New conversation";
  }

  function clearConversation() {
    messageList.replaceChildren();
    welcome.hidden = false;
    updateTitle("New conversation");
    conversation.scrollTop = 0;
  }

  async function startNewChat(createOnServer = true) {
    state.session = null;
    clearConversation();
    renderSessions();
    promptInput.focus();
    $("#sidebar").classList.remove("open");
    if (createOnServer) {
      try {
        const result = await api("/api/sessions", { method: "POST" });
        state.session = result.name;
        updateTitle("New conversation");
        await refreshSessions();
      } catch (error) {
        toast(error.message, true);
      }
    }
  }

  function appendMessage({ role, text = "", attachments = [], sources = [], pending = false }) {
    welcome.hidden = true;
    const message = document.createElement("article");
    message.className = `message ${role}`;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "Y" : "L";
    const content = document.createElement("div");
    content.className = "message-content";
    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = role === "user" ? "YOU" : "LUMEN";
    const body = document.createElement("div");
    body.className = "message-text";
    if (pending) {
      body.innerHTML = '<span class="typing-indicator"><i></i><i></i><i></i></span>';
    } else {
      body.innerHTML = renderMarkdown(text);
    }
    content.append(label, body);
    if (attachments.length) {
      const files = document.createElement("div");
      files.className = "message-files";
      files.textContent = `Attached: ${attachments.join(", ")}`;
      content.append(files);
    }
    const sourceTray = document.createElement("div");
    sourceTray.className = "message-sources";
    content.append(sourceTray);
    message.append(avatar, content);
    messageList.append(message);
    conversation.scrollTop = conversation.scrollHeight;
    return {
      message,
      body,
      setText(value) { body.innerHTML = renderMarkdown(value); },
      setStatus(value) {
        label.textContent = value.toUpperCase();
        body.innerHTML = `<span class="typing-indicator"><i></i><i></i><i></i></span> ${escapeHtml(value)}`;
      },
      setGenerating() { label.textContent = "LUMEN"; },
      setError(value) {
        body.className = "message-error";
        body.textContent = value;
      },
      setSources(items) {
        sourceTray.replaceChildren();
        for (const source of items || []) {
          if (!/^https?:\/\//i.test(source.url || "")) continue;
          const link = document.createElement("a");
          link.className = "source-chip";
          link.href = source.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = source.title || source.url;
          link.title = source.url;
          sourceTray.append(link);
        }
      },
    };
  }

  async function loadSession(name) {
    try {
      const session = await api(`/api/sessions/${encodeURIComponent(name)}`);
      state.session = session.name;
      messageList.replaceChildren();
      welcome.hidden = session.messages.length > 0;
      updateTitle(session.messages.find((item) => item.role === "user")?.text?.slice(0, 42) || session.name);
      for (const item of session.messages) {
        appendMessage({
          role: item.role === "user" ? "user" : "assistant",
          text: item.text,
          attachments: item.attachments,
          sources: item.sources,
        }).setSources(item.sources);
      }
      if (session.metadata?.provider) {
        providerSelect.value = session.metadata.provider;
        await loadModels(session.metadata.model);
      }
      if (session.metadata?.mode) modeSelect.value = session.metadata.mode;
      webToggle.checked = providerSelect.value === "ollama";
      webDot.style.opacity = webToggle.checked ? "1" : "0";
      renderSessions();
      conversation.scrollTop = conversation.scrollHeight;
      $("#sidebar").classList.remove("open");
    } catch (error) {
      toast(error.message, true);
    }
  }

  function readFile(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const data = String(reader.result || "");
        resolve({
          name: file.name,
          mime_type: file.type || "application/octet-stream",
          data_base64: data.slice(data.indexOf(",") + 1),
        });
      };
      reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
      reader.readAsDataURL(file);
    });
  }

  function renderAttachments() {
    const tray = $("#attachmentTray");
    tray.replaceChildren();
    state.files.forEach((file, index) => {
      const chip = document.createElement("div");
      chip.className = "attachment-chip";
      chip.innerHTML = `<span>▧ ${escapeHtml(file.name)}</span>`;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove ${file.name}`);
      remove.addEventListener("click", () => {
        state.files.splice(index, 1);
        renderAttachments();
      });
      chip.append(remove);
      tray.append(chip);
    });
  }

  async function sendMessage(event) {
    event.preventDefault();
    if (state.busy) return;
    const prompt = promptInput.value.trim();
    if (!prompt && !state.files.length) return;
    if (state.files.length > 10) {
      toast("Attach up to 10 files per message.", true);
      return;
    }
    const files = [...state.files];
    const attachments = [];
    try {
      for (const file of files) attachments.push(await readFile(file));
    } catch (error) {
      toast(error.message, true);
      return;
    }

    if (!state.session) {
      try {
        const created = await api("/api/sessions", { method: "POST" });
        state.session = created.name;
      } catch (error) {
        toast(error.message, true);
        return;
      }
    }

    appendMessage({
      role: "user",
      text: prompt || "Please analyze the attached file(s).",
      attachments: files.map((file) => file.name),
    });
    const assistant = appendMessage({ role: "assistant", pending: true });
    promptInput.value = "";
    promptInput.style.height = "auto";
    state.files = [];
    renderAttachments();
    state.busy = true;
    sendButton.disabled = true;
    sendButton.title = "Sending…";

    const body = {
      session: state.session,
      prompt: prompt || "Please analyze the attached file(s).",
      provider: providerSelect.value,
      model: modelSelect.value || (providerSelect.value === "ollama" ? "llama3.2" : "gemini-3.6-flash"),
      mode: modeSelect.value || "general",
      web_search: webToggle.checked,
      attachments,
    };

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify(body),
        signal: state.controller?.signal,
      });
      if (!response.ok) {
        let detail = `Request failed (${response.status}).`;
        try { detail = (await response.json()).detail || detail; } catch {}
        throw new Error(detail);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let answer = "";
      let gotDone = false;

      const consume = (rawEvent) => {
        if (!rawEvent.trim()) return;
        let eventName = "message";
        const dataLines = [];
        for (const line of rawEvent.split(/\r?\n/)) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) return;
        const data = JSON.parse(dataLines.join("\n"));
        if (eventName === "delta") {
          answer += data.text || "";
          assistant.setGenerating();
          assistant.setText(answer);
          conversation.scrollTop = conversation.scrollHeight;
        } else if (eventName === "status") {
          assistant.setStatus(data.message || "Working…");
        } else if (eventName === "done") {
          gotDone = true;
          assistant.setSources(data.sources || []);
          if (data.interrupted) toast("Response interrupted.");
        } else if (eventName === "error") {
          assistant.setError(data.message || "The response failed.");
          gotDone = true;
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() || "";
        events.forEach(consume);
        if (done) break;
      }
      if (buffer.trim()) consume(buffer);
      if (!gotDone) assistant.setError("The connection ended before Lumen finished responding.");
      await refreshSessions();
      updateTitle(prompt.slice(0, 42) || "Attached files");
      setConnection(true, providerSelect.value === "ollama" ? "Ollama connected" : "Gemini ready");
    } catch (error) {
      assistant.setError(error.name === "AbortError" ? "Response stopped." : error.message);
      if (providerSelect.value === "ollama") setConnection(false, "Ollama not connected");
    } finally {
      state.busy = false;
      sendButton.disabled = false;
      sendButton.title = "Send message";
      promptInput.focus();
    }
  }

  async function initialize() {
    try {
      const status = await api("/api/status");
      state.hasGeminiKey = status.has_gemini_key;
      providerSelect.value = status.default_provider;
      modeSelect.replaceChildren();
      for (const mode of status.modes) addOption(modeSelect, mode.id, mode.label);
      webToggle.checked = status.default_provider === "ollama";
      webDot.style.opacity = webToggle.checked ? "1" : "0";
      const modelsAvailable = await loadModels(status.default_model);
      const ready = status.default_provider === "ollama"
        ? modelsAvailable : status.has_gemini_key;
      setConnection(
        ready,
        status.default_provider === "ollama"
          ? ready ? "Ollama connected" : "Ollama offline or no model"
          : status.has_gemini_key ? "Gemini ready" : "Add GEMINI_API_KEY to .env",
      );
      await refreshSessions();
    } catch (error) {
      setConnection(false, "Web service unavailable");
      toast(error.message, true);
    }
  }

  $("#chatForm").addEventListener("submit", sendMessage);
  promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto";
    promptInput.style.height = `${Math.min(promptInput.scrollHeight, 180)}px`;
  });
  promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $("#chatForm").requestSubmit();
    }
  });
  $("#newChat").addEventListener("click", () => startNewChat(true));
  $("#refreshSessions").addEventListener("click", refreshSessions);
  $("#attachButton").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const newFiles = Array.from(fileInput.files || []);
    state.files.push(...newFiles);
    fileInput.value = "";
    renderAttachments();
  });
  providerSelect.addEventListener("change", async () => {
    webToggle.checked = providerSelect.value === "ollama";
    webDot.style.opacity = webToggle.checked ? "1" : "0";
    const modelsAvailable = await loadModels();
    const ready = providerSelect.value === "ollama"
      ? modelsAvailable : state.hasGeminiKey;
    setConnection(
      ready,
      providerSelect.value === "ollama"
        ? ready ? "Ollama connected" : "Ollama offline or no model"
        : state.hasGeminiKey ? "Gemini ready" : "Add GEMINI_API_KEY to .env",
    );
  });
  modelSelect.addEventListener("change", () => {
    const selected = modelSelect.options[modelSelect.selectedIndex];
    if (selected) modelSelect.title = selected.textContent;
  });
  webToggle.addEventListener("change", () => {
    webDot.style.opacity = webToggle.checked ? "1" : "0";
  });
  $("#suggestionGrid")?.addEventListener("click", (event) => {
    const button = event.target.closest("[data-prompt]");
    if (button) promptInput.value = button.dataset.prompt;
  });
  document.querySelectorAll(".suggestion-card").forEach((button) => {
    button.addEventListener("click", () => {
      promptInput.value = button.dataset.prompt || "";
      promptInput.focus();
      promptInput.dispatchEvent(new Event("input"));
    });
  });
  $("#openSidebar").addEventListener("click", () => $("#sidebar").classList.add("open"));
  $("#closeSidebar").addEventListener("click", () => $("#sidebar").classList.remove("open"));
  $("#themeToggle").addEventListener("click", () => {
    document.body.classList.toggle("dark");
    localStorage.setItem("lumen-theme", document.body.classList.contains("dark") ? "dark" : "light");
  });
  if (localStorage.getItem("lumen-theme") === "dark") document.body.classList.add("dark");
  window.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      startNewChat(true);
    }
    if (event.key === "Escape") $("#sidebar").classList.remove("open");
  });

  initialize();
})();
