(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const preview = document.getElementById("preview");
  const prompt = document.getElementById("dropzone-prompt");
  const chooseBtn = document.getElementById("choose-btn");
  const cameraInput = document.getElementById("camera-input");
  const cameraBtn = document.getElementById("camera-btn");
  const demoBtn = document.getElementById("demo-btn");
  const statusEl = document.getElementById("status");
  const resultEl = document.getElementById("result");

  const demoAvailable = !demoBtn.disabled;
  let busy = false;

  // ----- Input handling -----

  chooseBtn.addEventListener("click", () => fileInput.click());
  cameraBtn.addEventListener("click", () => cameraInput.click());

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  [fileInput, cameraInput].forEach((input) =>
    input.addEventListener("change", () => {
      if (input.files.length) handleFile(input.files[0]);
      input.value = ""; // allow re-selecting the same file
    })
  );

  ["dragenter", "dragover"].forEach((type) =>
    dropzone.addEventListener(type, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((type) =>
    dropzone.addEventListener(type, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // Stop the browser from navigating to a file dropped outside the zone.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  demoBtn.addEventListener("click", async () => {
    if (busy) return;
    setBusy(true, "Classifying a random demo image…");
    try {
      const data = await requestJSON("/api/demo");
      showPreview(data.image_url);
      showResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
    }
  });

  async function handleFile(file) {
    if (busy) return;
    if (!file.type.startsWith("image/")) {
      showError("Please choose an image file.");
      return;
    }
    showPreview(URL.createObjectURL(file));
    setBusy(true, "Classifying…");
    try {
      const body = new FormData();
      body.append("image", file);
      const data = await requestJSON("/api/classify", { method: "POST", body });
      showResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
    }
  }

  // ----- Helpers -----

  async function requestJSON(url, options) {
    const res = await fetch(url, options);
    let data;
    try {
      data = await res.json();
    } catch {
      throw new Error(`Server returned an unexpected response (${res.status}).`);
    }
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
    return data;
  }

  function showPreview(src) {
    if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src = src;
    preview.hidden = false;
    prompt.hidden = true;
  }

  function setBusy(isBusy, message) {
    busy = isBusy;
    chooseBtn.disabled = isBusy;
    cameraBtn.disabled = isBusy;
    demoBtn.disabled = isBusy || !demoAvailable;
    if (isBusy) {
      resultEl.hidden = true;
      statusEl.className = "notice";
      statusEl.textContent = message;
      statusEl.hidden = false;
    } else if (!statusEl.classList.contains("error")) {
      statusEl.hidden = true;
    }
  }

  function showError(message) {
    resultEl.hidden = true;
    statusEl.className = "notice error";
    statusEl.textContent = message;
    statusEl.hidden = false;
  }

  const pct = (p) => `${(p * 100).toFixed(1)}%`;

  function showResult({ prediction, probabilities, actual }) {
    document.getElementById("result-name").textContent = prediction.name;
    document.getElementById("result-confidence").textContent = `${pct(prediction.confidence)} confidence`;

    const badge = document.getElementById("result-danger");
    badge.textContent = prediction.dangerous ? "Dangerous" : "Not dangerous";
    badge.className = `badge ${prediction.dangerous ? "dangerous" : "safe"}`;

    const actualEl = document.getElementById("result-actual");
    if (actual) {
      const correct = actual.class_id === prediction.class_id;
      actualEl.textContent = `Actual: ${actual.name} — ${correct ? "correct" : "incorrect"}`;
      actualEl.className = `actual ${correct ? "correct" : "incorrect"}`;
      actualEl.hidden = false;
    } else {
      actualEl.hidden = true;
    }

    const list = document.getElementById("prob-list");
    list.replaceChildren(
      ...probabilities.map((c, i) => {
        const li = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = c.name + (c.dangerous ? " ⚠" : "");
        if (i === 0) name.className = "top";
        const bar = document.createElement("div");
        bar.className = "bar";
        const fill = document.createElement("span");
        fill.style.width = pct(c.confidence);
        if (c.dangerous) fill.className = "dangerous";
        bar.append(fill);
        const value = document.createElement("span");
        value.className = "pct";
        value.textContent = pct(c.confidence);
        li.append(name, bar, value);
        return li;
      })
    );

    statusEl.hidden = true;
    resultEl.hidden = false;
  }
})();
