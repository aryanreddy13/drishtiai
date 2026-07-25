const fileInput = document.getElementById("fileInput");
const browseButton = document.getElementById("browseButton");
const dropArea = document.getElementById("dropArea");

const previewSection = document.getElementById("previewSection");
const previewContainer = document.getElementById("previewContainer");

const analyseButton = document.getElementById("analyseButton");

const loadingSection = document.getElementById("loadingSection");
const resultSection = document.getElementById("resultSection");

let selectedFile = null;

// ----------------------------------------------------
// BROWSE
// ----------------------------------------------------

browseButton.addEventListener("click", () => {
  fileInput.click();
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    selectedFile = fileInput.files[0];

    showPreview(selectedFile);
  }
});

// ----------------------------------------------------
// DRAG AND DROP
// ----------------------------------------------------

dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();

  dropArea.classList.add("dragover");
});

dropArea.addEventListener("dragleave", () => {
  dropArea.classList.remove("dragover");
});

dropArea.addEventListener("drop", (event) => {
  event.preventDefault();

  dropArea.classList.remove("dragover");

  if (event.dataTransfer.files.length > 0) {
    selectedFile = event.dataTransfer.files[0];

    showPreview(selectedFile);
  }
});

// ----------------------------------------------------
// PREVIEW
// ----------------------------------------------------

function showPreview(file) {
  previewContainer.innerHTML = "";

  const url = URL.createObjectURL(file);

  if (file.type.startsWith("image")) {
    const image = document.createElement("img");

    image.src = url;

    previewContainer.appendChild(image);
  } else if (file.type.startsWith("video")) {
    const video = document.createElement("video");

    video.src = url;

    video.controls = true;

    previewContainer.appendChild(video);
  } else {
    alert("Please select an image or video.");

    return;
  }

  previewSection.classList.remove("hidden");

  resultSection.classList.add("hidden");
}

// ----------------------------------------------------
// ANALYSE
// ----------------------------------------------------

analyseButton.addEventListener("click", async () => {
  if (!selectedFile) {
    alert("Please select a file first.");

    return;
  }

  const formData = new FormData();

  formData.append("file", selectedFile);

  previewSection.classList.add("hidden");

  loadingSection.classList.remove("hidden");

  resultSection.classList.add("hidden");

  try {
    const response = await fetch("/upload", {
      method: "POST",

      body: formData,
    });

    const data = await response.json();

    if (!data.success) {
      throw new Error(data.error);
    }

    displayResults(data);
  } catch (error) {
    alert("Analysis failed: " + error.message);

    previewSection.classList.remove("hidden");
  } finally {
    loadingSection.classList.add("hidden");
  }
});

// ----------------------------------------------------
// DISPLAY RESULTS
// ----------------------------------------------------

function displayResults(data) {
  resultSection.classList.remove("hidden");

  const statusCard = document.getElementById("statusCard");

  const statusText = document.getElementById("statusText");

  const statusDescription = document.getElementById("statusDescription");

  const cheatingDetected = data.analysis.cheating_detected;

  if (cheatingDetected) {
    statusCard.className = "status-card danger";

    statusText.textContent = "⚠ Suspicious Activity Detected";

    statusDescription.textContent =
      "The AI model detected behaviour that may indicate cheating.";
  } else {
    statusCard.className = "status-card safe";

    statusText.textContent = "✓ No Suspicious Activity Detected";

    statusDescription.textContent =
      "No cheating-related objects or behaviour were detected.";
  }

  displayMedia(data);

  displaySummary(data);
}

// ----------------------------------------------------
// DISPLAY MEDIA
// ----------------------------------------------------

function displayMedia(data) {

    const original =
        document.getElementById("originalMedia");

    const result =
        document.getElementById("resultMedia");

    original.innerHTML = "";
    result.innerHTML = "";

    if (data.type === "image") {

        original.innerHTML = `
            <img src="${data.original}?t=${Date.now()}">
        `;

        result.innerHTML = `
            <img src="${data.result}?t=${Date.now()}">
        `;

    }

    else if (data.type === "video") {

        original.innerHTML = `
            <video controls preload="metadata">
                <source src="${data.original}?t=${Date.now()}" type="video/mp4">
                Your browser does not support video playback.
            </video>
        `;

        result.innerHTML = `
            <video controls preload="metadata">
                <source src="${data.result}?t=${Date.now()}" type="video/mp4">
                Your browser does not support video playback.
            </video>
        `;
    }
}

// ----------------------------------------------------
// SUMMARY
// ----------------------------------------------------

function displaySummary(data) {
  const container = document.getElementById("detectionSummary");

  container.innerHTML = "";

  // IMAGE
  if (data.type === "image") {
    const detections = data.analysis.detections;

    if (detections.length === 0) {
      container.innerHTML = "<p>No objects detected.</p>";

      return;
    }

    detections.forEach((detection) => {
      const item = document.createElement("div");

      item.className = "detection-item";

      const confidence = (detection.confidence * 100).toFixed(1);

      item.innerHTML = `

                <span>
                    ${detection.class}
                </span>

                <span class="${detection.suspicious ? "suspicious" : "normal"}">

                    ${confidence}%

                    ${detection.suspicious ? " — Suspicious" : ""}

                </span>
            `;

      container.appendChild(item);
    });
  }

  // VIDEO
  else {
    container.innerHTML = `

            <div class="detection-item">

                <span>
                    Frames processed
                </span>

                <strong>
                    ${data.analysis.frames_processed}
                </strong>

            </div>


            <div class="detection-item">

                <span>
                    Suspicious frames
                </span>

                <strong class="suspicious">
                    ${data.analysis.suspicious_frames}
                </strong>

            </div>
        `;
  }
}
