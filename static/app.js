const state = {
  routes: [],
  currentRoute: null,
  currentStopLabel: "",
};

const elements = {
  apiStatus: document.querySelector("#apiStatus"),
  routeSelect: document.querySelector("#routeSelect"),
  stopSelect: document.querySelector("#stopSelect"),
  modelSelect: document.querySelector("#modelSelect"),
  form: document.querySelector("#predictionForm"),
  arrivalTime: document.querySelector("#arrivalTime"),
  resultMeta: document.querySelector("#resultMeta"),
  baseTime: document.querySelector("#baseTime"),
  selectedModel: document.querySelector("#selectedModel"),
  routeStops: document.querySelector("#routeStops"),
  routeObservations: document.querySelector("#routeObservations"),
  selectedRoute: document.querySelector("#selectedRoute"),
  selectedStop: document.querySelector("#selectedStop"),
  breakdownList: document.querySelector("#breakdownList"),
};

function setStatus(text, mode = "") {
  elements.apiStatus.textContent = text;
  elements.apiStatus.className = `status-pill ${mode}`.trim();
}

function option(label, value) {
  const item = document.createElement("option");
  item.textContent = label;
  item.value = value;
  return item;
}

function clearSelect(select, placeholder, disabled = true) {
  select.innerHTML = "";
  select.appendChild(option(placeholder, ""));
  select.disabled = disabled;
}

function populateSelect(select, items, placeholder, disabled = false) {
  clearSelect(select, placeholder, disabled);
  items.forEach((item) => select.appendChild(option(item.label, item.value)));
}

function selectedRouteKey() {
  return state.currentRoute ? state.currentRoute.key : "";
}

function setRouteSummary(route) {
  elements.selectedRoute.textContent = route ? route.route_name : "Not selected";
  elements.routeStops.textContent = route ? route.stops : "--";
  elements.routeObservations.textContent = route ? route.observations : "--";
}

function setStopSummary(label) {
  state.currentStopLabel = label || "";
  elements.selectedStop.textContent = label || "No stop selected";
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "Request failed");
  }
  return payload;
}

async function loadOptions() {
  setStatus("Connecting");
  const data = await fetchJson("/api/options");
  state.routes = data.routes || [];
  state.currentRoute = null;
  setRouteSummary(null);
  setStopSummary("");

  populateSelect(
    elements.routeSelect,
    state.routes.map((route) => ({ label: route.route_name, value: route.key })),
    "Select route"
  );
  populateSelect(elements.modelSelect, data.models || [], "Select model");
  elements.modelSelect.value = "regression";
  clearSelect(elements.stopSelect, "Select route first");
  setStatus("Ready", "ready");
}

async function loadStops(routeKey) {
  clearSelect(elements.stopSelect, "Loading stops");
  const route = state.routes.find((item) => item.key === routeKey);
  state.currentRoute = route || null;
  setRouteSummary(route);
  setStopSummary("");

  if (!route) return;

  const data = await fetchJson(`/api/stops?route_key=${encodeURIComponent(routeKey)}`);
  populateSelect(
    elements.stopSelect,
    (data.stops || []).map((stop) => ({ label: stop.label, value: stop.bus_stop })),
    "Select stop"
  );
}

function renderBreakdown(predictions) {
  elements.breakdownList.innerHTML = "";

  predictions.forEach((item) => {
    const row = document.createElement("div");
    row.className = "breakdown-item";
    row.innerHTML = `
      <span>${item.model}</span>
      <strong>${item.time}</strong>
      <small>${Math.round(item.seconds_since_midnight).toLocaleString()} seconds</small>
    `;
    elements.breakdownList.appendChild(row);
  });
}

function renderPrediction(data) {
  const prediction = data.prediction;
  const input = data.input;

  elements.arrivalTime.textContent = prediction.time;
  elements.baseTime.textContent = prediction.time;
  elements.selectedModel.textContent = input.model;
  elements.resultMeta.textContent = `Route ${input.trip_id}, stop ${input.bus_stop}`;
  setRouteSummary(state.currentRoute);
  renderBreakdown(data.model_predictions || []);
}

elements.routeSelect.addEventListener("change", async (event) => {
  const routeKey = event.target.value;
  clearSelect(elements.stopSelect, "Select route first");
  state.currentRoute = null;
  setRouteSummary(null);
  setStopSummary("");

  if (!routeKey) return;

  try {
    setStatus("Loading");
    await loadStops(routeKey);
    setStatus("Ready", "ready");
  } catch (error) {
    setStatus("Route error", "error");
    clearSelect(elements.stopSelect, error.message);
  }
});

elements.stopSelect.addEventListener("change", (event) => {
  const selected = event.target.selectedOptions[0];
  setStopSummary(selected && selected.value ? selected.textContent : "");
});

elements.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = elements.form.querySelector(".primary-action");
  button.disabled = true;
  button.textContent = "Predicting";
  setStatus("Predicting");

  try {
    const payload = {
      route_key: selectedRouteKey(),
      bus_stop: Number(elements.stopSelect.value),
      model: elements.modelSelect.value,
    };
    const data = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderPrediction(data);
    setStatus("Ready", "ready");
  } catch (error) {
    setStatus("Error", "error");
    elements.resultMeta.textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "Predict arrival";
  }
});

loadOptions().catch((error) => {
  setStatus("Offline", "error");
  clearSelect(elements.routeSelect, "API unavailable");
  clearSelect(elements.stopSelect, "API unavailable");
  elements.resultMeta.textContent = error.message;
});
