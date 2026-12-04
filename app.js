"use strict";

const $ = id => document.getElementById(id);
const views = ["train", "chat", "settings"];
const settingDefaults = {theme: "system", motion: "system", temperature: .4, limit: 32, topK: 8, effort: 2};
const MAX_FILE_BYTES = 2 * 1024 * 1024;
const DEMO = `User: Can I grow basil indoors?
Assistant: Yes. Use a sunny window and water when the top of the soil feels dry.

User: How do I water my basil?
Assistant: Water your basil when the soil starts to dry out. Let extra water drain.

User: What can I make for lunch?
Assistant: Try a hummus wrap with cucumber and lettuce. It takes about five minutes.

User: What is a quick lunch?
Assistant: Make a wrap with hummus and vegetables, or toast with scrambled eggs.

User: How should I prepare for a stream?
Assistant: Check your mic first, then test your scene and pick one thing to talk about.

User: Can you watch my stream?
Assistant: I can't watch it here. Tell me what you are streaming and I can help plan it.

User: What should I play on stream?
Assistant: Pick a game you enjoy talking about, then invite viewers to suggest a challenge.

User: What should I bring on a hike?
Assistant: Pack water, a snack, a map, and a light jacket.

User: How can I name my new project?
Assistant: Write down three short names and say them out loud. Pick the one you remember.

User: How do I study for a test?
Assistant: Practice answering questions without notes. Review the ones you missed.

User: Tell me a tiny story.
Assistant: A fox found a lost glove in the snow. It carried the glove home to keep its paws warm.

User: Write a short story about a boat.
Assistant: The little boat followed the moon across the lake and found its way back to shore.

User: Hi, how are you?
Assistant: I'm doing well. What are you working on today?

User: Hello there.
Assistant: Hi! What would you like to work on?

User: Can you help me?
Assistant: Sure. Tell me what you are trying to do and where you got stuck.

User: Thanks for the help.
Assistant: You're welcome. Have a good day!

User: What does the model learn?
Assistant: It learns which words are likely to come next from the examples you give it.

User: Where are my files saved?
Assistant: The model is saved in this browser on your device.
`;

function stored(key, fallback) {
    try { return JSON.parse(localStorage.getItem("numb-" + key)) ?? fallback; }
    catch { return fallback; }
}

function save(key, value) {
    try { localStorage.setItem("numb-" + key, JSON.stringify(value)); return true; }
    catch { return false; }
}

let options = {...settingDefaults, ...stored("settings", {})};
let models = [], trainWorker, chatWorker, working = false, playing = false;
let dbPromise;

function database() {
    if (!dbPromise) dbPromise = new Promise((resolve, reject) => {
        const request = indexedDB.open("numb-mobile-v1", 1);
        request.onupgradeneeded = () => request.result.createObjectStore("models", {keyPath: "id"});
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(new Error("Browser model storage is unavailable."));
    });
    return dbPromise;
}

async function operation(method, data) {
    const db = await database();
    return new Promise((resolve, reject) => {
        const tx = db.transaction("models", method === "getAll" ? "readonly" : "readwrite");
        const store = tx.objectStore("models");
        const request = data === undefined ? store[method]() : store[method](data);
        tx.oncomplete = () => resolve(request.result);
        tx.onabort = tx.onerror = () => reject(new Error("The browser couldn’t save or open the model."));
    });
}

function view() {
    const name = views.includes(location.hash.slice(1)) ? location.hash.slice(1) : "train";
    for (const id of views) {
        $(id).hidden = name !== id;
        const tab = document.querySelector('[data-view="' + id + '"]');
        if (id === name) tab.setAttribute("aria-current", "page");
        else tab.removeAttribute("aria-current");
    }
}

function setTheme() {
    document.documentElement.dataset.theme = options.theme;
    document.documentElement.dataset.motion = options.motion;
}

function selected() {
    return models.find(model => model.id === $("models").value);
}

function updateChat() {
    const model = selected();
    $("send").disabled = !model || playing;
    $("clear-chat").disabled = $("delete-model").disabled = !model || playing;
    $("model-details").textContent = model
        ? model.count + " examples · Epoch " + model.bestEpoch + " · " +
            (model.validationLoss == null ? "Training loss " + model.trainingLoss.toFixed(2)
                : "Best validation loss " + model.validationLoss.toFixed(2))
        : "Train a model to start chatting.";
    $("messages").replaceChildren();
    if (model) for (const entry of stored("chat-" + model.id, [])) addMessage(entry.role, entry.text, model.name);
}

function addMessage(role, text, name) {
    const article = document.createElement("article");
    const title = document.createElement("strong");
    const body = document.createElement("p");
    title.textContent = role === "user" ? "You" : name;
    body.textContent = text;
    article.append(title, body);
    $("messages").append(article);
    $("messages").scrollTop = $("messages").scrollHeight;
    return body;
}

async function reloadModels(id = $("models").value) {
    models = (await operation("getAll")).sort((a, b) => b.created - a.created);
    $("models").replaceChildren(...models.map(model => new Option(model.name, model.id)));
    if (models.some(model => model.id === id)) $("models").value = id;
    updateChat();
}

async function readFiles(input) {
    return (await Promise.all([...input.files].map(file => file.text()))).join("\n\n");
}

function trainBusy(value) {
    working = value;
    $("start").disabled = value;
    $("stop").hidden = !value;
}

$("example").onclick = () => {
    const form = $("train-form");
    form.elements.text.value = DEMO;
    if (!form.elements.name.value) form.elements.name.value = "NUMB Demo";
    form.elements.text.focus();
};

$("train-form").onsubmit = async event => {
    event.preventDefault();
    if (working) return;
    const button = $("training-status");
    trainBusy(true);
    try {
        const raw = Object.fromEntries(new FormData(event.currentTarget));
        if (!raw.name.trim()) throw new Error("Enter a model name.");
        const fileBytes = [...$("train-files").files, ...$("valid-files").files].reduce((n, file) => n + file.size, 0);
        if (fileBytes + new Blob([raw.text]).size > MAX_FILE_BYTES) throw new Error("Use up to 2 MiB of text per run on mobile.");
        const [fileText, validationText] = await Promise.all([readFiles($("train-files")), readFiles($("valid-files"))]);
        if (!working) return;
        const text = [raw.text, fileText].filter(Boolean).join("\n\n");
        if (!text.trim()) throw new Error("Paste training text or pick a file.");
        const settings = Object.fromEntries(["epochs", "rate", "width", "context", "vocab", "steps", "seed", "validation"]
            .map(key => [key, Number(raw[key])]));
        trainWorker = new Worker("worker.js");
        $("progress").hidden = false;
        $("progress").value = 0;
        button.textContent = "Reading examples…";
        const finish = message => {
            trainWorker?.terminate();
            trainWorker = null;
            trainBusy(false);
            button.textContent = message;
        };
        trainWorker.onerror = () => finish("The browser couldn’t start the training worker.");
        trainWorker.onmessage = async ({data}) => {
            if (data.kind === "error") finish(data.message);
            if (data.kind === "progress") {
                $("progress").value = data.fraction;
                button.textContent = "Epoch " + data.epoch + " of " + data.total + " · " + data.step + " updates" +
                    (data.trainingLoss === undefined ? "" : " · loss " + data.trainingLoss.toFixed(2)) +
                    (data.validationLoss == null ? "" : " · validation " + data.validationLoss.toFixed(2));
            }
            if (data.kind === "trained") {
                $("stop").disabled = true;
                try {
                    const id = crypto.randomUUID();
                    await operation("put", {...data.model, id, name: raw.name.trim(), created: Date.now()});
                    await reloadModels(id);
                    finish("Model saved. Open Models & chat to try it.");
                } catch (error) { finish(error.message); }
                finally { $("stop").disabled = false; }
            }
        };
        trainWorker.postMessage({kind: "train", text, validationText, options: settings});
    } catch (error) {
        button.textContent = error.message;
        trainBusy(false);
    }
};

$("stop").onclick = () => {
    trainWorker?.terminate();
    trainWorker = null;
    trainBusy(false);
    $("training-status").textContent = "Training stopped before saving.";
};

$("models").onchange = () => { $("chat-status").textContent = ""; updateChat(); };
$("clear-chat").onclick = () => {
    const model = selected();
    if (model) save("chat-" + model.id, []);
    updateChat();
};
$("delete-model").onclick = async () => {
    const model = selected();
    if (!model || !confirm("Delete this model and its chat from this browser?")) return;
    try {
        await operation("delete", model.id);
        localStorage.removeItem("numb-chat-" + model.id);
        await reloadModels();
    } catch (error) { $("chat-status").textContent = error.message; }
};

$("chat-form").onsubmit = event => {
    event.preventDefault();
    const model = selected();
    const input = $("prompt");
    const prompt = input.value.trim();
    if (!model || !prompt || playing) return;
    playing = true;
    updateChat();
    const status = $("chat-status");
    status.textContent = model.name + " is generating…";
    const finish = message => {
        chatWorker?.terminate();
        chatWorker = null;
        playing = false;
        status.textContent = message || "";
        updateChat();
    };
    try {
        chatWorker = new Worker("worker.js");
        chatWorker.onerror = () => finish("The browser couldn’t start the chat worker.");
        chatWorker.onmessage = ({data}) => {
            if (data.kind === "error") return finish(data.message);
            if (data.kind === "reply") {
                const text = data.chunks.join("") || "This model didn't produce text for that prompt.";
                const history = stored("chat-" + model.id, []);
                const saved = save("chat-" + model.id, [...history.slice(-48), {role: "user", text: prompt},
                    {role: "assistant", text}]);
                if (input.value.trim() === prompt) input.value = "";
                finish(saved ? "" : "Browser storage is full. This reply wasn’t saved.");
                if (!saved && selected()?.id === model.id) {
                    addMessage("user", prompt, model.name);
                    addMessage("assistant", text, model.name);
                }
            }
        };
        chatWorker.postMessage({kind: "generate", model, prompt, options});
    } catch (error) { finish(error.message); }
};

const settings = $("settings-form");
for (const [key, value] of Object.entries(options)) if (settings.elements[key]) settings.elements[key].value = value;
settings.onsubmit = event => {
    event.preventDefault();
    const {theme, motion, ...numbers} = Object.fromEntries(new FormData(settings));
    options = {theme, motion, ...Object.fromEntries(Object.entries(numbers).map(([key, value]) => [key, Number(value)]))};
    setTheme();
    $("settings-status").textContent = save("settings", options) ? "Settings saved." : "Settings won’t persist after closing this tab.";
};
setTheme();
view();
window.addEventListener("hashchange", view);
reloadModels().catch(error => { $("model-details").textContent = error.message; });
