"use strict";

const specials = ["<unknown>", "<start>", "<reply>", "<end>"];
const [UNK, START, REPLY, END] = [0, 1, 2, 3];
const words = text => text.toLowerCase().match(/[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}\p{N}]+)*|[^\s]/gu) || [];

function randomSeed(seed) {
    let value = seed >>> 0;
    return () => {
        value = (Math.imul(value, 1664525) + 1013904223) >>> 0;
        return value / 4294967296;
    };
}

function shuffle(items, random) {
    for (let i = items.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [items[i], items[j]] = [items[j], items[i]];
    }
}

function examples(text) {
    const records = [];
    for (const block of text.split(/\n\s*\n/)) {
        const trimmed = block.trim();
        if (!trimmed) continue;
        const pairs = [...trimmed.matchAll(/^(?:user|q|prompt):[ \t]*(.+?)\s*\n(?:assistant|a|reply):[ \t]*([\s\S]*?)(?=\n(?:user|q|prompt):|$)/gim)];
        if (pairs.length) {
            for (const [, prompt, reply] of pairs) records.push([words(prompt).slice(-80), words(reply).slice(0, 160)]);
        } else {
            const tokens = words(trimmed);
            for (let at = 0; at + 2 < tokens.length; at += 100) {
                records.push([tokens.slice(at, at + 3), tokens.slice(at + 3, at + 100)]);
            }
        }
    }
    const seen = new Set();
    return records.filter(([p, a]) => {
        const key = p.join(" ") + "\0" + a.join(" ");
        if (!p.length || !a.length || seen.has(key)) return false;
        seen.add(key);
        return true;
    });
}

function dictionary(items, max) {
    const count = new Map();
    for (const [prefix, reply] of items) {
        for (const token of [...prefix, ...reply]) count.set(token, (count.get(token) || 0) + 1);
    }
    return [...specials, ...[...count.keys()].sort((a, b) => count.get(b) - count.get(a)).slice(0, max - specials.length)];
}

function inputs(items, ids, context) {
    const numeric = tokens => tokens.map(token => ids.get(token) ?? UNK);
    const samples = [];
    for (const [prefix, reply] of items) {
        const seq = [START, ...numeric(prefix), REPLY];
        for (const target of [...numeric(reply), END]) {
            if (target !== UNK) samples.push([seq.slice(-context), target]);
            seq.push(target);
        }
    }
    return samples;
}

function network(tokens, width, context, random) {
    const init = () => Float32Array.from({length: tokens.length * width}, () => (random() - .5) * .34);
    return {tokens, width, context, embed: init(), output: init(), bias: new Float32Array(tokens.length)};
}

function engine(model) {
    const {embed, output, bias, width, tokens} = model;
    const hidden = new Float32Array(width);
    const grad = new Float32Array(width);
    const logits = new Float32Array(tokens.length);
    const probs = new Float32Array(tokens.length);
    // Two learned matrices. Recency weighting preserves order information in the context.
    function forward(context) {
        hidden.fill(0);
        const normalizer = 2 / (context.length * (context.length + 1));
        for (let i = 0; i < context.length; i++) {
            const base = context[i] * width;
            const scale = (i + 1) * normalizer;
            for (let h = 0; h < width; h++) hidden[h] += embed[base + h] * scale;
        }
        for (let h = 0; h < width; h++) hidden[h] = Math.tanh(hidden[h]);
        let max = -Infinity;
        for (let token = END; token < tokens.length; token++) {
            const base = token * width;
            let score = bias[token];
            for (let h = 0; h < width; h++) score += output[base + h] * hidden[h];
            logits[token] = score;
            max = Math.max(max, score);
        }
        let total = 0;
        for (let token = END; token < tokens.length; token++) {
            const value = Math.exp(logits[token] - max);
            probs[token] = value;
            total += value;
        }
        for (let token = END; token < tokens.length; token++) probs[token] /= total;
        return probs;
    }
    function step(context, target, rate) {
        forward(context);
        const loss = -Math.log(Math.max(probs[target], 1e-10));
        if (!rate) return loss;
        grad.fill(0);
        for (let token = END; token < tokens.length; token++) {
            const derivative = probs[token] - Number(token === target);
            const base = token * width;
            for (let h = 0; h < width; h++) {
                grad[h] += output[base + h] * derivative;
                output[base + h] -= rate * derivative * hidden[h];
            }
            bias[token] -= rate * derivative;
        }
        const scale = rate * 2 / (context.length * (context.length + 1));
        for (let i = 0; i < context.length; i++) {
            const base = context[i] * width;
            for (let h = 0; h < width; h++) embed[base + h] -= scale * (i + 1) * grad[h] * (1 - hidden[h] ** 2);
        }
        return loss;
    }
    return {forward, step};
}

function train({text, validationText, options}) {
    const random = randomSeed(options.seed);
    const items = examples(text);
    if (!items.length) throw new Error("Add at least one usable prompt and reply, or a paragraph of text.");
    shuffle(items, random);
    const count = validationText ? 0 : Math.min(items.length - 1, Math.floor(items.length * options.validation / 100));
    const valItems = validationText ? examples(validationText) : items.splice(0, count);
    if (validationText && !valItems.length) throw new Error("The validation files have no usable examples.");
    const tokens = dictionary(items, options.vocab);
    const ids = new Map(tokens.map((token, index) => [token, index]));
    const training = inputs(items, ids, options.context);
    const validation = inputs(valItems, ids, options.context).slice(0, options.steps);
    const model = network(tokens, options.width, options.context, random);
    const predictor = engine(model);
    const steps = Math.min(training.length, options.steps);
    let trainingLoss, validationLoss, best = Infinity, chosen = model, bestEpoch = options.epochs;
    for (let epoch = 0; epoch < options.epochs; epoch++) {
        shuffle(training, random);
        let loss = 0;
        for (let i = 0; i < steps; i++) {
            loss += predictor.step(...training[i], options.rate);
            if (i % 200 === 0) self.postMessage({kind: "progress", epoch: epoch + 1, step: i,
                total: options.epochs, fraction: (epoch + i / steps) / options.epochs});
        }
        trainingLoss = loss / steps;
        validationLoss = validation.length ? validation.reduce((sum, item) => sum + predictor.step(...item, 0), 0) / validation.length : null;
        if (validationLoss !== null && validationLoss < best) {
            chosen = {...model, embed: model.embed.slice(), output: model.output.slice(), bias: model.bias.slice()};
            best = validationLoss;
            bestEpoch = epoch + 1;
        }
        self.postMessage({kind: "progress", epoch: epoch + 1, step: steps, total: options.epochs,
            fraction: (epoch + 1) / options.epochs, trainingLoss, validationLoss});
    }
    self.postMessage({kind: "trained", model: {...chosen, count: items.length, trainingLoss,
        validationLoss: Number.isFinite(best) ? best : null, bestEpoch}});
}

function generate({model, prompt, options}) {
    const ids = new Map(model.tokens.map((token, index) => [token, index]));
    const start = [START, ...words(prompt).map(token => ids.get(token) ?? UNK), REPLY];
    const {forward} = engine(model);
    let best = null;
    for (let draft = 0; draft < options.effort; draft++) {
        const output = [];
        let score = 0;
        for (let step = 0; step < options.limit; step++) {
            const choices = forward([...start, ...output].slice(-model.context));
            const ranking = [];
            for (let id = END; id < choices.length; id++) {
                if (!output.length && id === END) continue;
                if (output.length >= 2 && output.some((a, i) => a === output.at(-2) && output[i + 1] === output.at(-1) && output[i + 2] === id)) continue;
                ranking.push([id, choices[id] / (output.includes(id) ? 1.3 : 1)]);
            }
            ranking.sort((a, b) => b[1] - a[1]);
            const top = ranking.slice(0, options.topK);
            if (!top.length) break;
            let token = top[0][0];
            if (options.temperature) {
                const weights = top.map(([, p]) => (p / top[0][1]) ** (1 / options.temperature));
                let pick = Math.random() * weights.reduce((sum, n) => sum + n, 0);
                token = top[weights.findIndex(w => (pick -= w) <= 0)]?.[0] ?? token;
            }
            score += Math.log(choices[token]);
            if (token === END) break;
            output.push(token);
        }
        const merit = score / Math.max(1, output.length) - (output.length < 3 ? 1 : 0);
        if (!best || merit > best.merit) best = {output, merit};
    }
    const line = best.output.map(id => model.tokens[id]).join(" ").replace(/\s+([,.!?;:%)])/g, "$1");
    const chunks = (line.charAt(0).toUpperCase() + line.slice(1)).match(/\S+\s*/g) || [];
    self.postMessage({kind: "reply", chunks});
}

self.onmessage = ({data}) => {
    try {
        if (data.kind === "train") train(data);
        if (data.kind === "generate") generate(data);
    } catch (error) { self.postMessage({kind: "error", message: error.message}); }
};
