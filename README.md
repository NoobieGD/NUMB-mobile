# NUMB Mobile

NUMB Mobile is a static website for training a compact language model on your phone. Open the GitHub Pages site, switch to **Train**, and paste or select UTF-8 text files. Try **Use demo examples** to see how to write prompt and reply pairs. Train on examples of the tasks you expect to ask about.

The model is a word-level neural network. It learns a next-token distribution with gradient descent in a Web Worker and samples replies from its learned weights. The app can train on plain paragraphs or `User:` and `Assistant:` pairs. You can pick separate validation files or hold out part of the training input.

The site uses only HTML, CSS and JavaScript. Files, model weights, chats and settings stay in your browser. Models use IndexedDB. Chats and preferences use localStorage. Clearing site data removes these saves. Open the site in the same browser and at the same address to use them again.

The mobile model is intentionally small. Answers can be repetitive, off topic or incomplete, especially with few examples. Mobile model files and Python Transformer checkpoints use different architectures.

To run a local copy, serve this directory with any static HTTP server. Opening the HTML file directly may block Worker or browser storage APIs. The web app requires a modern browser.
