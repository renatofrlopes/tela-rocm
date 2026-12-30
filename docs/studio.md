# tela studio

A browser page for hand-driven renders: drop in references, write a prompt, pick weights and attention, press Render, and watch the sampler step by step. Further renders wait in a queue. It is a thin client over the same engine `tela serve` runs; agents keep using the CLI or the HTTP API.

![tela studio after a finished 512x512 Ref2VA render](assets/studio.png)

## Launch

```bat
tela studio --checkpoint minimax-h3-ref2va-int4.safetensors
```

`tela studio [serve flags]` is `tela serve --studio` on `127.0.0.1:8765` that also opens the page in your default browser once `/health` is ready. `tela serve --studio` gives the same page without opening a browser, and `--port` or `--listen` move it. The page is at `http://<listen address>:<port>/studio`, with `127.0.0.1` for `localhost`, and `tela studio` opens that address.

The default checkpoint in `presets/default.txt` is the INT8 one. If you only have an INT4 checkpoint installed, a bare `tela studio` fails at load, so name the checkpoint as above. Every other serve flag (`--spark on`, `--quant`, `--crf`, ...) works too.

The Weights menu lists the checkpoints under `diffusion_models/`. Options this GPU cannot run show disabled, with the engine's reason.

## Prompt templates

The "insert template..." menu in the Prompt box puts a fill-in skeleton at the cursor. The list follows the checkpoint, because each family reads a different prompt shape:

- **Ref2VA** (`*ref2va*`, Viggle Remake): the six sections from MiniMax's [reference guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md), with the summary prefix set per task. The templates are reference generation, character swap in a video, multi-reference, animate a picture, continue a video, talking head with the voice from audio, and multi-shot.
- **FL2VA** (`*fl2va*`): the three-section prompt from the [base guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md). The templates are text to video, text to video with dialogue, first frame, first and last frame, last frame, and multi-shot. The keyframe templates start with the alignment line; the last-frame mark is `(frames - 1) / 24` seconds, taken from the frames box when you insert.
- **Stills** (every checkpoint, and the only templates for `*image*`): portrait, product shot, landscape or scene, and composite from references. MiniMax's guides cover video only, so these are one descriptive paragraph, subject first. Picking a still sets frames to 1; picking a video template while frames is 1 sets it back to 73.

Templates use the reference chips you have added: `<Picture N>`, `<Video N>` and `<Audio N>` are filled in, and the bracketed parts are yours to replace.

## Loopback only

The page has no login, so the server refuses `--studio` with a `--listen` address that is not loopback (`127.0.0.0/8`, `[::1]` or `localhost`).

Loopback alone does not stop a web page in your normal browser from reaching the studio, so every `/studio` request is also checked:

- The `Host` header must name a loopback host (`127.x.x.x`, `localhost` or `[::1]`, any port), or the reply is 403. This stops DNS rebinding, where a foreign site's name is pointed at `127.0.0.1`.
- A `POST` or `DELETE` that carries an `Origin` header must come from the page itself (`http://<Host>`), or the reply is 403. Requests without `Origin`, such as `curl`, are accepted.
- `POST /studio/render` takes only `Content-Type: application/json` (415 otherwise), so another site cannot send it as a plain form.
- The page's "advanced" settings accept only the options the page shows (`sampler`, `shift`, `step-cache`, `window-*`, `crf`). `audio` must be `forced`, `generate` or `none`, the checkpoint a bare file name, and a LoRA a path under `loras/`.

The agent routes (`/v1/*`, `/health`, `/free`) are unchanged.

## Where files go

- **Outputs** use the CLI's auto-naming in `TELA_OUTPUT_DIR`, like `tela render` with no `-o`. Nothing is overwritten.
- **References** you drop on the page are uploaded once and copied to `TELA_OUTPUT_DIR/.studio/refs/<content-hash>.<ext>`. Dropping the same file again reuses the copy.
- Studio renders are not in `/v1/videos` and not in agents' job lists. They share the engine with agent renders; see [Queue](#queue).
- There is no automatic cleanup. Deleting the output folder removes everything.
- A reference may be up to 2 GiB. The page sends it in pieces of up to 8 MiB, so the server never holds more than one piece in memory. An upload that stops halfway is removed when the studio stops, or by the next upload once it is 10 minutes old. The `--max-body-mb` limit still applies to the agent routes.
- `GET /studio/output/<name>` serves an output and accepts byte ranges, so a browser can skip through a video without loading all of it.
- Seed 0 picks a random seed, as it does for `/v1` requests.

## Queue

Render always adds a job. The first one starts at once and the rest wait in the Queue box, in the order you added them. A job keeps its own copy of the prompt, references, settings and seed, so you can keep editing the page. The queue runs with the page closed.

| Action | Effect |
| :--- | :--- |
| load | puts the job's settings back on the page |
| again | queues a copy with a new seed |
| ↑ ↓ | moves a waiting job earlier or later |
| × | cancels a waiting job |
| stop | stops the running render at the next step; the next job starts |
| clear waiting | drops every waiting job; the running one goes on |

- When a job fails, the page shows its error, the job moves to the [history](#history) and the next one starts. A stopped job moves there too.
- "reloads weights" marks a job whose checkpoint, precision or LoRAs differ from the job before it. Jobs are never reordered on their own to avoid a reload.
- Agent renders and studio renders take turns: each gets the GPU in the order it asked. Stopping a studio job never stops an agent's render.
- The queue holds up to 100 waiting jobs.
- Waiting jobs are saved in `TELA_OUTPUT_DIR/.studio/queue.json`. After a restart they come back paused, together with a render that was cut off, and run once you press "Start them". Until then, new jobs wait behind them.
- Run one studio per `TELA_OUTPUT_DIR`. Two would overwrite each other's saved queue.

The same actions are available over HTTP: `POST /studio/render`, `GET /studio/queue`, `DELETE /studio/queue/<id>`, `DELETE /studio/queue`, `POST /studio/queue/<id>/up`, `POST /studio/queue/<id>/down` and `POST /studio/queue/resume`.

## History

Every finished render writes a sidecar, `<output>.studio.json`, next to the file. It holds the exact page state: prompt, reference ids and sizes, settings and seed. It also holds the render time, which includes loading weights. The History box lists the outputs in `TELA_OUTPUT_DIR` that have a sidecar, newest first, with their prompt, settings, seed, date and render time.

| Action | Effect |
| :--- | :--- |
| thumbnail | shows the result in the preview and restores its settings |
| open | opens the result at full size in a new tab |
| load | restores the settings only |
| again | queues a copy with a new seed |
| retry | queues a failed or cancelled job again with the same seed |
| × | deletes the output and its sidecar, or removes a failed or cancelled job |

Failed and cancelled jobs are listed with their error. They have no output, so each one is a small file in `TELA_OUTPUT_DIR/.studio/jobs/`. A waiting job that you cancel is not kept.

Search finds entries whose prompt contains every word. The menus filter by checkpoint, stills or videos, and status. The newest 500 entries are searched.

- Renders made outside the studio have no sidecar and are not listed.
- Deleting an item never deletes the shared references.
- Renders from before this version show no render time.
- If a reference's copy under `.studio/refs/` is gone, the item is listed with that reference marked missing.

## Memory panel

- **now** is live: the bar and the GB figures for this engine, other processes and free memory. The engine figure does not fall to 0 after a render, because the weights stay loaded between renders; `POST /free` parks them in host RAM.
- **this render** / **last render** shows the DiT blocks resident on the GPU, the engine's peak and a `streaming` badge when some blocks stream from host RAM. It updates live while a render runs, then keeps that render's figures. Before the first render of the server session it shows `--`.
- While a page is open, the engine figure is refreshed during the render (at most every 250 ms), so the engine's own growth is not counted as other processes. On Windows the other-processes figure is approximate, because the driver's usage figure lags.

## Notes

- **Frames are rounded up.** The engine renders `17k + 5` frames: 5, 22, 39, 56, ... A request for 25 frames gives a 39-frame (1.6 s) video, from `tela render` and from the page alike.
- A render is not a different job because the page is open. The page only adds a small preview cost while a poll arrived in the last 5 s; with no page open, renders run as they do under `tela serve`.
