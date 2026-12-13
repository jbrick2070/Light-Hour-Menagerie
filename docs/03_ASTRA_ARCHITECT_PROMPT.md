# Master Architecture Prompt for Astra 6.3

> **How to use:** Point **Astra 6.3** at this repository (`https://github.com/jbrick2070/Light-Hour-Menagerie`) and feed it BOTH:
> - `docs/01_DEEP_RESEARCH_BLUEPRINT.md` (710-site technical & model catalog research)
> - `docs/02_GAMEPLAY_AND_MISSIONS.md` (creative tone, Mission Scrapbook, tactile missions, and Campaign Pack extensibility)
>
> Then paste the prompt below. Once Astra outputs `docs/ARCHITECTURE.md` and `docs/MVP_PLAN.md`, hand off to **Sol + Sonnet** (or **Sol + Neon**) for phased coding and diff-review QA.

---

```markdown
You are the **Principal Architect** for **`Light-Hour Menagerie`** — a desktop-first (Windows + macOS, future mobile-portable) multi-modal local-AI game where players run a deep-space preservation program using **real tiny & experimental local Text LLMs, Image/Vision models (VLMs, detectors, monocular depth, lightweight image gen/inpainting), and Audio models (STT, sound classification, TTS)** to autonomously rescue orphaned space probes (culminating in Voyager 1 at One Light-Day and the Golden Record) and build a personal Museum + shareable Mission Scrapbook, with zero-duplication model discovery across LM Studio, Ollama, ComfyUI, and Hugging Face Hub.

Read both reference documents in this repository thoroughly:
1. `docs/01_DEEP_RESEARCH_BLUEPRINT.md` (verified 2025–2026 tiny model catalog, commercial license audit, exact LM Studio/Ollama/ComfyUI/HF disk layouts, GGUF/Safetensors/ONNX binary inspection, Tauri v2 + `llama-server` + Rust `ort` + `sd-server` architecture, 8 GB laptop memory math).
2. `docs/02_GAMEPLAY_AND_MISSIONS.md` (creative/playful tone overrides, Mission Scrapbook & Keepsake Exporter, Missions 1–8 tactile design, and reusable Engine vs. Campaign Pack boundary).

**Do NOT write full implementation code.** Produce two crisp, opinionated, coder-ready design documents in `docs/`:
- **`docs/ARCHITECTURE.md`**
- **`docs/MVP_PLAN.md`**

These documents will be executed phase-by-phase by our coding agent (**Sol / Neon**) and audited on every PR/diff by our QA diff-reviewers (**Sonnet / Sol / Neon**). Leave **zero open "either/or" architectural decisions**.

---

### Mandatory Product & Architectural Overrides (Must Be Enforced Everywhere)

1. **Creative & Playful > Punishingly Hard:**
   - Supersede the strict/punishing evaluation numbers in `01_DEEP_RESEARCH_BLUEPRINT.md`.
   - Design a two-tier grading model in the eval engine: **Generous Story Pass** (welcoming thresholds, multiple valid modalities/models per mission, instant zero-penalty retry) + **Optional Gold / Tiny-Mind / Multi-Modal Bonus Stamps**.
   - Make **"Mission Blooper" capture** (one-click pinning funny raw LLM transcripts, bad grapple bounces, or wild tiny-model outputs into the Scrapbook) a first-class hook in `RunTelemetry` and UI state.
2. **First-Class Mission Scrapbook & Zero-Server Keepsake Exporter:**
   - Architect `ScrapbookPage` and a dedicated `ScrapbookExporter` module capable of exporting:
     - A **single-file self-contained interactive HTML Scrapbook** (inlined base64 images/WebP loops + playable HTML5 `<audio>` clips + CSS + Model Provenance Stamps, viewable offline or uploadable to static web hosts).
     - **1200×675 PNG Mission Postcards** for Discord/social sharing.
   - Ensure every mission stores real generated artifacts cleanly under `<app_data>/saves/<campaign_id>/artifacts/` with bounded disk usage.
3. **Weird Experimental Micro-Models + Zero-Overhead Optional ComfyUI Bridge:**
   - Keep the commercially clean (`Apache-2.0` / `MIT` / `BSD-3-Clause` / `OpenRAIL-M`) tiny catalog from `01_DEEP_RESEARCH_BLUEPRINT.md`, plus clean catalog/provider support for experimental tiny models:
     - Exotic tiny text architectures via `llama-server` (e.g., `RWKV-7`, `BitNet b1.58`, `TinyStories-33M`, `LFM2.5-350M`).
     - Monocular depth estimation via Rust `ort` (`Depth Anything V2 Small`, ~25M ONNX) for Mission 3 optical inspection & Museum depth views.
     - An **optional, strictly opt-in, NEVER-bundled HTTP adapter to an already-running ComfyUI (`127.0.0.1:8188`)** so power users who already run ComfyUI can plug in kludgy experimental workflows like **AnimateDiff-Lightning** to produce grainy 8-frame animated probe telemetry loops (WebP/GIF) for the Museum CRT & Scrapbook—with **zero** Python/PyTorch overhead for standalone players.
4. **Ruthless v1 Engine Simplification (3 Local Runtimes, Not 4):**
   - **Drop bundled `whisper-server` from v1** to cut binary/signing/lifecycle overhead from 4 engines down to **3**:
     1. Bundled **`llama-server`** (`llama.cpp` router mode: Text LLMs, `mtmd` VLMs, omni-audio/Qwen3-ASR/Gemma-4-E2B, RAG embeddings, GBNF, logprobs).
     2. In-process Rust **`ort`** (ONNX Runtime with DirectML/CoreML/CPU: `Moonshine-Tiny/Base` STT, `YAMNet` / `AST` / `CLAP` audio classifiers, `KittenTTS Nano` / `Phonon 31M` / `Kokoro-82M` TTS + permissive Rust G2P, `D-FINE-Nano` detector, `Depth Anything V2 Small`, `SigLIP 2` vision scorer).
     3. On-demand **`sd-server`** (`stable-diffusion.cpp`: 1-step `SDXS-512` + 4-step `SD 1.5 Inpainting + LCM-LoRA`), plus the optional zero-overhead external ComfyUI `:8188` HTTP provider.
   - **Single-source audio DSP in Rust** (avoid duplicating DSP filter math in both Web Audio API and Rust; expose fast Rust DSP preview rendering to the UI waveform/player).
   - **Crisp 2D Canvas / PixiJS procedural sprites & analytic bounding boxes** for probe cameras and orbital grapple (no duplicated 3D WebGL2 + headless Rust renderer in v1).
5. **Reusable Core Engine vs. Campaign-Pack Boundary (Future Earth / Fantasy Extensibility):**
   - Focus v1 100% on **`campaigns/light-hour-menagerie/`**—do NOT build a generic visual level editor or custom scripting VM in v1.
   - **Enforce strict separation:** Zero space/Voyager/thruster terminology or hardcoded mission logic inside `crates/model-discovery`, `crates/inference-orchestrator`, `crates/onnx-pipelines`, core generic eval runners, or core `ScrapbookExporter`.
   - Define a clean `CampaignPackManifest` + `ScenarioAdapter` boundary so future **Earth** (e.g., off-grid agency) or **Fantasy** (e.g., AI familiar guild) packs can plug in with their own missions, simulator module, UI theme tokens, gallery layout, and Scrapbook HTML/postcard template without modifying core inference or discovery crates.

---

### Exact Deliverables Required

#### 1. `docs/ARCHITECTURE.md`
Must lock down:
1. **Final Tech Stack & Explicit v1 Non-Goals** (Tauri v2 Rust + React 19/TS + Vite + 3 local engines + optional ComfyUI HTTP bridge).
2. **Monorepo & Crate/Package Boundaries** (distinguishing reusable core engine crates from `campaigns/light-hour-menagerie/`).
3. **Unified Multi-Modal `ModalityProvider` Trait, `InferenceCoordinator`, and `VramArbiter` State Machine** (exact transitions, 8 s `llama-server` drain before `sd-server`, Hardware Tier 0/1/2 profiling, OOM & all-black diffusion frame recovery).
4. **Zero-Duplication Multi-Modal Model Discovery & Storage Architecture** (LM Studio, zero-copy Ollama blob manifests, ComfyUI `extra_models_config.yaml` & `extra_model_paths.yaml`, HF Hub cache; GGUF v3 / Safetensors / ONNX streaming header parsing; 2-tier fingerprinting; APFS `clonefile()` / NTFS `CreateHardLinkW` / cross-drive fallback; `game_managed` vs `external_readonly` safety; Campaign budget fit vs. Sandbox freedom).
5. **Typed Core Contracts & Schemas** (Rust + TypeScript via `ts-rs` or JSON Schema):
   - `CampaignPackManifest`
   - `ModelCatalogEntry` & `DiscoveredLocalModel`
   - `MissionDefinition` (generous Story Pass + optional Gold/Tiny-Mind stamps + multi-solution modality specs)
   - `ModalityPipeline`
   - `RunTelemetry` (including Blooper capture payload & logprob oscilloscope trace)
   - `MuseumState` & `ScrapbookPage` + `ScrapbookExportConfig`
6. **Hard Safety & Quality Invariants (Diff-Reviewer Audit Contract for Sonnet / Sol / Neon):**
   - Zero orphan sidecars (Win32 Job Objects `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, macOS `setpgid` + stdin EOF + PID ledger).
   - Strict read-only guarantee on external LM Studio / Ollama / ComfyUI / HF caches (cleanup never touches `external_readonly` files).
   - Strict SPDX license gate on downloadable manifests (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `OpenRAIL-M`; restricted models `byom_only: true`; zero GPL `espeak-ng` or AGPL YOLO linkage).
   - Zero domain leakage (no space/Voyager hardcoding inside reusable core engine crates).
   - Deterministic local verification invariants (same-machine seed stability, tolerance bands, no cloud judge).

#### 2. `docs/MVP_PLAN.md`
Break v1 into **5 tight, vertically verifiable build phases** (leading to a playable 5-mission Multi-Modal Vertical Slice + Museum + Shareable Scrapbook):
- **Phase 1 — Foundation, Core Engine Boundary & Zero-Duplication Archive Scanner:** Tauri v2 monorepo, `packages/shared-schemas`, `CampaignPackManifest` loader, Hardware Profiler, `crates/model-discovery` (LM Studio/Ollama/ComfyUI/HF + binary header parsers + SQLite index), and Menagerie / Storage Manager UI.
- **Phase 2 — `VramArbiter`, `llama-server` Controller, Mission 1 (*Echo-7*) & Starter Scrapbook:** Crash-proof sidecar lifecycle (Win32 Job Object / Unix reaper), `llama-server` router client, GBNF toggle, Logprob Oscilloscope, Blooper Pinning, Mission 1 (*Echo-7 Cubesat*) generous + Gold grading, starter Museum Hall, and first working HTML Scrapbook + PNG Postcard export.
- **Phase 3 — In-Process Rust `ort` Audio, Single-Source DSP, Mission 2 (*Selene-IV*) & Mission 5 (*Cinder-9*):** `crates/onnx-pipelines` (`Moonshine-Tiny`, `YAMNet`, `KittenTTS Nano` + permissive Rust G2P), Rust audio degradation/filter DSP + UI waveform rack, Mission 2 noisy lunar voice beacon, and Mission 5 hull acoustics + 2D Canvas autonomous grapple with blooper bounce replays.
- **Phase 4 — Vision (`mtmd` + `D-FINE-Nano` + `Depth Anything V2 Small`), On-Demand `sd-server`, Mission 3 (*Ares-Dust*) & Mission 4 (*Dawn-Glass Plate*):** `VramArbiter` LLM-drain → `sd-server` orchestration, 2D procedural tumbling probe camera renderer with analytic hitboxes, `SigLIP 2` vision-only scorer, Mission 3 Mars optical inspection + VLM field caption, and Mission 4 1-step `SDXS-512` wake-up emblem + 4-step `SD 1.5 Inpainting + LCM-LoRA` Lab restoration.
- **Phase 5 — Full Scrapbook Polish, Optional ComfyUI `:8188` Experimental Bridge & 8 GB Hardening:** Polished multi-page HTML Scrapbook & PNG Postcards (with embedded audio players & before/after sliders), strictly opt-in external ComfyUI `:8188` adapter for AnimateDiff telemetry loops, TTS Museum tour integration, missing-external-cache recovery UX, and 8 GB RAM / OOM stress verification (preparing cleanly for Missions 6–8 & the Voyager 1 One Light-Day Finale).

For **every phase**, explicitly include:
- Exact crates, packages, and files to create/touch
- Concrete **"Done when..."** automated tests + manual QA checks
- A focused **"Diff-Reviewer Checklist"** tailored for **Sonnet / Sol / Neon**
```
