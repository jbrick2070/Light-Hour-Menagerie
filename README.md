# Light-Hour Menagerie

> **Tiny Minds. Lost Probes. Zero Cloud.**  
> A creative, multi-modal local-AI space-probe recovery & Museum game built with **Tauri v2 (Rust + React/TypeScript)**.

## What Is This?

In **`Light-Hour Menagerie`**, you run a deep-space preservation program launching autonomous robotic salvage probes to locate, stabilize, decode, and rescue stalled/orphaned space probes—culminating in catching **Voyager 1** (which crossed one full light-day from Earth on November 18, 2026) and bringing the **Golden Record** home to your personal **Museum & Shareable Mission Scrapbook**.

Because light-speed delay makes cloud AI and real-time remote control impossible, your spacecraft and Museum Lab run **real tiny & experimental local AI models** directly on your own machine:
- **Text LLMs** (`TinyStories-33M`, `SmolLM2-135M`, `LFM2.5-350M`, `Granite-4.0`, `Qwen3`, `Gemma-4-E2B`, plus BYOM `RWKV-7` / `BitNet`)
- **Vision & Image Models** (`D-FINE-Nano` 7 MB, `Depth Anything V2 Small` 25M, `SmolVLM-256M`, `Qwen3.5-0.8B`, `SigLIP 2`, 1-step `SDXS-512`, 4-step `SD 1.5 Inpainting + LCM-LoRA`, plus optional zero-overhead external ComfyUI `:8188` bridge for AnimateDiff telemetry loops)
- **Audio Models** (`Moonshine-Tiny` 27M STT, `YAMNet` 15 MB acoustic classifier, `KittenTTS Nano` 18 MB / `Phonon 31M` / `Kokoro-82M` TTS)

Core features:
- **Creative & Playful > Punishingly Hard:** Generous passing, multiple valid pipelines, funny collectible **Mission Bloopers**, and optional Gold / Tiny-Mind stamps.
- **Shareable Mission Scrapbook:** Auto-collects your real local-AI outputs (flight quotes, bloopers, restored probe images, playable before/after audio postcards, TTS tour clips, and Model Provenance Stamps) and exports a **single-file interactive HTML Scrapbook** or **PNG Mission Postcard** with zero server needed.
- **Zero-Duplication Local Model Discovery:** Scans existing **LM Studio, Ollama, ComfyUI, and Hugging Face Hub** caches read-only so you never re-download models you already own.
- **Extensible Core Engine:** Cleanly separates reusable local-AI engine crates from `campaigns/light-hour-menagerie/` so future Earth or Fantasy scenarios can plug in later.

## Planning & Architecture Pipeline

1. **[docs/01_DEEP_RESEARCH_BLUEPRINT.md](docs/01_DEEP_RESEARCH_BLUEPRINT.md)** — 710-site technical research report (2025–2026 tiny model catalog, commercial licensing audit, exact LM Studio/Ollama/ComfyUI/HF storage layouts, binary header inspection, 8 GB RAM math, runtime design).
2. **[docs/02_GAMEPLAY_AND_MISSIONS.md](docs/02_GAMEPLAY_AND_MISSIONS.md)** — Creative pillars, interactive toys, Missions 1–8 play-by-play, Mission Scrapbook keepsake spec, and Campaign Pack extensibility.
3. **[docs/03_ASTRA_ARCHITECT_PROMPT.md](docs/03_ASTRA_ARCHITECT_PROMPT.md)** — Ready-to-run Principal Architect prompt for **Astra 6.3** to produce `docs/ARCHITECTURE.md` and `docs/MVP_PLAN.md` for phased coding & diff-review QA.
