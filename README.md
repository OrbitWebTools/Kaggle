# ⚡ AI Comic Fight Studio (100% Free Kaggle Dual-T4 Pipeline)

Marvel *What If...?* / Anime comic fight style automated video generator built specifically for **Kaggle Dual T4 GPUs (2x 15GB VRAM)** with **zero paid APIs**.

## Key Features
- **Locked 2D Comic Book Style:** Bold black ink linework, sharp cel-shading, dramatic colored rim lighting, and glowing energy effects.
- **4:5 Cinema Framing Inside 9:16 Vertical Canvas:** Centered `1080x1350` main action frame inside a `1080x1920` vertical video with slim `285px` top & bottom black bars.
- **Priority 1 + Priority 2 Character Consistency:** Upload your own character images (Priority 1) or let the engine auto-fetch character lore & visual art from the web (Priority 2).
- **100% Free Multi-Character Hindi Voice + Hinglish Subtitles:** Devanagari Hindi script for natural emotional Indian acting (`Indic Parler-TTS` / `Neural Hindi Actor Shaping`) + crisp uppercase Hinglish subtitles synced in the bottom safe zone.
- **3-Layer Micro-Detailing SFX:** Beat-timed studio impacts (`hammer_drop`, `hard_slap`, `heavy_punch`, `energy_blast`, `shield_clash`, `sword_slash`), pitch-varied so repeated hits never sound identical, plus vocal pain/effort reactions and auto-ducking cinematic BGM.
- **Web Dashboard with Shot-Slot Timeline:** Single & Batch shot regeneration, live GB disk & Dual-GPU VRAM telemetry, `.zip` save-point checkpoints, 1-click MP4 download, and Shutdown button.

## Step-by-Step Setup
1. **GitHub Upload:** Upload all files inside `comic-fight-studio/` to a new **Public** GitHub repository.
2. **Kaggle Notebook:** Import `kaggle_launcher.ipynb` into Kaggle, turn **Accelerator: GPU T4 x2** and **Internet: ON**, paste your GitHub repo URL in `GITHUB_REPO_URL`, and click **Run All**.
3. **Open Studio:** Click the generated `https://....trycloudflare.com` link on your phone or PC browser.
