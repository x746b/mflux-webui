# News

[← README](../README.md)

- **Gallery zoom:** inspect details in the image viewer with Fit, 1:1, zoom buttons, pinch and drag, or open the image in a new tab.
- **mflux 0.25 models:** SenseNova-U1.5 (pixel-space text-to-image), DreamLite (a small model for text-to-image and one-image edits, base and 4-step mobile), and Ideogram 4.6 dev for text-to-image and edits with reference images. Iris now takes LoRAs, the small text encoder also works with Z-Image Turbo and FLUX.2 klein-9B, and **Stream weights from SSD** runs Z-Image Turbo, Qwen Image 2.1 and MOSS-Image with a fraction of the memory.
- **Pre-quantized downloads:** built-in models now load the ready-made `mflux-community` repository of the chosen Quantize level. See [Quantize](models.md#weights-and-memory-options) for what the default does.
- **mflux 0.24 models:** FIBO 2 from Bria for text-to-image from plain prompts or JSON captions and for editing 1–5 images with an optional mask, Anima (Turbo, Aesthetic and Base), MOSS-Image (SFT and Base), and Iris-3B, which generates pixels directly without a VAE. FLUX.2 klein-4B and Qwen Image 2.1 get a **Small text encoder** option, FLUX.2 a **Small VAE decoder**, and the strip-decoding models a **Full-precision VAE decode** switch.
- **mflux 0.23 models:** FLUX 3 Image Klein (distilled and Base) for text-to-image and editing with up to 10 references, Qwen-Image-2.1-Turbo in 8 steps, the Krea 2 depth ControlNet, and the Qwen-Image-2.1 ControlNet with inpainting and its Turbo variant. ControlNet, depth and mask images are uploaded in a new **Input images** section.
- **Prompt assistant:** discuss ideas with GPT-6 Luna, GPT-6.1 Sol, or an oMLX model, expand or shorten prompts, and insert suggestions into the generation form. Enable or disable the assistant in Settings.
- **Settings tab:** choose System, Light, or Dark appearance with Orange, Blue, or Teal accents. Select the assistant provider and check its configuration, Hugging Face token status, loaded models, directories, memory limits, and idle unload time.
- **Startup progress:** see which command is loading, followed by model-folder and LoRA scans, with elapsed time and a progress bar. Detailed timings are available in the server log.
- **Easier LoRA selection:** LoRAs sit directly below the model controls and display paths relative to `--lora-dir`. Bake LoRA into weights is unchecked by default.
- **Local weights by default:** starting with `--models-dir` selects Local folder for fresh or reset forms. Saved selections still take precedence.
- **Qwen Image 2.1 editing:** use up to 10 ordered reference images, keep uploads when switching model families, and reuse settings from the gallery.
- **Memory controls:** configure an active-memory budget and idle unloading, monitor memory in the top bar, and unload cached models when needed.
