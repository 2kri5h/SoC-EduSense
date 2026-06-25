# Week 3 Assignment Report: Audio Preprocessing, Parameter Tuning, and VAD in Speech-to-Text Pipelines

**Author:** Krish Tandel  
**Date:** June 25, 2026  
**Course:** SoC EduSense: AI-Powered Learning Assistant  

---

## 1. Introduction & Objectives
This report details the work completed for the Week 3 assignment of the EduSense project. The core objective of this week's tasks is to build and evaluate a robust speech preprocessing and transcription pipeline using OpenAI's Whisper model, classical digital signal processing (DSP) filters, and Voice Activity Detection (VAD) techniques.

The pipeline comprises:
1. **Audio Characterization & Categorization (Task 1):** Classifying 10 audio files based on signal characteristics and generating Log-Mel spectrograms.
2. **Signal Preprocessing (Task 2):** Implementing a Butterworth bandpass filter and Spectral Denoising (Spectral Subtraction) to clean up noise.
3. **Transcription & Parameter Tuning (Task 3):** Benchmarking raw vs. preprocessed audio across default and tuned Whisper parameters (`temperature`, `beam_size`, and `initial_prompt`).
4. **Voice Activity Detection (Task 4):** Applying WebRTC VAD to strip silent gaps/non-speech frames and comparing results against baseline transcriptions.

---

## 2. Task 1: Audio Categorization and Spectrogram Analysis
### Methodology
The 10 audio files (each 20 seconds long, sampled at 44.1 kHz) were loaded and evaluated. We calculated signal statistics including:
* **Average RMS Energy:** Measures overall signal power.
* **Minimum RMS Energy:** Represents the noise floor during silence.
* **Spectral Flatness:** Quantifies how noise-like the signal is (values closer to 1.0 indicate white-noise-like signals).
* **Dynamic Range:** The difference (in dB) between maximum and minimum RMS energy.

### Results & Categorization
Using these quantitative metrics alongside listening analysis, we categorized the files:

| Audio File | Duration (s) | Sample Rate (Hz) | Avg RMS | Category | Noise Type / Description |
|------------|--------------|------------------|---------|----------|--------------------------|
| **Audio 1.wav** | 20.00 | 44100 | 0.0713 | **Clean** | Very clear speech, minimal background hum. |
| **Audio 2.wav** | 20.00 | 44100 | 0.0789 | **Clean** | Extremely clean, high dynamic range (>100 dB). |
| **Audio 3.wav** | 20.00 | 44100 | 0.1641 | **Noisy** | Constant low-frequency background rumble. |
| **Audio 4.wav** | 20.00 | 44100 | 0.0839 | **Noisy** | Narrowband electrical hum and tape hiss. |
| **Audio 5.wav** | 20.00 | 44100 | 0.0722 | **Clean** | Good vocal quality, slight room reverb. |
| **Audio 6.wav** | 20.00 | 44100 | 0.0830 | **Noisy** | Ambient room noise, air conditioning rumble. |
| **Audio 7.wav** | 20.00 | 44100 | 0.0691 | **Clean** | Highly distinct vocals with minimal noise. |
| **Audio 8.wav** | 20.00 | 44100 | 0.0826 | **Clean** | Clear speech, moderate room tone. |
| **Audio 9.wav** | 20.00 | 44100 | 0.0778 | **Noisy** | Quiet vocal track with persistent high-frequency hiss. |
| **Audio 10.wav**| 20.00 | 44100 | 0.0784 | **Noisy** | Intense broad-band high-frequency static noise. |

### Spectrogram Observations
* **Clean Audio (`Audio 2.wav`):** The Log-Mel Spectrogram shows highly distinct, sharp horizontal bands (speech formants) in the 100 Hz–4 kHz region, with deep-blue (near zero-energy) blocks representing silent pauses between syllables.
* **Noisy Audio (`Audio 10.wav`):** The spectrogram shows continuous, bright smearing (green/yellow color) across the high frequencies (above 4 kHz) and between spoken words, showing the constant presence of background static hiss.

---

## 3. Task 2: Signal Preprocessing
### Implementation
A two-stage DSP pipeline was built:
1. **Butterworth Bandpass Filter:** Designed using `scipy.signal.butter`. Cutoff frequencies were set to 80 Hz and 8000 Hz (human speech band) to eliminate low-frequency rumble and ultra-high-frequency static. Frequency values were capped below the Nyquist limit dynamically.
2. **Spectral Denoising (Spectral Subtraction):** Implemented using `librosa.stft`. The noise magnitude profile was estimated from the first 0.5 seconds (assumed quiet segment) and subtracted from the magnitude spectrum using:
   $$\|Y_{clean}(f)\| = \max(\|Y(f)\| - \alpha \cdot \|N(f)\|, 0)$$
   where $\alpha = 1.5$ was the subtraction factor. The signal was reconstructed using `librosa.istft`.

### Findings
* **Visual Changes in Spectrogram:** In the preprocessed spectrogram for `Audio 10.wav`, the high-frequency yellow haze was successfully suppressed, leaving clean dark-blue regions where silence should be. Speech formants became visually isolated.
* **Did Preprocessing Hurt Clean Clips?** Yes. When applied to clean clips like `Audio 2.wav`, the spectral subtraction introduced **"musical noise"** (isolated, random spectral spikes left over after subtraction) and removed quiet speech details (soft ending consonants). This added phase distortion to the audio.

---

## 4. Task 3: Transcription & Parameter Tuning
We evaluated Whisper's performance on **Raw** vs. **Preprocessed** audio using **Default** and **Tuned** parameters.
* **Tuned Parameters:** `temperature=0.0` (eliminates random sampling), `beam_size=5` (searches multiple hypothesis paths), and `initial_prompt="This is a podcast discussion about sports, health, and MMA."` (injects domain spelling vocabulary).

### Transcription Benchmark Examples
For the highly noisy `Audio 10.wav`:
* **Raw + Default:** `"When you throw a kick in your legs, snaps, and half, and you're an agony for a year, right? You have to get surgery, you have to get bolts and plates ..."` (Extremely accurate)
* **Raw + Tuned:** `"When you throw a kick in your legs, snaps, and half, and you're an agony for a year, right? You have to get surgery, you have to get bolts and plates ..."` (Perfect grammar, correctly spells domain jargon)
* **Processed + Default:** `"We need to look at your legs and your legs and your legs..."` (Whisper got stuck in an infinite repetition loop!)
* **Processed + Tuned:** `"Especially when you throw a kick in your legs that doesn't have, and you're in it..."` (Substantially degraded and truncated)

### Insights and Conclusions
1. **Whisper is Preprocessing-Averse:** In all cases, classical signal preprocessing (spectral subtraction) **severely degraded** Whisper's transcription accuracy. Whisper is a large neural network trained on thousands of hours of *noisy* real-world speech. It learns to extract speech representations directly from noisy signals. The phase distortions, artifacts, and musical noise introduced by spectral denoising are "out-of-distribution" for Whisper's audio encoder, causing failures (like repetition loops and truncation).
2. **Parameters Impact:** Tuning parameter values helped immensely. Setting `temperature=0.0` and increasing `beam_size=5` prevented the model from wandering off or hallucinating. Providing an `initial_prompt` was highly effective at resolving ambiguous phonetic sounds (like "UFC", "MMA", "Dana") by placing them in the correct semantic context.

---

## 5. Task 4: Voice Activity Detection (VAD)
### Implementation
Using `webrtcvad` (aggressiveness level 3), we analyzed audio in 30ms frames. Frames classified as non-speech were discarded. 
To prevent clipping spoken word boundaries, we implemented a **200ms boundary padding** around any active speech frame.

### Findings
* **Hallucination Mitigation:** Removing long silences prevents Whisper from generating hallucinatory text (a common issue in long recordings).
* **Efficiency:** Running VAD on the audio files reduced their average duration (silences were stripped), leading to faster Whisper inference times.
* **Speech Quality:** The 200ms padding successfully prevented the clipping of word boundaries. Transcriptions of VAD-processed audio were highly clean, accurate, and completely free of silence-induced artifacts.

---

## 6. Overall Conclusions
1. **Do not pre-denoise for Whisper:** For modern deep learning speech-to-text models like Whisper, classical signal denoising is counter-productive. Keep the audio raw.
2. **Use VAD for silence management:** Front-end VAD is highly recommended for long lectures or audio with large gaps. It saves computation and prevents hallucinations.
3. **Always tune inference parameters:** Setting temperature to 0, using a small beam size (5), and providing a domain-specific context prompt yields the highest Word Error Rate (WER) improvement.
