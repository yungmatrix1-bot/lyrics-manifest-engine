import os
import time
import json
import random
import re
import uuid
import subprocess
import urllib.parse
from flask import Flask, request, jsonify, send_file
import urllib.request
import numpy as np
from PIL import Image

# --- THE PILLOW/MOVIEPY COMPATIBILITY HOTFIX ---
if not hasattr(Image, 'ANTIALIAS'):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips, concatenate_audioclips, TextClip, CompositeVideoClip, ImageSequenceClip, AudioClip, CompositeAudioClip, VideoClip
import moviepy.video.fx.all as vfx
import moviepy.audio.fx.all as afx
import google.generativeai as genai
from moviepy.config import change_settings

# Ensure ImageMagick is configured
change_settings({"IMAGEMAGICK_BINARY": r"C:\Program Files\ImageMagick-7.1.2-Q16-HDRI\magick.exe"})

app = Flask(__name__)
FACTORY_DIR = 'factory_output'
os.makedirs(FACTORY_DIR, exist_ok=True)
genai.configure(api_key="AIzaSyBP_5h0qZgVTV6eEvYlttJ-ouAHaXlyw_0")

def create_528hz_frequency(duration, volume=0.03):
    def make_frame(t):
        wave = volume * np.sin(2 * np.pi * 528 * t)
        return np.vstack([wave, wave]).T
    return AudioClip(make_frame, duration=duration, fps=44100)

def extract_vocals_with_demucs(input_audio_path, output_dir):
    print("--- Initiating Demucs Vocal Extraction (Applying PyTorch Override Patch) ---")
    
    wrapper_script = os.path.join(output_dir, "demucs_wrapper.py")
    with open(wrapper_script, "w") as f:
        f.write(f"""
import sys
import torchaudio
import soundfile as sf

# Override the broken torchaudio.save function
def _patched_save(filepath, src, sample_rate, **kwargs):
    # PyTorch uses (Channels, Frames). Soundfile needs (Frames, Channels).
    audio_np = src.detach().cpu().numpy().T
    sf.write(filepath, audio_np, sample_rate)

torchaudio.save = _patched_save

# Execute Demucs with the patch actively in memory
from demucs.separate import main
sys.argv = ["demucs", "--out", {repr(output_dir)}, {repr(input_audio_path)}]
main()
""")

    try:
        cmd = ["python", wrapper_script]
        subprocess.run(cmd, check=True)
        base_name = os.path.splitext(os.path.basename(input_audio_path))[0]
        vocals_path = os.path.join(output_dir, "htdemucs", base_name, "vocals.wav")
        print(f"--- Vocals Successfully Extracted: {vocals_path} ---")
        return vocals_path
    except Exception as e:
        print(f"--- Demucs Extraction Failed: {e} ---")
        return None

def get_lyrics_and_scenes_from_gemini(audio_path, artist, title, user_style):
    print("--- Brain Phase: Uploading PURE VOCALS to Gemini... ---")
    try:
        audio_file = genai.upload_file(path=audio_path)
        
        print("--- Waiting for Google to process the audio", end="")
        while audio_file.state.name == "PROCESSING":
            print(".", end="", flush=True)
            time.sleep(2)
            audio_file = genai.get_file(audio_file.name)
        print(" Ready! ---")

        prompt = f"""
        Listen to the isolated vocals of {title} by {artist}.
        1. Detect the original language and transcribe the lyrics EXACTLY. (Use Romaji if non-Latin).
        2. Analyze the lyrics and determine the exact start time of the most energetic, "viral" chorus or hook. Return this start time in seconds as a float in the key 'viral_hook_start'.
        3. YOU MUST PROVIDE EXTREME MILLISECOND WORD-LEVEL TIMESTAMPS (e.g., 1.245). 
           CRITICAL: To save processing time, ONLY generate the timestamp JSON array starting 5 seconds BEFORE the 'viral_hook_start' and ending exactly 70 seconds AFTER the 'viral_hook_start'. DO NOT transcribe the entire song.
           Structure the 'lyrics' array EXACTLY like this:
           [
             {{
               "line": "I love you",
               "line_start": 0.0,
               "line_end": 3.0,
               "words": [
                 {{"word": "I", "start": 0.0, "end": 0.5}},
                 {{"word": "love", "start": 0.5, "end": 1.2}},
                 {{"word": "you", "start": 1.2, "end": 3.0}}
               ]
             }}
           ]
        4. Generate EXACTLY 30 unique visual scene prompts for '{user_style}'. Append: ", Cinematic lighting, highly detailed, dramatic shadows, masterpiece, sharp focus, 8k resolution, vertical portrait layout."
        Return ONLY raw JSON with keys 'viral_hook_start', 'lyrics', and 'scenes'.
        """
        
        safety_settings = {
            'HARM_CATEGORY_HARASSMENT': 'BLOCK_NONE', 'HARM_CATEGORY_HATE_SPEECH': 'BLOCK_NONE',
            'HARM_CATEGORY_SEXUALLY_EXPLICIT': 'BLOCK_NONE', 'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE'
        }
        
        models_to_try = ['gemini-3.5-flash', 'gemini-3.1-flash-lite', 'gemini-3-flash-preview', 'gemini-2.5-flash']
        response = None
        for i, model_name in enumerate(models_to_try):
            try:
                print(f"\n--- Attempting generation with {model_name}... (600s Timeout Limit) ---")
                print("    [Note: Generating massive timestamp JSON. This may take up to 2 minutes. Do not close server.]")
                model = genai.GenerativeModel(model_name)
                
                response = model.generate_content(
                    [prompt, audio_file], 
                    safety_settings=safety_settings,
                    request_options={"timeout": 600} 
                )
                print(f"--- Success! Data received from {model_name}. ---")
                break 
            except Exception as e:
                print(f"--- Model {model_name} failed or timed out: {e} ---")
                if i < len(models_to_try) - 1: 
                    print("--- Switching to next model... ---")
                    time.sleep(3)
                else: 
                    print("--- FATAL: All models failed or timed out. ---")
                    return None 

        if response:
            clean_json = response.text.replace('```json', '').replace('```', '').strip()
            return json.loads(clean_json)
        
    except Exception as e:
        print(f"--- Error: {e} ---")
        return None
    finally:
        try: genai.delete_file(audio_file.name)
        except: pass

def create_ken_burns_clip(image_prompt, duration=2.0, use_auth=True):
    keywords = re.sub(r'[^a-zA-Z\s]', '', image_prompt).split()
    search_term = " ".join(keywords[:6]) if len(keywords) >= 6 else "cinematic masterpiece"
    safe_search = urllib.parse.quote(search_term) 
    
    img_url = f"https://gen.pollinations.ai/image/{safe_search}?width=720&height=1280&nologo=true&seed={random.randint(1,999999)}&model=flux"
    path = os.path.join(FACTORY_DIR, f"temp_{uuid.uuid4().hex[:6]}.jpg")
    
    try:
        req = urllib.request.Request(img_url)
        req.add_header('User-Agent', 'Mozilla/5.0')
        
        # Only inject the API key if the wallet isn't empty
        if use_auth:
            req.add_header('Authorization', 'Bearer sk_ByFpcBKE26w42ZqST12snqN8uAMIk0IA')
        
        with urllib.request.urlopen(req, timeout=20) as resp:
            with open(path, 'wb') as f: f.write(resp.read())
            
        img = Image.open(path).resize((720, 1280), Image.Resampling.LANCZOS)
        base = ImageSequenceClip([np.array(img)], fps=24).set_duration(duration)
        clip = base.resize(lambda t: 1.0 + 0.12 * (t / duration)).crop(x_center=360, y_center=640, width=720, height=1280)
        os.remove(path)
        return clip
        
    except Exception as e: 
        # THE FIX: Intercept the 402 Empty Wallet Error immediately
        if hasattr(e, 'code') and e.code == 402:
            return "402_EXHAUSTED"
            
        print(f"        [Image Server Error: {e}]")
        if os.path.exists(path): os.remove(path)
        return None

def parse_timestamp(ts):
    if isinstance(ts, (int, float)): return float(ts)
    try: return float(str(ts).strip())
    except: return 0.0

def get_text_width(text, fontsize, font):
    if not text: return 0
    try:
        t1 = TextClip(text + "|", fontsize=fontsize, font=font, stroke_color='black', stroke_width=2.0)
        t2 = TextClip("|", fontsize=fontsize, font=font, stroke_color='black', stroke_width=2.0)
        return t1.w - t2.w
    except: return 0

@app.route('/generate', methods=['POST'])
def generate():
    if 'original_audio' not in request.files or 'cover_audio' not in request.files: 
        return jsonify({"status": "error", "message": "Missing audio files"}), 400
        
    artist = request.form.get('artist', 'Unknown')
    title = request.form.get('title', 'Unknown')
    visual_prompt = request.form.get('visual_prompt', 'Cinematic Masterpiece')
    
    run_id = uuid.uuid4().hex[:6]
    
    raw_upload_path = os.path.join(FACTORY_DIR, f"raw_upload_{run_id}.mp4") 
    clean_wav_path = os.path.join(FACTORY_DIR, f"orig_{run_id}.wav") 
    cover_path = os.path.join(FACTORY_DIR, f"cover_{run_id}.mp3")
    
    request.files['original_audio'].save(raw_upload_path)
    request.files['cover_audio'].save(cover_path)
    
    try:
        print("--- Converting input to pure WAV to bypass Windows errors ---")
        tmp_audio = AudioFileClip(raw_upload_path)
        tmp_audio.write_audiofile(clean_wav_path, logger=None)
        tmp_audio.close()
    except Exception as e:
        return jsonify({"status": "error", "message": f"Audio conversion failed: {e}"}), 500
    
    vocals_path = extract_vocals_with_demucs(clean_wav_path, FACTORY_DIR)
    if not vocals_path: return jsonify({"status": "error", "message": "Demucs failed"}), 500

    orchestration = get_lyrics_and_scenes_from_gemini(vocals_path, artist, title, visual_prompt)
    if not orchestration: return jsonify({"status": "error", "message": "Gemini failed"}), 500
    
    viral_start = parse_timestamp(orchestration.get("viral_hook_start", 0.0))
    clip_duration = 65.0 
    
    print("--- Gemini Brain Phase Complete! ---")
    print("--- Initiating V3 Master Audio Mix (Beat Drop Sync)... ---")
    try:
        lead_in_duration = 3.0
        intro_start = max(0, viral_start - lead_in_duration)
        
        intro_clip = AudioFileClip(clean_wav_path).subclip(intro_start, viral_start).fx(afx.audio_fadeout, 0.5)
        
        vocals_clip = AudioFileClip(vocals_path).volumex(0.20)
        cover_clip = AudioFileClip(cover_path).volumex(1.0)
        
        vocals_clip = vocals_clip.subclip(viral_start, min(viral_start + clip_duration, vocals_clip.duration))
        cover_clip = cover_clip.subclip(viral_start, min(viral_start + clip_duration, cover_clip.duration))
        
        main_drop = CompositeAudioClip([cover_clip, vocals_clip])
        main_drop = main_drop.fx(afx.audio_fadein, 0.1) 
        
        master_audio = concatenate_audioclips([intro_clip, main_drop])
        master_audio = CompositeAudioClip([master_audio, create_528hz_frequency(master_audio.duration)])
        print("--- Master Audio Mixed Successfully! ---")
    except Exception as e:
        print(f"Audio Mixing Error: {e}")
        return jsonify({"status": "error", "message": "Audio mixing failed"}), 500

    scenes = orchestration.get("scenes", [visual_prompt] * 30)
    
    clips = []
    total_visual_clips = int((master_audio.duration / 2.0) + 2) 
    print(f"--- Generating {total_visual_clips} Cinematic Visual Scenes... ---")
    
    last_successful_clip = None
    budget_exhausted = False

    for i in range(total_visual_clips): 
        print(f"    -> Rendering Scene {i+1} of {total_visual_clips}...")
        prompt = scenes[i % len(scenes)]
        clip_len = 0.5 if i < 4 else 2.0
        
        clip_added = False
        # We use 4 attempts to allow the fallback jump to execute safely
        for attempt in range(4):
            clip = create_ken_burns_clip(prompt, duration=clip_len, use_auth=not budget_exhausted)
            
            # THE FIX: If the wallet empties mid-generation, immediately shed the API key and go to the public pool
            if clip == "402_EXHAUSTED":
                print("       [API Wallet Empty] 402 Error. Dropping API Key and falling back to free public pool...")
                budget_exhausted = True
                time.sleep(3.0)
                continue 

            if clip:
                clips.append(clip)
                last_successful_clip = clip
                clip_added = True
                
                # Public pool requires a longer delay to prevent the IP ban
                if budget_exhausted:
                    print("       [Fallback Success] Delaying 15s to keep the free anonymous firewall happy...")
                    time.sleep(15.0)
                else:
                    print("       [Success] Delaying 9s to keep API firewall happy...")
                    time.sleep(9.0) # THE GOLDEN 9 SECOND DELAY
                break
            else:
                penalty = (attempt + 1) * 10.0 
                print(f"       [Failed] Waiting {penalty}s to let firewall cool down...")
                time.sleep(penalty) 
                
        if not clip_added:
            print("       [FATAL] Image failed completely. Reusing backup clip to keep audio synced.")
            if last_successful_clip:
                clips.append(last_successful_clip)
            else:
                black_frame = VideoClip(lambda t: np.zeros((1280, 720, 3), dtype=np.uint8), duration=clip_len)
                clips.append(black_frame)

    print("--- Visuals Complete! Stitching Final Masterpiece & Syncing Lyrics... ---")
    stitched = concatenate_videoclips(clips, method="compose").subclip(0, master_audio.duration)
    layers = [stitched.fx(vfx.mirror_x).fx(vfx.colorx, 1.15)]
    
    max_line_width = stitched.w * 0.85
    base_y_pos = stitched.h * 0.35
    line_spacing = 70
    space_width = get_text_width(" ", 50, 'Arial-Bold') 

    for item in orchestration.get("lyrics", []):
        line_start = parse_timestamp(item.get('line_start', item.get('start', 0.0))) - intro_start
        line_end = parse_timestamp(item.get('line_end', item.get('end', line_start + 4.0))) - intro_start
        
        if line_end <= 0 or line_start >= master_audio.duration: continue
        line_start = max(0, line_start)
        line_duration = max(0.1, line_end - line_start)
        
        words = item.get('words', [])
        wrapped_lines = []
        current_line_words = []
        current_line_width = 0 

        for w_data in words:
            w_start = parse_timestamp(w_data.get('start')) - intro_start
            w_end = parse_timestamp(w_data.get('end')) - intro_start
            if w_end <= 0: continue 
            
            w_start = max(0, w_start)
            w_dur = max(0.02, w_end - w_start)
            word_str = w_data.get('word', '').strip()
            if not word_str: continue
            
            word_w = get_text_width(word_str, 50, 'Arial-Bold')
            w_obj = {'str': word_str, 'w': word_w, 'start': w_start, 'dur': w_dur}
            
            if current_line_width + word_w > max_line_width and len(current_line_words) > 0:
                wrapped_lines.append(current_line_words)
                current_line_words = [w_obj]
                current_line_width = word_w + space_width
            else:
                current_line_words.append(w_obj)
                current_line_width += word_w + space_width
                
        if current_line_words: wrapped_lines.append(current_line_words) 

        for line_idx, line in enumerate(wrapped_lines):
            line_text = " ".join([w['str'] for w in line])
            txt_white = TextClip(line_text, fontsize=50, color='white', font='Arial-Bold', stroke_color='black', stroke_width=2.0)
            line_y = base_y_pos + (line_idx * line_spacing)
            layers.append(txt_white.set_start(line_start).set_duration(line_duration).set_position(('center', line_y)))
            
            current_char_idx = 0
            for w_obj in line:
                start_idx = line_text.find(w_obj['str'], current_char_idx)
                if start_idx == -1: start_idx = current_char_idx
                current_char_idx = start_idx + len(w_obj['str'])
                
                prefix_width = get_text_width(line_text[:start_idx], 50, 'Arial-Bold')
                word_blue = TextClip(w_obj['str'], fontsize=50, color='#00FFFF', font='Arial-Bold', stroke_color='black', stroke_width=2.0)
                abs_start_x = ((stitched.w - txt_white.w) / 2) + prefix_width
                
                layers.append(word_blue.set_start(w_obj['start']).set_duration(w_obj['dur']).set_position((abs_start_x, line_y)))
                
                def make_growing_bar_frame(t, max_w=word_blue.w, dur=w_obj['dur']):
                    progress = min(1.0, max(0.0, t / dur))
                    current_w = max(1, int(max_w * progress)) 
                    frame = np.zeros((6, current_w, 3), dtype=np.uint8)
                    frame[:, :, 1:] = 255
                    return frame 

                layers.append(VideoClip(make_growing_bar_frame, duration=w_obj['dur']).set_start(w_obj['start']).set_position((abs_start_x, line_y + 55)))

    final = CompositeVideoClip(layers).set_audio(master_audio)
    filename = f"Lyrics_Manifest_V3_{run_id}.mp4"
    final.write_videofile(os.path.join(FACTORY_DIR, filename), codec="libx264", audio_codec="aac", threads=2, preset="ultrafast")
    
    print(f"--- V3.0 MASTERPIECE COMPLETE: {filename} ---")
    return jsonify({"status": "ready", "filename": filename}) 

@app.route('/download', methods=['GET'])
def download():
    filename = request.args.get('filename')
    if not filename:
        files = [f for f in os.listdir(FACTORY_DIR) if f.endswith('.mp4')]
        if not files: return "No videos generated.", 404
        latest_file = max([os.path.join(FACTORY_DIR, f) for f in files], key=os.path.getmtime)
        filename = os.path.basename(latest_file)
    return send_file(os.path.join(FACTORY_DIR, filename), as_attachment=True, download_name=filename) 

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)