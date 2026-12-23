#!/usr/bin/env python3
"""
Sarvam.ai TTS API Wrapper for the MuseTalk dashboard
Copied from HeyGem webapp_chatterbox/sarvam_tts.py. Changes here: a failed chunk or merge
raises (it used to be skipped, dropping sentences), and 429/5xx responses are retried.
Bulbul v3: 11 Indian languages + English (en-IN), 37 speakers, default speaker "ritu".
Text is split into chunks (CHUNK_CHARS) and merged with ffmpeg.
"""
import requests
import json
import os
import time

class SarvamTTS:
    """Wrapper for Sarvam.ai Text-to-Speech API"""
    
    SUPPORTED_LANGUAGES = {
        'kannada': 'kn-IN',
        'hindi': 'hi-IN',
        'bengali': 'bn-IN',
        'tamil': 'ta-IN',
        'telugu': 'te-IN',
        'malayalam': 'ml-IN',
        'marathi': 'mr-IN',
        'gujarati': 'gu-IN',
        'punjabi': 'pa-IN',
        'odia': 'od-IN',
        'assamese': 'as-IN',   # NOTE: as-IN is not in Sarvam's documented v3 language list
        'english': 'en-IN'
    }

    MODEL = 'bulbul:v3'
    DEFAULT_SPEAKER = 'ritu'
    CHUNK_CHARS = 400          # v3 allows 2500 chars/request; smaller chunks keep latency/risk low

    # Bulbul v3 speakers (lowercase, case-sensitive). Source: docs.sarvam.ai
    MALE_SPEAKERS = [
        'shubh', 'aditya', 'rahul', 'rohan', 'amit', 'dev', 'ratan', 'varun',
        'manan', 'sumit', 'kabir', 'aayan', 'ashutosh', 'advait', 'anand',
        'tarun', 'sunny', 'mani', 'gokul', 'vijay', 'mohit', 'rehan', 'soham',
    ]
    FEMALE_SPEAKERS = [
        'ritu', 'priya', 'neha', 'pooja', 'simran', 'kavya', 'ishita', 'shreya',
        'roopa', 'tanya', 'shruti', 'suhani', 'kavitha', 'rupali',
    ]
    SPEAKERS = MALE_SPEAKERS + FEMALE_SPEAKERS

    # Old v2 names / UI gender hints -> v3 equivalents (v2 names are rejected by v3)
    SPEAKER_ALIASES = {
        'male': 'shubh', 'female': 'ritu',
        'abhilash': 'shubh', 'karun': 'rahul', 'hitesh': 'amit',
        'anushka': 'ritu', 'manisha': 'priya', 'vidya': 'pooja', 'arya': 'neha',
    }

    # ── Bulbul v4 Flash ── voice IDs are <name>_<language>_<style>; list taken from the live API
    MODEL_V4 = 'bulbul:v4-flash'
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sarvam_voices_v4.json')) as _f:
        V4_SPEAKERS = json.load(_f)
    V4_DEFAULTS = {
        'english': 'ritu_en_edtech', 'hindi': 'ritu_hi_edtech', 'marathi': 'ritu_mr_narration',
        # no "ritu" v4 voice for these languages
        'bengali': 'roopa_bn_conversational', 'gujarati': 'pooja_gu_conversational',
        'kannada': 'chaitra_kn_narration', 'punjabi': 'harpreet_pa_narration',
        'tamil': 'gokul_ta_narration', 'telugu': 'kavitha_te_narration',
        'assamese': 'kangkana_as_conversational',
        # no dedicated v4 voices (Hindi voice is accepted by the API; quality unverified)
        'malayalam': 'ritu_hi_edtech', 'odia': 'ritu_hi_edtech',
    }

    @classmethod
    def resolve_v4_speaker(cls, speaker, language):
        """Return a valid v4 Flash voice ID; anything else falls back to the language default."""
        name = (speaker or '').strip().lower()
        if name in cls.V4_SPEAKERS:
            return name
        default = cls.V4_DEFAULTS.get(language.lower(), 'ritu_en_edtech')
        if name and name != cls.DEFAULT_SPEAKER:
            print(f"   ⚠️ Sarvam: speaker {speaker!r} is not a v4 Flash voice → using {default!r}")
        return default

    @classmethod
    def resolve_speaker(cls, speaker):
        """Return a valid v3 speaker; unknown/legacy names fall back to the default (ritu)."""
        name = (speaker or '').strip().lower()
        if name in cls.SPEAKERS:
            return name
        if name in cls.SPEAKER_ALIASES:
            return cls.SPEAKER_ALIASES[name]
        if name:
            print(f"   ⚠️ Sarvam: speaker {speaker!r} is not a Bulbul v3 voice → using {cls.DEFAULT_SPEAKER!r}")
        return cls.DEFAULT_SPEAKER
    
    def __init__(self, api_key):
        """
        Initialize Sarvam TTS client
        
        Args:
            api_key: Sarvam.ai API key
        """
        self.api_key = api_key
        self.base_url = "https://api.sarvam.ai/text-to-speech"
        
        if not api_key:
            print("⚠️  Warning: Sarvam API key not provided")
            
    def _split_text(self, text, max_chars=250):
        """Split text into chunks respecting sentence boundaries"""
        if len(text) <= max_chars:
            return [text]
            
        chunks = []
        # Split by common Indian language delimiters
        # Danda (single and double), Question mark, Exclamation, Full stop
        import re
        sentences = re.split(r'(?<=[।॥?!.])\s+', text)
        
        current_chunk = ""
        
        for sentence in sentences:
            if not sentence.strip():
                continue
                
            # If single sentence is too long, force split it
            if len(sentence) > max_chars:
                # If current chunk has data, append it first
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # Split long sentence by spaces (words)
                words = sentence.split()
                temp_chunk = ""
                for word in words:
                    if len(temp_chunk) + len(word) + 1 <= max_chars:
                        temp_chunk += word + " "
                    else:
                        chunks.append(temp_chunk.strip())
                        temp_chunk = word + " "
                if temp_chunk:
                    chunks.append(temp_chunk.strip())
                    
            elif len(current_chunk) + len(sentence) + 1 <= max_chars:
                current_chunk += sentence + " "
            else:
                chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
                
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        return chunks

    def _merge_audio_files(self, file_paths, output_path):
        """Merge multiple audio files using ffmpeg"""
        if not file_paths:
            return False
            
        list_file = f"{output_path}_list.txt"
        
        try:
            # Create ffmpeg concat list
            with open(list_file, 'w') as f:
                for path in file_paths:
                    f.write(f"file '{path}'\n")
            
            # Use ffmpeg to concat
            import subprocess
            cmd = [
                'ffmpeg', '-y', '-f', 'concat', '-safe', '0',
                '-i', list_file, '-c', 'copy', output_path
            ]
            
            subprocess.run(cmd, check=True, capture_output=True)
            return True
            
        except Exception as e:
            print(f"   ❌ Error merging audio: {e}")
            return False
        finally:
            if os.path.exists(list_file):
                try:
                    os.remove(list_file)
                except:
                    pass

    def generate(self, text, language='kannada', speaker='ritu', task_id=None, output_dir=None, model=None):
        """
        Generate TTS audio using Sarvam.ai with chunking strategy
        """
        # Get language code
        lang_code = self.SUPPORTED_LANGUAGES.get(language.lower())
        if not lang_code:
            raise ValueError(f"Unsupported language: {language}. Supported: {list(self.SUPPORTED_LANGUAGES.keys())}")
        
        # v4 Flash when asked for explicitly, or when the speaker is a v4 voice ID
        if model == self.MODEL_V4 or (speaker or '').strip().lower() in self.V4_SPEAKERS:
            model = self.MODEL_V4
            speaker = self.resolve_v4_speaker(speaker, language)
        else:
            model = self.MODEL
            speaker = self.resolve_speaker(speaker)

        # Default output directory
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp')
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Step 1: Split text into chunks
        chunks = self._split_text(text, max_chars=self.CHUNK_CHARS)
        print(f"   🌐 Sarvam.ai ({model}, speaker={speaker}, {lang_code}): "
              f"{len(chunks)} chunk(s) (max {self.CHUNK_CHARS} chars)")
        print(f"      Original length: {len(text)} chars")
        
        # Step 2: Generate audio for each chunk
        temp_files = []
        base_filename = task_id if task_id else f"sarvam_{int(time.time())}"
        
        try:
            for i, chunk in enumerate(chunks):
                if not chunk.strip(): continue
                
                print(f"      Processing chunk {i+1}/{len(chunks)} ({len(chunk)} chars)...")
                
                headers = {
                    'api-subscription-key': self.api_key,
                    'Content-Type': 'application/json'
                }
                
                payload = {
                    'text': chunk,
                    'language_code': lang_code,
                    'speaker': speaker,
                    'model': model,
                    'pace': 1.0,
                    'speech_sample_rate': 24000,
                }
                
                for attempt in range(4):
                    response = requests.post(
                        self.base_url,
                        headers=headers,
                        json=payload,
                        timeout=120
                    )
                    if response.status_code != 429 and response.status_code < 500:
                        break
                    if attempt < 3:
                        time.sleep(2 ** (attempt + 1))
                
                if response.status_code == 200:
                    result = response.json()
                    if 'audios' in result and len(result['audios']) > 0:
                        import base64
                        audio_base64 = result['audios'][0]
                        audio_bytes = base64.b64decode(audio_base64)
                        
                        chunk_path = os.path.join(output_dir, f"{base_filename}_part_{i}.wav")
                        with open(chunk_path, 'wb') as f:
                            f.write(audio_bytes)
                        temp_files.append(chunk_path)
                    else:
                        raise RuntimeError(f"Sarvam returned no audio for part {i+1}/{len(chunks)}")
                else:
                    raise RuntimeError(f"Sarvam error on part {i+1}/{len(chunks)}: "
                                       f"HTTP {response.status_code} - {response.text[:300]}")
            
            if not temp_files:
                raise Exception("Failed to generate any audio chunks")
            
            # Step 3: Merge chunks
            output_filename = f"{base_filename}.wav"
            output_path = os.path.join(output_dir, output_filename)
            
            final_path = None
            
            if len(temp_files) == 1:
                # Just move the single file
                if os.path.exists(output_path): os.remove(output_path)
                os.rename(temp_files[0], output_path)
                final_path = output_path
                print(f"   ✅ Single chunk saved to {output_path}")
            else:
                # Merge multiple files
                if self._merge_audio_files(temp_files, output_path):
                    final_path = output_path
                    print(f"   ✅ Merged {len(temp_files)} chunks to {output_path}")
                    # Cleanup temp files
                    for tmp in temp_files:
                        if os.path.exists(tmp): os.remove(tmp)
                else:
                    raise RuntimeError("Could not join the Sarvam audio parts")
            
            if final_path:
                file_size = os.path.getsize(final_path)
                print(f"   ✅ Sarvam.ai audio complete: {os.path.basename(final_path)} ({file_size:,} bytes)")
                return final_path
            else:
                raise Exception("Audio generation failed")
            
        except Exception as e:
            print(f"   ❌ Sarvam TTS Error: {e}")
            import traceback
            traceback.print_exc()
            raise
