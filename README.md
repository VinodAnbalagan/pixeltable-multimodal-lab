# Pixeltable Multimodal Lab

Multimodal AI experiments built on [Pixeltable](https://docs.pixeltable.com) with open models, run locally and on Pixeltable Cloud (beta).

## Projects

### 1. Hallucination Spotter (`hallucination_spotter/`)

Does a vision-language model mention objects that aren't in the frame?

```
video -> frames (1 fps) -> Gemma 4 caption (LM Studio) -> objects mentioned
                        -> YOLOX detections            -> objects detected
      -> hallucinated = mentioned - detected   (CHAIR-i)
      -> omitted      = detected - mentioned
      -> annotated frames -> make_video -> MP4 / GIF
```

**v0 result** (19 s street scene, reasoning off): 52 COCO objects mentioned, 4 flagged (CHAIR-i 8%). Each flagged object was detected in the neighbouring frames, so these look like detector misses rather than model hallucinations. The clearer pattern was omission: people were detected in most frames but rarely mentioned. Word-matching also produced false flags ("pedestrian overpass" → person, truck "beds" → bed), which the matcher now filters.

**Next:** count an object as present if it is detected within ±1 s; compare reasoning on/off; test stylised animation (Blender open movies).

### 2. Silent Film Foley (`silent_film_foley/`)

Can a pipeline choose sound effects for a silent film?

```
sounds (ESC-50, 200 clips, 50 categories, uncurated) -> CLAP audio embedding index
clips (Buster Keaton, The General, 1926) -> scenes (frame every 2 s)
      -> BLIP caption -> sound prompt -> nearest sounds (CLAP text search)
      -> soundtrack -> with_audio -> MP4
```

Runs on Pixeltable Cloud (1 vCPU / 2 GB): BLIP, CLAP and the audio index all compute there.

**v0 result:** the pipeline works end to end, but the sound choices are poor. Captions describe what is visible, not what happens, so a visible cannon triggers explosion sounds before it fires; single frames miss events; low-confidence matches still play; and the library lacks key sounds (explosion, crash, outdoor train). BLIP errors also carry through (a caption with a hallucinated dog retrieves sheep and dog sounds).

**v1 and v2:** a local vision-language model described the action per shot (v1) and in overlapping 4 s windows with a running story (v2). Stored 4 fps stills showed the frames were correct but the model's reading was not: at ~1 fps fast actions were never seen, actions crossed camera cuts, and a running story carried early mistakes forward.

**v3 (current):** perception and sound are separated. The action log is written from the stored stills (an oracle for perception, `ground_truth/*_foley.csv`), each row phrased as sound words (source, material, action, where heard). CLAP searches a CC0 / CC-BY subset of FSD50K with three phrasings per row, merged by reciprocal rank fusion, and rows below a similarity threshold stay silent. Ambience and events are separate layers, and a MusicGen score is a stored computed column. On *Spring* (2019), with its original soundtrack removed, v3 comes much closer to the original than v0.

```
ground_truth/<clip>_foley.csv -> foley_v3/log (3 sound-word queries per row)
      -> CLAP search per query (FSD50K library) -> rank fusion -> threshold
      -> ambience + event layers + MusicGen score -> with_audio -> MP4
```

### 3. Multilingual lecture (`lecture/`)

Search a lecture by meaning and watch a segment in five languages.

```
lecture video -> extract_audio -> Whisper (base.en) -> 705 timed segments -> sentence-embedding index
segment 56:49-58:47 -> subtitle lines -> opus-mt translation (es, fr, de, zh) as computed columns
      -> one MP4 with five selectable subtitle tracks + .srt / .vtt per language
```

**Result:** Whisper `base.en` scored 5.7% WER against MIT's official captions. "How should a talk end?" finds 54:30 ("This is the worst possible way to end a talk.").

## Running

```bash
uv sync && source .venv/bin/activate

# Hallucination Spotter (local; LM Studio serving a vision model on :1234)
python -m hallucination_spotter.spotter
python -m hallucination_spotter.render

# Silent Film Foley (clips cut into silent_film_foley/data/)
pxt schema update silent_film_foley/app.py pxt://<org>:main   # or /foley for local
python -m silent_film_foley.load_data pxt://<org>:main
python -m silent_film_foley.render pxt://<org>:main

# Silent Film Foley v3 (local)
python -m silent_film_foley.fsd_library     # build the FSD50K sound library
python -m silent_film_foley.oracle          # action log -> sound search
FOLEY_DIR=foley_v3 TAG=v3 python -m silent_film_foley.v1_render

# Multilingual lecture (lecture video and official captions in lecture/data/)
python -m lecture.transcribe                         # transcribe + index
python -m lecture.transcribe "how should a talk end" # search by meaning
python -m lecture.accuracy                           # WER against the official captions
python -m lecture.subtitles                          # translate + subtitled MP4
```

Code here uses the notebook-style API (`pxt.create_table`, `add_computed_column`) on Pixeltable 0.7.18 (October 2026). Current Pixeltable recommends `TableModel` classes in `app.py` for applications.

### Data

- **Hallucination Spotter:** no files needed; it uses a sample video from Pixeltable's docs. The VLM is any OpenAI-compatible server with a vision model: set `VLM_BASE_URL` and `VLM_MODEL` (defaults: LM Studio on `localhost:1234`, `google/gemma-4-12b`).
- **Silent Film Foley:** `load_data` downloads the ESC-50 sounds from Hugging Face automatically. The three Keaton clips and example outputs are attached to the GitHub release; place the clips in `silent_film_foley/data/`.

Media files are not committed to the repository.

## Credits

- *The General* (1926), Buster Keaton: public domain.
- *Spring* (2019), Blender Studio: CC BY.
- *How to Speak*, Patrick Winston, MIT OpenCourseWare (RES.TLL-005): CC BY-NC-SA. Subtitled versions are shared under the same license.
- ESC-50: K. J. Piczak, *ESC: Dataset for Environmental Sound Classification* (CC BY-NC).
- FSD50K: Fonseca et al.; only CC0 and CC-BY clips are used.
- Models: Gemma 4, YOLOX, BLIP (Salesforce), CLAP (LAION), MusicGen (Meta, CC-BY-NC weights), Whisper (OpenAI), opus-mt (Helsinki-NLP), all-MiniLM-L6-v2.
- CHAIR metric: Rohrbach et al., *Object Hallucination in Image Captioning* (2018).

## Beta feedback

Notes for the Pixeltable team are in [FEEDBACK.md](FEEDBACK.md).
