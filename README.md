# Pixeltable Multimodal Lab

Three multimodal AI experiments built on [Pixeltable](https://github.com/pixeltable/pixeltable) with open models, run locally and on Pixeltable Cloud (beta): sound effects for silent films, a hallucination checker for vision-language models, and a lecture you can search by meaning and watch in five languages.

**Write-up:** [Teaching a Pipeline to Hear Silent Films](https://vinodanbalagan.substack.com/p/teaching-a-pipeline-to-hear-silent) (The Meta Gradient)

| Project | Question | Watch |
|---|---|---|
| [Silent Film Foley](#1-silent-film-foley-silent_film_foley) | Can a pipeline choose and place sound effects for a silent film? | [The General, v0 vs v3](https://vimeo.com/1256757431) · [Spring, v3](https://vimeo.com/1256758093) |
| [Hallucination Spotter](#2-hallucination-spotter-hallucination_spotter) | Does a VLM mention objects that aren't in the frame? | [GIF below](#2-hallucination-spotter-hallucination_spotter) |
| [Multilingual lecture](#3-multilingual-lecture-lecture) | Can a lecture be searched by meaning and subtitled in five languages? | [GIF below](#3-multilingual-lecture-lecture) |

---

## 1. Silent Film Foley (`silent_film_foley/`)

Can a pipeline choose sound effects for a silent film, and place them at the right moment?

<table>
<tr>
<td width="50%"><a href="https://vimeo.com/1256757431"><img src="media/cannon_v0_v3_thumb.jpg" alt="The General (1926), v0 vs v3, watch on Vimeo"></a><br><b>The General (1926):</b> the cannon scene with v0, then v3. <a href="https://vimeo.com/1256757431">Watch on Vimeo</a></td>
<td width="50%"><a href="https://vimeo.com/1256758093"><img src="media/spring_v3_thumb.jpg" alt="Spring (2019) with the v3 soundtrack, watch on Vimeo"></a><br><b>Spring (2019):</b> original soundtrack removed and rebuilt by v3. <a href="https://vimeo.com/1256758093">Watch on Vimeo</a> · <a href="https://studio.blender.org/films/spring/">original film</a></td>
</tr>
</table>

**v0: captions as the bridge.** A frame every 2 s is captioned with BLIP, the caption becomes a sound query, and CLAP searches 200 ESC-50 clips. It runs end to end, including on Pixeltable Cloud (1 vCPU / 2 GB), but the sounds are mostly wrong: captions describe what is visible, not what happens, so a visible cannon triggers an explosion before it fires.

```
sounds (ESC-50) -> CLAP audio embedding index
clip -> frame every 2 s -> BLIP caption -> sound prompt -> nearest sounds (CLAP text search)
     -> soundtrack -> with_audio -> MP4
```

**v1 and v2: a vision-language model watches.** A local VLM described the action per shot (v1) and in overlapping 4 s windows with a running story (v2). Stored 4 fps stills showed the frames were correct but the model's reading was not:

- at ~1 fps, fast actions (the staff strike in *Spring*) were never sent to the model;
- actions cross camera cuts (the cannonball lands across a cut and is never shown);
- a running story carried an early mistake ("water") through every later window.

<img src="media/cannon_contact_sheet.jpg" alt="Contact sheet of stored stills around the cannon firing" width="100%">

*Stored stills at 4 fps: the cannon fires at 26.77 s, and at 28.27 s the film cuts inside the cab, so the landing is never shown. Reading these settled timing questions that pausing a video player could not.*

**v3: separate perception from sound.** The action log is written from the stored stills (an oracle for perception, `ground_truth/*_foley.csv`), so the rest of the pipeline is tested on a correct description of the action.

- Each row is phrased as sound words: source, material, action, where it is heard from.
- CLAP searches a CC0 / CC-BY subset of FSD50K with three phrasings per row, merged by reciprocal rank fusion.
- Rows below a similarity threshold stay silent, because a wrong sound is worse than none.
- Ambience and events are separate layers, and a MusicGen score is a stored computed column, so changing the mix never regenerates audio.

```
ground_truth/<clip>_foley.csv -> foley_v3/log (3 sound-word queries per row)
      -> CLAP search per query (FSD50K library) -> rank fusion -> threshold
      -> ambience + event layers + MusicGen score -> with_audio -> MP4
```

**Result:** v3 does not sound like the original *Spring* soundtrack, which was designed by hand, but it comes much closer than v0. The sound side of Foley is largely a retrieval and timing problem once the action is described correctly; the open problem is getting a model to write that description from the footage.

---

## 2. Hallucination Spotter (`hallucination_spotter/`)

Does a vision-language model mention objects that aren't in the frame?

<img src="media/hallucination_spotter.gif" alt="Street scene with VLM mentions checked against YOLOX detections" width="100%">

```
video -> frames (1 fps) -> Gemma 4 caption (LM Studio) -> objects mentioned
                        -> YOLOX detections            -> objects detected
      -> hallucinated = mentioned - detected   (CHAIR-i)
      -> omitted      = detected - mentioned
      -> annotated frames -> make_video -> MP4 / GIF
```

**Result** (19 s street scene, reasoning off): 52 COCO objects mentioned, 4 flagged (CHAIR-i 8%). Each flagged object was detected in the neighbouring frames, so these look like detector misses rather than hallucinations. The clearer pattern was omission: people were detected in most frames but rarely mentioned. Word matching also produced false flags ("pedestrian overpass" → person, truck "beds" → bed), which the matcher now filters.

---

## 3. Multilingual lecture (`lecture/`)

Search a lecture by meaning and watch a segment in five languages.

<img src="media/lecture_five_languages.gif" alt="The same lecture line subtitled in English, Spanish, French, German and Chinese" width="100%">

*The same line from Patrick Winston's "How to Speak" in all five subtitle tracks.*

```
lecture video -> extract_audio -> Whisper (base.en) -> 705 timed segments -> sentence-embedding index
segment 56:49-58:47 -> subtitle lines -> opus-mt translation (es, fr, de, zh) as computed columns
      -> one MP4 with five selectable subtitle tracks + .srt / .vtt per language
```

**Result:** Whisper `base.en` scored 5.7% WER against MIT's official captions. "How should a talk end?" finds 54:30 ("This is the worst possible way to end a talk."), though the question shares almost none of those words.

---

## Running

```bash
uv sync && source .venv/bin/activate

# Silent Film Foley v0 (clips cut into silent_film_foley/data/)
pxt schema update silent_film_foley/app.py pxt://<org>:main   # or /foley for local
python -m silent_film_foley.load_data pxt://<org>:main
python -m silent_film_foley.render pxt://<org>:main

# Silent Film Foley v3 (local)
python -m silent_film_foley.fsd_library     # build the FSD50K sound library
python -m silent_film_foley.oracle          # action log -> sound search
FOLEY_DIR=foley_v3 TAG=v3 python -m silent_film_foley.v1_render

# Hallucination Spotter (local; LM Studio serving a vision model on :1234)
python -m hallucination_spotter.spotter
python -m hallucination_spotter.render

# Multilingual lecture (lecture video and official captions in lecture/data/)
python -m lecture.transcribe                         # transcribe + index
python -m lecture.transcribe "how should a talk end" # search by meaning
python -m lecture.accuracy                           # WER against the official captions
python -m lecture.subtitles                          # translate + subtitled MP4
```

The code uses Pixeltable's notebook-style API (`pxt.create_table`, `add_computed_column`) on version 0.7.18 (October 2026). Current Pixeltable recommends `TableModel` classes in `app.py` for applications.

### Data

- **Silent Film Foley:** `load_data` downloads the ESC-50 sounds from Hugging Face, and `fsd_library` builds the FSD50K library. Place the film clips in `silent_film_foley/data/`.
- **Hallucination Spotter:** uses a sample video from Pixeltable's docs. The VLM is any OpenAI-compatible server with a vision model: set `VLM_BASE_URL` and `VLM_MODEL` (defaults: LM Studio on `localhost:1234`, `google/gemma-4-12b`).
- **Multilingual lecture:** "How to Speak" (MIT OpenCourseWare, RES.TLL-005) and its official captions, in `lecture/data/`.

Videos and audio are not committed; `media/` holds the previews shown above.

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
