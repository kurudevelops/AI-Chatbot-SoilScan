# AgriBot evaluation

Training corpus: 309 annotated utterances (694 after augmentation). None of the test questions appear in the training patterns. Confidence thresholds (0.45 / margin 0.15) were fixed before testing.

## Test set A (original): 54 questions (`src/data/test_set.csv`)

Real user queries from `unanswered.csv` plus author-written paraphrases in English and Ilokano, including Ilokano questions mixed with Tagalog words.

| System | Overall | existing intents | new capability | out-of-scope (reject) | en | il | tl-mixed |
|---|---|---|---|---|---|---|---|
| v1: word BoW + MLP (original) | 20/54 (37%) | 14/37 | 0/11 | 6/6 | 14/31 | 3/12 | 3/11 |
| v2: char+word TF-IDF + LR | 41/54 (76%) | 24/37 | 11/11 | 6/6 | 27/31 | 9/12 | 5/11 |
| v2 + lexicon normalization | 42/54 (78%) | 25/37 | 11/11 | 6/6 | 27/31 | 9/12 | 6/11 |
| v2 + normalization + augmentation | 44/54 (81%) | 27/37 | 11/11 | 6/6 | 28/31 | 9/12 | 7/11 |

Remaining errors (v2 + normalization + augmentation):

- 'how do they know the npk of its low?': expected npk_levels, got none
- 'anya usarek no awan ti phosporus ko': expected fertilizer_guidance, got explain_npk
- 'anya mabalin ko nga usaren nu awan ti bone meal': expected fertilizer_guidance, got none
- 'Magandang umaga': expected greeting, got none
- 'Kasanu ti kinatama ti AI?': expected ai_accuracy, got ai_process
- 'Paano kunan ng litrato ang lupa': expected scanning_method, got none
- 'pulang lupa ano ibig sabihin': expected soil_color_red, got none
- 'what does 0 mean in the result': expected npk_levels, got none
- 'how does the scanner figure out the nutrients': expected ai_process, got none
- 'anong algorithm ang ginamit': expected ai_process, got none

## Test set B (new): 70 questions (`src/data/test_set_v2.csv`)

English and Ilokano questions written by the authors before the December 16 data was added, then frozen (SHA-256 recorded in the paper).

| System | Overall | existing intents | new capability | out-of-scope (reject) | en | il |
|---|---|---|---|---|---|---|
| v1: word BoW + MLP (original) | 25/70 (36%) | 19/50 | 0/14 | 6/6 | 11/35 | 14/35 |
| v2: char+word TF-IDF + LR | 49/70 (70%) | 34/50 | 10/14 | 5/6 | 21/35 | 28/35 |
| v2 + lexicon normalization | 48/70 (69%) | 33/50 | 10/14 | 5/6 | 21/35 | 27/35 |
| v2 + normalization + augmentation | 49/70 (70%) | 34/50 | 11/14 | 4/6 | 21/35 | 28/35 |

Remaining errors (v2 + normalization + augmentation):

- 'hi there can you help me': expected greeting, got none
- 'see you next time': expected goodbye, got none
- 'Mapagtalkan kadi ti AI?': expected ai_accuracy, got ai_limitations
- 'how close should the camera be to the soil': expected scanning_method, got none
- 'the soil in our farm is orange': expected soil_color_red, got none
- 'Ania ti ikabilko no nababa ti potassium?': expected fertilizer_guidance, got none
- 'Mabalin kadi ti takki ti manok kas abono?': expected fertilizer_guidance, got none
- 'what does a score of 2 mean': expected npk_levels, got none
- 'is high nitrogen good or bad': expected npk_levels, got none
- 'Ania ti 0 iti resulta?': expected npk_levels, got none
- 'which models are inside the app': expected ai_process, got none
- 'how is the photo turned into a prediction': expected ai_process, got ai_accuracy
- 'Kasano nga ammo ti app ti NPK manipud iti ladawan?': expected ai_process, got none
- 'can you tell nutrients just from the colour': expected color_correlation, got none
- 'does red colour mean low nitrogen': expected color_correlation, got none
- 'No nangisit ti daga adu kadi ti nitrogen?': expected color_correlation, got none
- 'what does this result tell me': expected my_scan_result, got none
- 'is my soil healthy based on the scan': expected my_scan_result, got scanning_method
- 'describe the soil I uploaded': expected describe_soil, got none
- 'who won the basketball game': expected none, got ai_process
- 'Ania ti oras itan?': expected none, got explain_npk
