# DisasterLens v2.5 — Live image upload and query

## Run in Windows VS Code
1. Extract this ZIP. Open the extracted folder in VS Code.
2. Install Python 3.12 (recommended) or 3.13 and Node.js 22+.
3. In the VS Code PowerShell terminal run ` .\Start_All.cmd ` (without surrounding spaces inside the backticks).
   Alternatively run `.\Start_Vision.cmd` in one terminal and `npm start` in a second.
4. Open http://127.0.0.1:8787. Keep both terminals open. Initial Python dependency install and the pinned Mask2Former download require internet. The pretrained Mask2Former weights are not included in the ZIP. The trained U-Net and classifier checkpoints are included.
5. Wait until the readiness indicator says **All models loaded**. Expand Loading status to see every loaded model.
6. Upload original 1024 × 1024 JPEG, PNG or WebP before/after tiles (under 8 MB each), or pick a bundled CIT practice pair. Enter a question, confirm the same-area satellite pair, and press Run models & answer.
7. All eligible submitted pairs run new local inference, even an exact bundled practice pair. The overlay, building counts, local disaster prediction and question evidence are based on that new scene. Follow-up questions reuse that scene; Run models again clears it for a fresh run.
8. Choose OpenRouter + local models to validate previews and parse questions with the configured cloud model. During transient provider outages, the app uses user-confirmed local registration and local disaster classification; supported questions use local rules. Switch to Local models only to avoid cloud requests. Provider rejection and authorization failures remain visible.

## Verified
All ten model components loaded in a CPU test. A fresh run on bundled pair p39237af1 detected 96 footprints (48 no damage, 32 minor, 0 major, 2 destroyed, 14 unknown); disaster prediction: wind, low confidence (score 0.5107). Question API returned wind and 0 for the major-damage count. A quadrant comparison abstained because evidence was inconclusive. This is one real live-inference smoke test, **not an accuracy measurement**. See logs/live_ui_test.json. Existing 40-pair evaluation results and trained checkpoints are unchanged. The browser UI script and API regression tests pass; Windows/browser interaction was not tested on the user's computer.

## Privacy
The private ZIP retains your previously configured .env. Never share this archive or commit .env. Rotate the previously exposed key and replace it in .env. The first-run Python model download is independent of OpenRouter. Local mode never sends images or questions to OpenRouter.

## Regression tests
Run `npm test` to check existing API behavior and the new fresh-inference route.

---

# Prior v2.4 pipeline notes
The original technical documentation follows for reference. Its previous multi-step UI and cache workflow are superseded by v2.5 above.

# DisasterLens for VS Code — disaster classification (v2.4)

Extract the ZIP and open the folder containing server.mjs in VS Code. Install Node.js 22 or newer. In Terminal → New Terminal, run the following command.

```powershell
node server.mjs
```

Open http://127.0.0.1:8787 and keep the terminal open. You can also press F5 or double-click Start_Dashboard.cmd in Windows. Use Ctrl+C to stop the server. No npm install is needed. Run npm test to check all 40 practice pairs, the mocked OpenRouter interface and the recovery routes.

## Practice mode

The 40 CIT practice pairs and saved v2 predictions work offline. Choose CIT practice to switch pairs. The first pair shows 99 cached footprints. To run fresh predictions, use the Python service below.

## New images on Windows

Install 64-bit Python 3.12. Open a second PowerShell terminal in the same folder and run the launcher.

```powershell
.\Start_Vision.cmd
```

First use installs Python packages and downloads the pretrained Mask2Former weights (about 432 MB). Leave this terminal open once it says Ready. Choose Upload image pair, select matching 1024 × 1024 images, click Preview pair and then Run local models. The Python service uses port 8765 and accepts the local dashboard origin only. Fresh inference checks image alignment and may differ from cached predictions on the original grid. Keep these local services private.

## Questions and disaster type

The private archive contains the OpenRouter key you provided in the project-root .env file. The server reads it automatically and never sends it to the page. Do not share this archive, commit .env, or distribute it. The supplied key appeared in chat, so rotate it in your OpenRouter account for continued use and replace the value in .env with your new key.

Start the server with:

```powershell
node server.mjs
```

Refresh the dashboard and look for Nemotron ✓ after the key has loaded. Select Validate with Nemotron and then Analyze question. This calls nvidia/nemotron-3.5-super-vl:free through OpenRouter. Validation sends two image previews and parsing sends the question text. NVIDIA logs requests on the free endpoint. Avoid confidential or personal data. Free-tier rate limits apply.

To verify the live connection without starting the dashboard:

```powershell
node check-openrouter.mjs
```

### Image-validation recovery

Version 2.4 adds disaster-type classification in both cloud and local modes, and retains automatic recovery for question-answering failures. Stop any older server using Ctrl+C, extract this archive into a new folder, open that exact folder in VS Code and run node server.mjs. Refresh http://127.0.0.1:8787 using Ctrl+F5. The panel must display v2.4.

For included CIT practice images, click Verify CIT pair locally and then Analyze question. The application uses exact hashes and the trained cached predictions. No OpenRouter request is made in local mode. For custom images, start Start_Vision.cmd, wait for Ready, choose Use local mode, upload matched 1024 × 1024 images, and click Verify locally. Confirm the satellite views show the same area, then local registration and vision inference must succeed.

The local question parser supports counts by damage class and quadrant/half, most-damaged-quadrant comparisons, and half comparisons. It accepts the included supported practice question templates and similar wording. Unsupported or ambiguous questions return cannot be determined. Disaster type is predicted by the separately trained local image classifier when cloud classification is unavailable. The local question parser is deterministic and does not use reference answers.

The primary model is still Nemotron 3.5 Super VL. If its image call fails with a temporary service error, rate limit, malformed output or an inconclusive classification, the app tries free Google Gemma 4 26B and Gemma 4 31B through OpenRouter. An accepted, clear classification stops the chain. Explicit image rejection or invalid credentials stops the automatic fallback. If the endpoint is down, use local verification.

If both image endpoints are unavailable:

- For original CIT practice JPEGs, the app verifies both files' SHA-256 fingerprints against the cached official pair and restores its real model predictions automatically.
- For other 1024 × 1024 image pairs, start Start_Vision.cmd and wait for Ready. Select Recover locally after the image-service error. Confirm that both images are satellite views of the same area. The backend calls the local Python service and only accepts a successful technical alignment and inference result.
- When remote visual classification is unavailable, the local paired-image classifier supplies a tentative disaster type, source and model score. A low-confidence label needs review. The scene status identifies the verification method. The local fallback does not independently determine whether your custom images are satellite imagery; your visual confirmation is required. The app does not continue after an explicit image rejection.
- Nemotron still interprets natural-language questions via OpenRouter, and deterministic reasoning uses the vision building records. If the text endpoint returns 503, 429 or another temporary availability failure, the application parses supported questions locally and switches to local mode. The answer panel labels its source. Users can switch back to OpenRouter or retry cloud image validation. Invalid credentials and explicit rejection still produce errors when using OpenRouter.

OpenRouter provider tests: NVIDIA returned an image service 503; Google Gemma returned upstream 429, and the alternative NVIDIA Nano Omni and OpenRouter free router also returned 503. These errors originate from remote services. The primary Nemotron text integration is retained, and the local pipeline works independently of them. The free-model fallbacks are covered by integration tests using simulated provider availability. The live end-to-end test received 503/429/429 from the three image endpoints, recovered to the trained local prediction wind, and the live Nemotron text call returned HTTP 200 and the final disaster answer wind. The real Python service independently processed the re-uploaded pair with 96 detected building records and wind classification.

## New local disaster-type model

The new classifier is trained on the exact original 400 CIT pairs using only pixels from before/after imagery and the training disaster-type labels. Features include HSV/Lab color distributions, texture and edge statistics, before/after changes and regional summaries. A soft-voting ensemble combines Extra Trees, Random Forest and a standardized SVM. No practice reference labels, filenames or disaster IDs are used as features or training targets. Practice predictions are computed by the model and keyed by original image hashes so the 40 included pairs can work offline without Python.

| Disaster type | Correct / practice count |
|---|---:|
| Earthquake | 5 / 5 |
| Fire | 3 / 5 |
| Flooding | 10 / 10 |
| Tsunami | 5 / 5 |
| Volcano | 5 / 5 |
| Wind | 10 / 10 |
| Overall | 38 / 40 (95.00%) |

Balanced accuracy was 93.33%. The model confused two fire scenes with flooding and tsunami. Practice pairs are separate from training but share disaster events. These scores are not a guarantee on unseen disasters, and may not generalize to different regions or image acquisition conditions. Classifier scores are uncalibrated probability estimates, with medium or low confidence labels. Review all low-confidence results.

The pretrained disaster classifier is in vision/disaster_type.joblib. Run the trainer from the project root after downloading the exact dataset using vision/getdata.py:

```powershell
python vision/train_disaster.py
```

This writes disaster_metrics.json and disaster_predictions.json and updates the trained checkpoint. For a new image pair, the Python service performs the existing alignment and damage inference plus the new disaster classification. The scene stores disaster_prediction. For included pairs, the dashboard reads the precomputed local model output after matching the original image bytes. In offline mode, the question “What is the disaster type?” returns the local prediction.

If you want a specific additional OpenRouter vision fallback, set OPENROUTER_FALLBACK_VISION_MODEL in .env. Use an image-capable model ID. Only choose a paid model if you intend to consume credits. The default fallbacks are free; the main text model remains Nemotron.

The regression tests verified all 40 exact practice pairs and processed all 50 bundled practice questions with no external calls, including justified abstentions for 8 unsupported questions. A simulated text-endpoint HTTP 503 was recovered as HTTP 200. These checks measure operation and coverage, not benchmark answer accuracy.

To run the offline regression suite without consuming API quota:

```powershell
npm test
```

Optional live recovery test using one public CIT pair (sends imagery and a question to OpenRouter):

```powershell
npm run test:live
```

If the supplied key is revoked or replaced, update .env and restart the server. The .env.example file remains an empty template. Keep this archive and .env private.

## Code

The dashboard is in web/ui.html. The local server uses server.mjs and web/api.mjs. The vision folder contains the training and inference code and trained damage models. Only load trusted weights. The 400 training pairs are listed in training_pairs.jsonl. Their raw images are downloaded only if you run the optional training workflow.

## Data and method

The [CIT PS-04 dataset](https://huggingface.co/datasets/Tarakeshwaran/CIT_Hackathon_PS04_aerial), revision 91b2e8a626a5749085577fd1b766dbb0d02c492e, provided all 400 training pairs. The manifest in training_pairs.jsonl lists them. These pairs contain 31,238 labeled undamaged, 1,060 minor, 1,707 major and 2,078 destroyed footprints. The new models used these 36,083 classified examples. No new external training data was used. The 40 separate CIT practice pairs provided development feedback. Their IDs are disjoint from training IDs. No practice labels were fitted as model inputs or training targets. Model and threshold choices used the practice scores. Use unseen data for a blind evaluation.

The existing pretrained Mask2Former Swin-B and 12-epoch CIT U-Net were retained. A new CNN trains on 40 × 40 before/after crops and footprint masks with class-balanced sampling, rotations, flips and brightness variations for 15 epochs. Separate trees pool U-Net decoder activations and local texture, edge, color and cross-image similarity features. The major-damage rule requires both strong damage evidence and support from a major-versus-minor classifier. Two classifiers help separate minor damage from undamaged roofs. The original destroyed classifier is retained. Borderline labels can become unknown. The fusion thresholds in vision/fusion.py are empirical and the system reports no calibrated confidence. See vision/registration.txt for alignment limitations.

## Reproducing the update

The trained checkpoints are ready to use. To rebuild the new components in a fresh copy of the extracted folder with the supplied U-Net and original aggregation model, run these commands from its root in an activated environment with requirements.txt installed. The downloader requires curl. CPU training, image downloading and evaluation take time. Check that 400 training and 40 practice pairs were downloaded. Training replaces v2 weights.

```text
python vision/getdata.py
python vision/fit.py
python vision/crops.py
python vision/texture.py
python vision/roof.py --all
python vision/refit.py forest hist
python vision/specialist.py
python vision/minor.py
python vision/predict.py
python vision/evaluate_v2.py
```

The ZIP includes footprints.json for scoring without rerunning Mask2Former. The last script writes metrics_v2.json and predictions_v2.json. The original U-Net training script is included for reference. Rebuilding the original U-Net can change weights and requires regenerating its original aggregation model. Use the supplied checkpoints for comparison. Practice scores are pixel-level measures of the complete segmentation and damage pipeline. They do not measure question-answering accuracy or exact building counts. This prototype is intended for research. Review results manually, especially minor and major damage.

## Comparing both versions on the same 40 practice scenes

| Metric | Previous | CIT v2 |
|---|---:|---:|
| Macro F1 | 33.92% | 43.76% |
| Minor damage F1 | 14.53% | 20.57% |
| Major damage F1 | 1.12% | 28.31% |
| No damage F1 | 71.43% | 76.75% |
| Destroyed F1 | 48.57% | 49.40% |
| Pixel accuracy | 92.80% | 95.07% |
| Building footprint IoU | 58.50% | 66.55% |

Mask2Former processes the original image and four 512 × 512 regions with up to 64 pixels of extra context. A weighted blend of whole-image and tile scores (65% and 35%) feeds a watershed algorithm that separates touching buildings. This takes five segmentation passes per pair. Practice results use the original aligned images. The service checks and adjusts alignment on new uploads, so it can produce different results.

The scoring script pools pixels across all scenes, counts both missed buildings and extra detections, ignores unlabeled reference pixels, and penalizes unknown predictions on labeled buildings. Macro F1 averages the F1 scores of the four damage classes equally. The confusion matrices include background. Minor damage remains difficult. The practice set guided both model development and threshold adjustment, so these scores are not a blind test. Inspect the source images before using a classification. The logs for individual classifiers use different subsets and feature inputs. Use the two metrics JSON files for the end-to-end comparison.
