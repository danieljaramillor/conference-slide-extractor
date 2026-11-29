# Conference Slide Extractor 2.17.0

- Choose a screenshot folder directly or submit a ZIP. The automatic deck is saved as a folder as soon as the batch finishes.
- Open the slide folder from the batch list or save the current selection from the review screen. Review and ZIP export are available when needed.
- The extractor checks whole-word OCR differences against the native captures so it can merge more repeats and retain genuine changes. It prefers the unobscured capture when a cursor causes an OCR mismatch.
- The extractor skips verified speaker-only broadcast segments whose banners previously looked like slide text.
- Read the full recognized presentation in `presentation.txt` or use the per-slide text and structured tables in `slides.jsonl`.

Download `ConferenceSlideExtractor-Windows-x64.exe` under **Assets** and double-click it. See the repository README for storage, Windows Server, and command-line use. Use `SHA256SUMS.txt` to verify the download. The Windows executable is unsigned.
